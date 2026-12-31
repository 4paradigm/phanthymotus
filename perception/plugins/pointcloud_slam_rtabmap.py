"""Supervise the pinned headless RTAB-Map ROS node and its native SQLite DB."""
from functools import lru_cache
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import time

from utils.cv2_compat import cuda_available
from utils.dds_transport import receive_environment
from .pointcloud_slam_preview import DEFAULT_PREVIEW_POINTS

log = logging.getLogger(__name__)

# Tuned Bayesian log-odds parameters for 2D occupancy grids (RTAB-Map 0.22.1).
# Keeps |logodds(ProbHit)| > |logodds(ProbMiss)| (+0.847 vs -0.619) so overhanging
# obstacles above visible ground never cancel out in 3D grids, resists 2 stray
# noisy misses/hits, and clears a saturated removed obstacle in 3 revisit frames
# (down from 9 frames under RTAB-Map's 0.7/0.4/0.971 defaults).
DYNAMIC_GRID_PARAMETERS = {
    'GridGlobal/ProbHit': '0.70',
    'GridGlobal/ProbMiss': '0.35',
    'GridGlobal/ProbClampingMax': '0.85',
    'GridGlobal/ProbClampingMin': '0.15',
    'GridGlobal/OccupancyThr': '0.5',
}


@lru_cache(maxsize=1)
def _g2o_available():
    """Return True iff the linked RTAB-Map core library has g2o compiled in."""
    try:
        lib = Path('/usr/local/lib/librtabmap_core.so')
        if not lib.exists():
            matches = sorted(Path('/usr/local/lib').glob('librtabmap_core.so*'))
            lib = matches[0] if matches else None
        if lib is None:
            return False
        out = subprocess.check_output(['ldd', str(lib)], stderr=subprocess.DEVNULL, timeout=3.)
        return b'libg2o_core' in out
    except Exception:
        return False


def read_node_stamps(db_path):
    """Return {node_id: stamp} for nodes with a non-null timestamp in db_path."""
    try:
        path = Path(db_path)
        if not path.is_file():
            return {}
    except (OSError, TypeError):
        return {}
    conn = None
    try:
        conn = sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro&immutable=1', uri=True)
        rows = conn.execute('SELECT id, stamp FROM Node WHERE stamp IS NOT NULL').fetchall()
        return {int(row[0]): float(row[1]) for row in rows}
    except (sqlite3.Error, OSError, TypeError, ValueError):
        return {}
    finally:
        if conn is not None:
            conn.close()


def remap_places_by_stamp(places, old_stamps, new_stamps, max_diff_s=2.0):
    """Remap place node_ids after reprocess renumbering by nearest node timestamp.

    Drops stale node_ids that cannot be matched within max_diff_s (or are missing
    from old_stamps / new_stamps) so they cannot collide with unrelated nodes.
    """
    for place in places:
        old_id = place.get('node_id')
        if old_id is None:
            continue
        if old_id in old_stamps and new_stamps:
            target_stamp = old_stamps[old_id]
            best_id, best_diff = min(
                ((nid, abs(ns - target_stamp)) for nid, ns in new_stamps.items()),
                key=lambda item: item[1],
            )
            if best_diff <= max_diff_s:
                place['node_id'] = best_id
                continue
        place.pop('node_id', None)
    return places


def reprocess_database(database_path, *, timeout_s=None, use_g2o=None, force_3dof=False,
                       voxel_size_m=0.08, max_obstacle_height_m=None):
    """Run an offline global proximity loop-closure & graph optimization pass before saving.

    Skips cleanly if `rtabmap-reprocess` is unavailable, times out, or fails verification,
    leaving the original database untouched.
    """
    exe = shutil.which('rtabmap-reprocess')
    db = Path(database_path)
    if not exe or not db.is_file():
        return False
    g2o = _g2o_available() if use_g2o is None else bool(use_g2o)
    tmp_db = db.with_name(f'.{db.stem}.{os.getpid()}.reprocess.db')
    voxel = str(float(voxel_size_m)) if isinstance(voxel_size_m, (int, float)) and not isinstance(voxel_size_m, bool) and voxel_size_m > 0 else '0.08'
    started = time.monotonic()
    try:
        orig_nodes = 0
        orig_linked = 0
        has_rgb = False
        with sqlite3.connect(f'{db.resolve().as_uri()}?mode=ro&immutable=1', uri=True) as conn:
            orig_nodes = int(conn.execute('SELECT COUNT(*) FROM Node').fetchone()[0])
            if orig_nodes < 2:
                return False
            has_link = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='Link'"
            ).fetchone() is not None
            if has_link:
                link_cols = {row[1] for row in conn.execute('PRAGMA table_info(Link)').fetchall()}
                if 'type' in link_cols:
                    # Exclude self-gravity priors (type=9) and virtual/prior links when
                    # counting real pose-graph nodes so unlinked stationary rows can be
                    # pruned cleanly by --Mem/NotLinkedNodesKept false.
                    orig_linked = int(conn.execute(
                        'SELECT COUNT(DISTINCT id) FROM Node WHERE id > 0 AND id IN ('
                        'SELECT from_id FROM Link WHERE type IN (0, 1, 2, 3, 4, 6) AND from_id != to_id '
                        'UNION '
                        'SELECT to_id FROM Link WHERE type IN (0, 1, 2, 3, 4, 6) AND from_id != to_id)'
                    ).fetchone()[0])
                else:
                    orig_linked = int(conn.execute(
                        'SELECT COUNT(DISTINCT id) FROM Node WHERE id > 0 AND id IN ('
                        'SELECT from_id FROM Link UNION SELECT to_id FROM Link)'
                    ).fetchone()[0])
            has_data = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='Data'"
            ).fetchone() is not None
            if has_data:
                cols = {row[1] for row in conn.execute('PRAGMA table_info(Data)').fetchall()}
                if 'image' in cols:
                    has_rgb = conn.execute(
                        'SELECT 1 FROM Data WHERE image IS NOT NULL AND length(image) > 0 LIMIT 1'
                    ).fetchone() is not None
        cmd = [
            exe,
            '--Reg/Strategy', '0' if has_rgb else '1',
            '--Icp/VoxelSize', voxel,
            '--Icp/MaxCorrespondenceDistance', '0.3',
            '--Icp/CorrespondenceRatio', '0.2',
            '--Icp/MaxTranslation', '0.5',
            '--Icp/MaxRotation', '0.5',
            '--Icp/OutlierRatio', '0.7',
            '--Icp/PointToPlane', 'true',
            '--Icp/PointToPlaneK', '10',
            '--Icp/PointToPlaneMinComplexity', '0.02',
            '--Icp/RangeMax', '4.5',
            '--Grid/CellSize', voxel,
            '--Grid/3D', 'false',
            '--Grid/NoiseFilteringRadius', '0.20',
            '--Grid/NoiseFilteringMinNeighbors', '4',
            '--Grid/RayTracing', 'false' if has_rgb else 'true',
            '--Grid/RangeMax', '4.0',
            '--RGBD/CreateOccupancyGrid', 'true',
            '--RGBD/ProximityBySpace', 'true',
            '--RGBD/ProximityOdomGuess', 'true',
            '--RGBD/ProximityAngle', '60',
            '--RGBD/ProximityMaxGraphDepth', '0',
            '--RGBD/ProximityPathMaxNeighbors', '2',
            '--RGBD/ProximityMergedScanCovFactor', '10',
            '--RGBD/LocalRadius', '3.5',
            '--RGBD/OptimizeMaxError', '3.0',
            '--Rtabmap/DetectionRate', '0',
            '--Mem/NotLinkedNodesKept', 'false',
            '--Optimizer/Strategy', '1' if g2o else '0',
        ]
        for key, value in DYNAMIC_GRID_PARAMETERS.items():
            cmd.extend(['--' + key, value])
        if has_rgb:
            cmd.extend([
                '--Vis/MinInliers', '15',
                '--Vis/MinDepth', '0.2',
                '--Vis/MaxDepth', '4.5',
                '--GFTT/MinDistance', '10',
                '--Kp/MaxFeatures', '800',
                '--RGBD/LoopCovLimited', 'true',
                '--RGBD/NeighborLinkRefining', 'false',
            ])
            if cuda_available():
                cmd.extend([
                    '--GFTT/Gpu', 'true',
                    '--ORB/Gpu', 'true',
                    '--FAST/Gpu', 'true',
                    '--Kp/NNStrategy', '4',
                    '--Vis/CorNNType', '4',
                ])
        if g2o and not force_3dof:
            cmd.extend(['--Optimizer/GravitySigma', '0.3', '--Mem/UseOdomGravity', 'true'])
        if force_3dof:
            cmd.extend(['--Reg/Force3DoF', 'true'])
        if (not isinstance(max_obstacle_height_m, bool)
                and isinstance(max_obstacle_height_m, (int, float))
                and max_obstacle_height_m > 0):
            cmd.extend(['--Grid/MaxObstacleHeight', str(float(max_obstacle_height_m))])
        cmd.extend([str(db), str(tmp_db)])
        effective_timeout = (min(900., max(120., 0.55 * orig_nodes))
                             if timeout_s is None else float(timeout_s))
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=effective_timeout)
        elapsed = time.monotonic() - started
        if proc.returncode != 0 or not tmp_db.is_file() or tmp_db.stat().st_size == 0:
            detail = (proc.stderr or b'')[-400:].decode('utf-8', 'replace').strip()
            log.warning('[rtabmap] offline reprocess failed (rc=%s, %.2fs): %s',
                        proc.returncode, elapsed, detail or 'empty output')
            return False
        with sqlite3.connect(f'{tmp_db.resolve().as_uri()}?mode=ro&immutable=1', uri=True) as conn:
            if conn.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
                log.warning('[rtabmap] offline reprocess skipped after %.2fs: integrity check failed', elapsed)
                return False
            new_nodes = int(conn.execute('SELECT COUNT(*) FROM Node').fetchone()[0])
        min_expected = max(1, int(math.ceil(0.85 * orig_linked))) if orig_linked > 0 else orig_nodes
        if new_nodes < min_expected:
            log.warning('[rtabmap] offline reprocess skipped after %.2fs: '
                        'node count too low (new=%d < min=%d, orig=%d, linked=%d)',
                        elapsed, new_nodes, min_expected, orig_nodes, orig_linked)
            return False
        os.replace(tmp_db, db)
        log.info('[rtabmap] offline reprocess succeeded (%d->%d nodes, linked=%d, rgb=%s, g2o=%s, 3dof=%s, %.2fs)',
                 orig_nodes, new_nodes, orig_linked, has_rgb, g2o, bool(force_3dof), elapsed)
        return True
    except Exception as exc:
        elapsed = time.monotonic() - started
        log.warning('[rtabmap] offline reprocess skipped after %.2fs: %s', elapsed, exc)
        return False
    finally:
        try:
            tmp_db.unlink(missing_ok=True)
        except Exception:
            pass


def resolve_executable():
    try:
        from ament_index_python.packages import get_package_prefix
        executable = Path(get_package_prefix('rtabmap_slam')) / 'lib/rtabmap_slam/rtabmap'
    except (ImportError, LookupError) as error:
        raise RuntimeError('RTAB-Map runtime unavailable: install the pinned rtabmap_slam ROS package') from error
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise RuntimeError('RTAB-Map rtabmap_slam executable unavailable: ' + str(executable))
    return executable


def require_runtime():
    """Check dependencies without creating a ROS node, database or process."""
    resolve_executable()
    try:
        from nav_msgs.msg import Odometry  # noqa: F401
        from geometry_msgs.msg import TransformStamped  # noqa: F401
        from tf2_msgs.msg import TFMessage  # noqa: F401
        from rtabmap_msgs.msg import Info, MapGraph  # noqa: F401
    except ImportError as error:
        raise RuntimeError('RTAB-Map ROS message dependencies unavailable: ' + str(error)) from error


def paired_sensor_odom(settings):
    """The measured body pose and registered cloud share one private DDS delivery."""
    mount = settings.get('capture_mount') or {}
    has_sensor_data = settings.get('rgb_input') is not None or settings.get('scan_origin_recovery', False)
    return has_sensor_data and mount.get('paired_sensor_odom', mount.get('interpolate', False))


def mapping_parameters(database_path, namespace, settings, *, restored=False):
    """Production scan mapping parameters, shared with the real-image smoke gate.

    settings supplies max_pending, voxel_size_m, max_working_nodes and
    max_update_ms. RTAB-Map algorithm parameters are strings; ROS node
    parameters retain their native bool/int/float types.
    """
    frame = namespace.rstrip('/').lstrip('/')
    parameters = {'database_path': str(Path(database_path).resolve()),
        'frame_id': frame + '/base', 'map_frame_id': frame + '/map', 'odom_frame_id': '',
        'publish_tf': False, 'subscribe_odom': True, 'subscribe_scan_cloud': True,
        'subscribe_scan': False, 'subscribe_depth': False, 'subscribe_rgb': False,
        'subscribe_rgbd': False, 'subscribe_stereo': False, 'subscribe_odom_info': False,
        'approx_sync': False, 'topic_queue_size': settings['max_pending'],
        'sync_queue_size': settings['max_pending'], 'qos_odom': 1, 'qos_scan': 1,
        'wait_for_transform': .2, 'latch': True,
        'Reg/Strategy': '1', 'Icp/Strategy': '0',
        'Icp/PointToPlane': 'true', 'Icp/PointToPlaneK': '10',
        'Icp/PointToPlaneMinComplexity': '0.02',
        'Optimizer/Strategy': '1' if _g2o_available() else '0',
        'Icp/VoxelSize': str(settings['voxel_size_m']), 'Icp/RangeMax': '4.5',
        'Grid/Sensor': '0',
        'Grid/CellSize': str(settings['voxel_size_m']), 'Grid/3D': 'true',
        'Grid/NoiseFilteringRadius': '0.20', 'Grid/NoiseFilteringMinNeighbors': '4',
        'Grid/RayTracing': 'false', 'Grid/RangeMax': '4.0',
        **DYNAMIC_GRID_PARAMETERS,
        'Mem/NotLinkedNodesKept': 'false',
        'RGBD/ProximityBySpace': 'true', 'RGBD/NeighborLinkRefining': 'true',
        # Scan-only one-to-one registration needs a non-null pose guess.
        'RGBD/ProximityOdomGuess': 'true', 'RGBD/ProximityPathMaxNeighbors': '1',
        'RGBD/ProximityMergedScanCovFactor': '10',
        'Rtabmap/MemoryThr': str(settings['max_working_nodes']),
        'Rtabmap/TimeThr': str(settings['max_update_ms']),
        'DbSqlite3/JournalMode': '0', 'DbSqlite3/Synchronous': '1'}
    if settings.get('rgb_input') is not None or settings.get('scan_origin_recovery'):
        # A native envelope always contains the scan, with optional images.
        # Bound RTAB-Map's ROS subscription queue to match the gateway's
        # in-flight pacing so stale scans cannot build a multi-second backlog.
        parameters.update(subscribe_sensor_data=True, subscribe_scan_cloud=False,
                          qos_sensor_data=1,
                          topic_queue_size=min(settings['max_pending'], 2),
                          sync_queue_size=min(settings['max_pending'], 4),
                          motus_visual_recovery=True,
                          motus_preview_max_points=int(settings.get('preview_max_points', DEFAULT_PREVIEW_POINTS)),
                          motus_preview_interval=float(settings.get('preview_interval_s', 1.)))
    if settings.get('rgb_input') is not None:
        # Accept every frame from the upstream rate-limited cloud stream
        # (Rtabmap/DetectionRate=0 avoids ~1 Hz aliasing with a 2 Hz stream) so
        # successive observations preserve geometric overlap through a turn.
        # Keep RGBD/NeighborLinkRefining=false so narrow-FOV depth ICP cannot
        # distort accurate visual-IMU odometry along corridors, while enabling
        # unlimited graph-depth proximity loop closure with multi-frame submaps.
        parameters.update({'Reg/Strategy': '2',
                           'Vis/MinInliers': '20',
                           'Vis/MinDepth': '0.2',
                           'Vis/MaxDepth': '4.5',
                           'GFTT/MinDistance': '10',
                           'Kp/MaxFeatures': '500', 'Mem/BadSignaturesIgnored': 'false',
                           'Rtabmap/DetectionRate': '0',
                           'RGBD/NeighborLinkRefining': 'false',
                           'RGBD/LoopCovLimited': 'true',
                           'RGBD/OptimizeMaxError': '3.0',
                           'RGBD/ProximityOdomGuess': 'true',
                           'RGBD/ProximityAngle': '60',
                           'RGBD/ProximityMaxGraphDepth': '0',
                           'RGBD/ProximityPathMaxNeighbors': '2',
                           'RGBD/LocalRadius': '3.5',
                           'Icp/MaxCorrespondenceDistance': '0.3',
                           'Icp/CorrespondenceRatio': '0.2',
                           'Icp/MaxTranslation': '0.5',
                           'Icp/MaxRotation': '0.5',
                           'Icp/OutlierRatio': '0.7'})
        if cuda_available():
            parameters.update({'GFTT/Gpu': 'true', 'ORB/Gpu': 'true', 'FAST/Gpu': 'true',
                               'Kp/NNStrategy': '4', 'Vis/CorNNType': '4'})
        if restored:
            # Align resume relocalization with saved-map load_map so narrow-FOV
            # RGB-D matches are not rejected by ICP verification or short WM.
            parameters.update({
                'Reg/Strategy': '0',
                'Vis/MinInliers': '15',
                'Kp/MaxFeatures': '800',
                'Rtabmap/LoopThr': '0.08',
                'Mem/InitWMWithAllNodes': 'true',
            })
    if settings.get('rgbd_image_recovery'):
        parameters['motus_rgbd_image_recovery'] = True
    if paired_sensor_odom(settings):
        parameters.update(subscribe_odom=False, motus_paired_sensor_odom=True)
        parameters['Rtabmap/DetectionRate'] = '0'
        if settings.get('rgb_input') is None:
            parameters['motus_paired_scan'] = True
            # Preserve measured neighbor poses during a turn. Weak scan ICP
            # can distort them or create a false proximity loop.
            parameters.update({'RGBD/NeighborLinkRefining': 'false',
                               'RGBD/ProximityBySpace': 'false'})
    child_frame = str(settings.get('child_frame') or '').lower()
    pose_ref = str(settings.get('pose_reference') or '').lower()
    is_optical = (
        pose_ref == 'camera_optical'
        or 'optical' in child_frame
        or (pose_ref != 'body' and any(tok in child_frame for tok in ('camera', 'depth', 'color', 'rgb', 'cam')))
    )
    if not is_optical:
        max_obs_h = settings.get('max_obstacle_height_m', 2.0)
        if not isinstance(max_obs_h, bool) and isinstance(max_obs_h, (int, float)) and max_obs_h > 0:
            parameters['Grid/MaxObstacleHeight'] = str(float(max_obs_h))
    if settings.get('force_3dof') and not is_optical:
        parameters['Reg/Force3DoF'] = 'true'
    elif _g2o_available() and not is_optical:
        parameters['Optimizer/GravitySigma'] = '0.3'
        parameters['Mem/UseOdomGravity'] = 'true'
    parameters.update(native_overrides(settings.get('native_parameters', {})))
    return parameters


def native_overrides(values):
    # Verified against pinned df6300e Parameters.h. Empty by
    # default: preserve native defaults and the scan-only/ICP/TORO pipeline.
    if not isinstance(values,dict):raise ValueError('native_parameters must be an object')
    numeric_allowed={'RGBD/LinearUpdate','RGBD/AngularUpdate','Rtabmap/DetectionRate','Optimizer/GravitySigma'}
    bool_allowed={'Mem/UseOdomGravity', 'Mem/NotLinkedNodesKept', 'Reg/Force3DoF'}
    result={}
    for key,value in values.items():
        if key in bool_allowed:
            if not isinstance(value,bool):
                raise ValueError('unsupported native parameter/value: '+str(key))
            result[key]='true' if value else 'false'
        elif key in numeric_allowed:
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError('unsupported native parameter/value: '+str(key))
            result[key]=str(value)
        else:
            raise ValueError('unsupported native parameter/value: '+str(key))
    return result



class NativeWriterExited(RuntimeError):
    """The writer exited before its database could be finalized."""


class RtabmapProcess:
    """One external VO segment owns one process and one fresh native database.

    SIGINT is sent once: RTAB-Map saves memory during its node destructor.
    A timeout or abnormal exit leaves the session directory intact for retry
    or recovery and can never be mistaken for a saved map.
    """
    def __init__(self, database_path, namespace, settings, *, executable=None, restored=False):
        self.database_path = Path(database_path).resolve()
        self.parameter_path = self.database_path.with_suffix('.params.json')
        self.namespace = namespace.rstrip('/')
        self._settings = dict(settings)
        self._executable = executable
        self._process = None
        self._log = None
        self._stop_sent = False
        self._closed = False
        self.mapped_nodes = None
        self._forced_stop = False
        self._restored = restored

    def validate_runtime(self):
        executable = self._executable or resolve_executable()
        if self._executable is None and self._settings.get('rgb_input') is not None:
            marker = executable.parents[2] / 'share/rtabmap_slam/motus_visual_recovery_v1'
            if not marker.is_file() or marker.read_text().strip() != 'motus_visual_recovery/1':
                raise RuntimeError('RTAB-Map visual recovery runtime unavailable: rebuild the pinned native overlay')
        if self._executable is None and self._settings.get('scan_origin_recovery'):
            marker = executable.parents[2] / 'share/rtabmap_slam/motus_scan_origin_recovery_v1'
            if not marker.is_file() or marker.read_text().strip() != 'motus_scan_origin_recovery/1':
                raise RuntimeError('RTAB-Map scan origin recovery unavailable: rebuild the pinned native overlay')
        if self._executable is None and self._settings.get('chassis_origin_recovery'):
            marker = executable.parents[2] / 'share/rtabmap_slam/motus_chassis_origin_recovery_v1'
            if not marker.is_file() or marker.read_text().strip() != 'motus_chassis_origin_recovery/1':
                raise RuntimeError('RTAB-Map chassis origin recovery unavailable: rebuild the pinned native overlay')
        return executable

    def start(self):
        if self._process is not None:
            raise RuntimeError('RTAB-Map process already started')
        executable = self.validate_runtime()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        if self.database_path.exists() and not self._restored:
            raise RuntimeError('Refusing to overwrite native RTAB-Map database')
        if self._restored and not self.database_path.is_file():
            raise RuntimeError('Restored native RTAB-Map database is missing')
        params = mapping_parameters(self.database_path, self.namespace, self._settings,
                                    restored=self._restored)
        self.parameter_path.write_text(json.dumps({'/**': {'ros__parameters': params}}))
        self._log = self.database_path.with_suffix('.log').open('ab', buffering=0)
        command = [str(executable), '--ros-args', '--params-file', str(self.parameter_path),
            '-r', '__ns:=' + self.namespace, '-r', '__node:=rtabmap',
            '-r', '/tf:=' + self.namespace + '/tf',
            '-r', '/tf_static:=' + self.namespace + '/tf_static']
        try:
            # Keep each segment profile beside its parameters for the full child lifetime.
            profile_dir = self.database_path.with_suffix(".dds")
            profile_dir.mkdir(exist_ok=True)
            env = receive_environment(profile_dir)
            self._process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
        except Exception:
            self._log.close()
            raise

    def poll(self):
        return self._process.poll() if self._process is not None else None

    def close(self, *, timeout_s=60.):
        if self._closed:
            return self.database_path
        if self._process is None:
            raise RuntimeError('RTAB-Map process was not started')
        if self._forced_stop:
            if self._process.poll() is None:
                self._process.kill()
                self._process.wait(timeout=1.)
            raise RuntimeError('RTAB-Map required a forced stop; native database retained for recovery')
        code = self._process.poll()
        if code is not None and not self._stop_sent:
            if self._log is not None:
                self._log.close()
            raise NativeWriterExited('RTAB-Map exited before graceful stop (exit ' + str(code) + ')')
        if code is None and not self._stop_sent:
            self._stop_sent = True
            try:
                os.killpg(self._process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        try:
            code = self._process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired as error:
            self._forced_stop = True
            for stop_signal in (signal.SIGTERM, signal.SIGKILL):
                if self._process.poll() is not None:
                    break
                try:
                    os.killpg(self._process.pid, stop_signal)
                except ProcessLookupError:
                    pass
                try:
                    self._process.wait(timeout=1.)
                except subprocess.TimeoutExpired:
                    continue
            if self._log is not None:
                self._log.close()
            raise RuntimeError('RTAB-Map graceful stop timed out; process forced to stop, native database retained') from error
        if self._log is not None:
            self._log.close()
        if code != 0:
            raise NativeWriterExited('RTAB-Map failed to finalize database (exit ' + str(code) + ')')
        try:
            if not self.database_path.is_file() or not self.database_path.stat().st_size:
                raise ValueError('native database is missing or empty')
            with sqlite3.connect(self.database_path.as_uri() + '?mode=ro', uri=True) as db:
                if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
                    raise ValueError('native database integrity check failed')
                self.mapped_nodes = db.execute('SELECT COUNT(*) FROM Node').fetchone()[0]
        except (OSError, sqlite3.Error, ValueError) as error:
            raise RuntimeError('RTAB-Map database validation failed: ' + str(error)) from error
        self._closed = True
        return self.database_path


def connected_nodes(nodes, links, anchors):
    """Connectivity through actual pose constraints in RTAB-Map graphs."""
    # Neighbor, global/local closure, user closure and merged neighbor.
    # Virtual links, geometric priors and landmark IDs are insufficient here.
    adjacency = {node: [] for node in nodes if node > 0}
    for source, target, kind in links:
        if kind in (0, 1, 2, 3, 4, 6) and source != target and source in adjacency and target in adjacency:
            adjacency[source].append(target)
            adjacency[target].append(source)
    reached = adjacency.keys() & set(anchors)
    pending = list(reached)
    while pending:
        for neighbor in adjacency[pending.pop()]:
            if neighbor not in reached:
                reached.add(neighbor)
                pending.append(neighbor)
    return reached


class BackendProgress:
    """Native activity evidence, independent of graph growth or robot motion."""

    def __init__(self, timeout_s=10.):
        if not isinstance(timeout_s,(int,float)) or isinstance(timeout_s,bool) or not math.isfinite(timeout_s) or timeout_s<=0:
            raise ValueError('positive finite backend timeout required')
        self.timeout_s=timeout_s
        self.pending_since=self.last_activity=None
        self.forwarded_stamp=self.activity_stamp=0
        self.graph_stamp=self.last_growth_stamp=0
        self.optimized_nodes=self.connected_nodes=self.last_growth=None
        self.new_connected_nodes=0
        self._seen_connected=set()

    def forward(self, stamp, now):
        self.forwarded_stamp=max(self.forwarded_stamp,stamp)
        if self.pending_since is None and self.forwarded_stamp>self.activity_stamp:
            self.pending_since=now

    def activity(self, stamp, now):
        if stamp<=self.activity_stamp:return
        self.activity_stamp,self.last_activity=stamp,now
        if stamp>=self.forwarded_stamp:self.pending_since=None

    def graph(self, stamp, now, nodes, links):
        if not nodes or stamp<=self.graph_stamp:return
        # The first graph is the baseline, including when resuming a saved map.
        anchors=self._seen_connected if self.graph_stamp else (min(nodes),)
        connected=connected_nodes(nodes,links,anchors)
        added=connected-self._seen_connected
        if self.graph_stamp and added:
            self.new_connected_nodes+=len(added)
            self.last_growth_stamp,self.last_growth=stamp,now
        self._seen_connected.update(added)
        self.graph_stamp=stamp
        self.optimized_nodes,self.connected_nodes=len(nodes),len(connected)
        self.activity(stamp,now)

    def status(self, now):
        state='idle'
        if self.pending_since is not None:
            if now-self.pending_since<=self.timeout_s:state='processing'
            elif self.last_activity is not None and now-self.last_activity<=self.timeout_s:state='processing_behind'
            else:state='suspected_stall'
        elif self.last_activity is not None:
            state='responsive' if self.last_growth_stamp==self.activity_stamp else 'responsive_without_new_nodes'
        # No per-frame consumed/skip acknowledgement exists in the pinned
        # transport. Silence alone is not enough evidence to kill its process.
        return dict(state=state,pending_since=self.pending_since,last_activity=self.last_activity,
                    forwarded_stamp_ns=self.forwarded_stamp,activity_stamp_ns=self.activity_stamp,
                    graph_stamp_ns=self.graph_stamp,optimized_nodes=self.optimized_nodes,
                    connected_nodes=self.connected_nodes,new_connected_nodes=self.new_connected_nodes,
                    last_growth_stamp_ns=self.last_growth_stamp,last_growth=self.last_growth,
                    automatic_restart_allowed=False,restart_budget=0)
