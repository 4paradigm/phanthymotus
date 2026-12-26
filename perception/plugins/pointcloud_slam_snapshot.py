"""Rebuild a complete saved-map snapshot from a finalized native RTABMap DB.

The live ``sensor/mapping`` preview is assembled from RTAB-Map's *local
optimized graph* (rtabmap_ros ``getLocalOptimizedPoses()``).  Memory management
(``Rtabmap/TimeThr`` / ``Rtabmap/MemoryThr`` - this card's ``max_update_ms`` /
``max_working_nodes``) can transfer older graph nodes to long-term memory, after
which the local graph - and therefore the last preview snapshot - no longer
contains them.  The native database keeps raw odometry in ``Node.pose``, the
saved optimized graph in ``Admin.opt_ids/opt_poses``, and the cells ``cloud_map`` is
assembled from (``Data.obstacle_cells`` / ``Data.ground_cells``), so a complete
snapshot can be rebuilt at save time without re-running RTAB-Map.

Only verified database formats are handled; any unexpected content makes
``rebuild`` return the provided fallback packet, so saving never regresses.
"""
from __future__ import annotations

import logging
import math
import sqlite3
import struct
import time
import zlib
from pathlib import Path

import numpy as np

from .pointcloud_slam_preview import encode_mapping, update_place_position
from .pointcloud_slam_rtabmap import DYNAMIC_GRID_PARAMETERS

log = logging.getLogger(__name__)

_CV_32FC2 = 13              # OpenCV type of 2D RTAB-Map cell blobs (Nx1 CV_32FC2)
_CV_32FC3 = 21              # OpenCV type of 3D RTAB-Map point blobs (Nx1 CV_32FC3)
_MAX_BLOB_POINTS = 2_000_000
_MAX_PRUNE_GRID_CELLS = 4_000_000


def _count(blob):
    """Point count from an RTAB-Map compressed cv::Mat without decompressing."""
    if not blob or len(blob) < 12:
        return 0
    rows, cols, kind = struct.unpack('<iii', blob[-12:])
    if kind != _CV_32FC3 or rows < 1 or cols < 1 or rows * cols > _MAX_BLOB_POINTS:
        return 0
    return rows * cols


def _unpack(blob):
    """RTAB-Map compressData2: zlib payload + int32 rows/cols/type trailer."""
    if not blob or len(blob) < 12:
        return None
    rows, cols, kind = struct.unpack('<iii', blob[-12:])
    if kind != _CV_32FC3 or rows < 1 or cols < 1 or rows * cols > _MAX_BLOB_POINTS:
        return None
    raw = zlib.decompress(blob[:-12])
    if len(raw) != rows * cols * 12:
        return None
    return np.frombuffer(raw, dtype='<f4').reshape(-1, 3).astype(np.float64)


def _unpack_cells_xy(blob, matrix):
    """Unpack a 2D (CV_32FC2) or 3D (CV_32FC3) local cell blob and project to map XY."""
    if not blob or len(blob) < 12:
        return None
    rows, cols, kind = struct.unpack('<iii', blob[-12:])
    if rows < 1 or cols < 1 or rows * cols > _MAX_BLOB_POINTS:
        return None
    if kind == _CV_32FC3:
        raw = zlib.decompress(blob[:-12])
        if len(raw) != rows * cols * 12:
            return None
        pts = np.frombuffer(raw, dtype='<f4').reshape(-1, 3).astype(np.float64)
        pts = pts[np.isfinite(pts).all(axis=1)]
        return _transform(pts, matrix)[:, :2] if len(pts) else None
    if kind == _CV_32FC2:
        raw = zlib.decompress(blob[:-12])
        if len(raw) != rows * cols * 8:
            return None
        xy = np.frombuffer(raw, dtype='<f4').reshape(-1, 2).astype(np.float64)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            return None
        # 2D local grids are already projected horizontally; rotate by planar yaw
        # so roll/pitch tilt does not foreshorten cell coordinates.
        yaw = math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return xy @ rot.T + matrix[:2, 3]
    return None


def _matrix(blob):
    """Node.pose / scan_info local transform: 12 float32 (3x4, row major)."""
    if not blob or len(blob) < 48:
        return None
    matrix = np.eye(4)
    matrix[:3, :] = np.frombuffer(blob, dtype='<f4')[:12].reshape(3, 4)
    return matrix if np.isfinite(matrix).all() else None


def _transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _marker(packet):
    """Keep the marker (last mapped pose) of the preview snapshot replaced."""
    x, y, display_yaw, _, _ = struct.unpack('<fffBI', packet[:17])
    if not np.isfinite([x, y, display_yaw]).all():
        raise ValueError('invalid snapshot marker')
    # A preview packet stores -ROS yaw. Undo that only while constructing
    # the pose matrix; encode_mapping will apply the display convention again.
    yaw = -display_yaw
    c, s = math.cos(yaw), math.sin(yaw)
    matrix = np.eye(4)
    matrix[:3, :3] = [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]
    matrix[:3, 3] = [x, y, 0.]
    return matrix


def _graph_nodes(connection):
    """Graph-attached nodes. Ignored (small-movement) frames are saved to the DB
    without pose-graph links and were never part of the map, so they are excluded."""
    nodes = {int(node_id) for (node_id,) in
             connection.execute('SELECT id FROM Node WHERE id > 0')}
    graph = set()
    link_cols = {row[1] for row in connection.execute('PRAGMA table_info(Link)')}
    if 'type' in link_cols:
        query = ('SELECT from_id, to_id FROM Link '
                 'WHERE type IN (0, 1, 2, 3, 4, 6) AND from_id != to_id')
    else:
        query = 'SELECT from_id, to_id FROM Link'
    for from_id, to_id in connection.execute(query):
        for node_id in (from_id, to_id):
            if node_id and node_id > 0 and node_id in nodes:
                graph.add(int(node_id))
    if not graph and 'type' in link_cols:
        node_cols = {row[1] for row in connection.execute('PRAGMA table_info(Node)')}
        if 'weight' in node_cols:
            weighted = [int(r[0]) for r in connection.execute(
                'SELECT id FROM Node WHERE id > 0 AND weight >= 0')]
            if len(weighted) == 1:
                graph.add(weighted[0])
    return graph


def _optimized_poses(connection):
    """Pinned DBDriverSqlite3::saveOptimizedPosesQuery, not raw Node.pose."""
    columns = {row[1] for row in connection.execute('PRAGMA table_info(Admin)')}
    if not {'opt_ids', 'opt_poses'} <= columns:
        return None  # Historical database formats without an optimized cache.
    row = connection.execute('SELECT opt_ids, opt_poses FROM Admin').fetchone()
    if row is None or not all(row):
        raise ValueError('optimized graph unavailable')
    arrays = []
    for blob, kind in zip(row, (4, 5)):  # CV_32SC1 ids, CV_32FC1 poses
        rows, cols, actual_kind = struct.unpack('<iii', blob[-12:])
        if rows != 1 or not 0 < cols <= _MAX_BLOB_POINTS*12 or actual_kind != kind:
            raise ValueError('invalid optimized graph dimensions')
        decoder = zlib.decompressobj()
        raw = decoder.decompress(blob[:-12], cols*4+1)
        if len(raw) != cols*4 or not decoder.eof or decoder.unused_data:
            raise ValueError('invalid optimized graph payload')
        arrays.append(np.frombuffer(raw, dtype='<i4' if kind == 4 else '<f4'))
    ids, values = arrays
    if len(values) != len(ids)*12 or len(set(ids)) != len(ids):
        raise ValueError('invalid optimized graph cardinality')
    poses = {}
    for node_id, values in zip(ids, values.reshape(-1, 12)):
        matrix = _matrix(values.tobytes())
        if matrix is None:
            raise ValueError('invalid optimized pose')
        poses[int(node_id)] = matrix
    return poses


def _plan(connection, graph, max_points):
    """Two passes over Data: count points first (bounded memory), then decode."""
    rows = list(connection.execute(
        'SELECT Node.id, Node.pose, Data.obstacle_cells, Data.ground_cells,'
        '       Data.scan, Data.scan_info'
        '  FROM Data JOIN Node ON Node.id = Data.id'))
    optimized = _optimized_poses(connection)
    sources, total = [], 0
    for node_id, pose, cells, ground, scan, scan_info in rows:
        node_id = int(node_id)
        if node_id not in graph or _matrix(pose) is None:
            continue
        if optimized is not None:
            if node_id not in optimized:
                continue  # Never mix an evicted node's raw pose into optimized space.
            pose = np.asarray(optimized[node_id][:3], dtype='<f4').tobytes()
        count = _count(cells) + _count(ground)
        if count == 0:
            count = _count(scan) if scan_info else 0
        if count:
            sources.append((node_id, pose, cells, ground, scan, scan_info))
            total += count
    budget = max(4 * int(max_points), 200_000)
    stride = int(math.ceil(total / float(budget))) if total > budget else 1
    return sources, stride, optimized


def _logodds(prob):
    p = min(1.0 - 1e-4, max(1e-4, float(prob)))
    return math.log(p / (1.0 - p))


def _grid_logodds_params(connection):
    """Read GridGlobal log-odds parameters from Info.parameters with dynamic defaults."""
    params = dict(DYNAMIC_GRID_PARAMETERS)
    has_info = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='Info'"
    ).fetchone() is not None
    if has_info:
        cols = {row[1] for row in connection.execute('PRAGMA table_info(Info)')}
        if 'parameters' in cols:
            order = 'ORDER BY time_enter DESC, rowid DESC' if 'time_enter' in cols else 'ORDER BY rowid DESC'
            row = connection.execute(f'SELECT parameters FROM Info {order} LIMIT 1').fetchone()
            if row and isinstance(row[0], str):
                for item in row[0].split(';'):
                    if ':' in item:
                        k, v = item.split(':', 1)
                        k = k.strip()
                        if k in params:
                            params[k] = v.strip()
    def _parse(key, default):
        try:
            val = float(params[key])
            return val if math.isfinite(val) and 0.0 < val < 1.0 else default
        except (TypeError, ValueError, KeyError):
            return default
    return (
        _logodds(_parse('GridGlobal/ProbHit', 0.70)),
        _logodds(_parse('GridGlobal/ProbMiss', 0.35)),
        _logodds(_parse('GridGlobal/ProbClampingMax', 0.85)),
        _logodds(_parse('GridGlobal/ProbClampingMin', 0.15)),
        _logodds(_parse('GridGlobal/OccupancyThr', 0.5)),
    )


def _build_db_occupancy_grid(connection, graph, optimized):
    """Build a 2D log-odds occupancy grid from Data cells so revisited free space
    prunes removed obstacles from the saved 3D map preview."""
    cols = {row[1] for row in connection.execute('PRAGMA table_info(Data)')}
    if not {'cell_size', 'obstacle_cells'} <= cols:
        return None
    ground_col = 'Data.ground_cells' if 'ground_cells' in cols else 'NULL'
    empty_col = 'Data.empty_cells' if 'empty_cells' in cols else 'NULL'
    rows = list(connection.execute(
        f'SELECT Node.id, Node.pose, {ground_col}, Data.obstacle_cells, {empty_col}, Data.cell_size '
        'FROM Data JOIN Node ON Node.id = Data.id '
        'WHERE Data.cell_size > 0 ORDER BY Node.id ASC'
    ))
    if not rows:
        return None
    l_hit, l_miss, l_max, l_min, l_thr = _grid_logodds_params(connection)
    node_cells = []
    cell_sizes = []
    has_empty = False
    has_ground = False
    has_obstacle = False
    for node_id, pose_blob, ground_blob, obs_blob, empty_blob, cell_size in rows:
        node_id = int(node_id)
        if node_id not in graph:
            continue
        if optimized is not None:
            if node_id not in optimized:
                continue
            matrix = optimized[node_id]
        else:
            matrix = _matrix(pose_blob)
        if matrix is None or not (isinstance(cell_size, (int, float)) and math.isfinite(cell_size) and cell_size > 0):
            continue
        obs_xy = _unpack_cells_xy(obs_blob, matrix) if obs_blob else None
        gnd_xy = _unpack_cells_xy(ground_blob, matrix) if ground_blob else None
        emp_xy = _unpack_cells_xy(empty_blob, matrix) if empty_blob else None
        free_parts = []
        if gnd_xy is not None and len(gnd_xy):
            free_parts.append(gnd_xy)
            has_ground = True
        if emp_xy is not None and len(emp_xy):
            free_parts.append(emp_xy)
            has_empty = True
        free_xy = np.concatenate(free_parts) if free_parts else None
        if obs_xy is not None:
            has_obstacle = True
        if obs_xy is not None or free_xy is not None:
            node_cells.append((obs_xy, free_xy))
            cell_sizes.append(float(cell_size))
    if not node_cells or not has_obstacle or not (has_empty or (has_ground and len(node_cells) >= 2)):
        return None
    resolution = float(np.median(cell_sizes))
    if not math.isfinite(resolution) or resolution <= 0:
        return None
    mins, maxs = [], []
    for obs_xy, free_xy in node_cells:
        for arr in (obs_xy, free_xy):
            if arr is not None and len(arr):
                mins.append(np.floor(arr.min(axis=0) / resolution).astype(np.int64))
                maxs.append(np.floor(arr.max(axis=0) / resolution).astype(np.int64))
    if not mins:
        return None
    min_gx, min_gy = np.min(mins, axis=0)
    max_gx, max_gy = np.max(maxs, axis=0)
    width = int(max_gx - min_gx + 1)
    height = int(max_gy - min_gy + 1)
    if width <= 0 or height <= 0 or width * height > _MAX_PRUNE_GRID_CELLS:
        return None
    logodds = np.zeros(width * height, dtype=np.float32)
    observed = np.zeros(width * height, dtype=np.bool_)
    origin_x = float(min_gx) * resolution
    origin_y = float(min_gy) * resolution
    for obs_xy, free_xy in node_cells:
        obs_flat = None
        if obs_xy is not None and len(obs_xy):
            gx = np.floor((obs_xy[:, 0] - origin_x) / resolution).astype(np.int64)
            gy = np.floor((obs_xy[:, 1] - origin_y) / resolution).astype(np.int64)
            valid = (gx >= 0) & (gx < width) & (gy >= 0) & (gy < height)
            if np.any(valid):
                obs_flat = np.unique(gy[valid] * width + gx[valid])
        free_flat = None
        if free_xy is not None and len(free_xy):
            gx = np.floor((free_xy[:, 0] - origin_x) / resolution).astype(np.int64)
            gy = np.floor((free_xy[:, 1] - origin_y) / resolution).astype(np.int64)
            valid = (gx >= 0) & (gx < width) & (gy >= 0) & (gy < height)
            if np.any(valid):
                free_flat = np.unique(gy[valid] * width + gx[valid])
        if obs_flat is not None and free_flat is not None:
            free_flat = np.setdiff1d(free_flat, obs_flat, assume_unique=True)
        if free_flat is not None and len(free_flat):
            logodds[free_flat] = np.clip(logodds[free_flat] + l_miss, l_min, l_max)
            observed[free_flat] = True
        if obs_flat is not None and len(obs_flat):
            logodds[obs_flat] = np.clip(logodds[obs_flat] + l_hit, l_min, l_max)
            observed[obs_flat] = True
    grid = np.full((height, width), -1, dtype=np.int8)
    grid_flat = grid.ravel()
    grid_flat[observed & (logodds >= l_thr)] = 100
    grid_flat[observed & (logodds < l_thr)] = 0
    return dict(origin_x=origin_x, origin_y=origin_y, resolution=resolution,
                width=width, height=height, data=grid)


def _prune_cleared_obstacles(points, local_z, ground_mask, grid, *, ground_clearance_m=0.15):
    """Drop elevated obstacle points whose XY cell is strictly FREE (0) in the 2D grid,
    preserving floor/ground points and all occupied/unknown geometry."""
    if grid is None or not len(points):
        return points
    data = grid.get('data')
    resolution = grid.get('resolution')
    origin_x = grid.get('origin_x')
    origin_y = grid.get('origin_y')
    if (data is None or getattr(data, 'ndim', 0) != 2
            or not isinstance(resolution, (int, float)) or not math.isfinite(resolution) or resolution <= 0
            or not isinstance(origin_x, (int, float)) or not math.isfinite(origin_x)
            or not isinstance(origin_y, (int, float)) or not math.isfinite(origin_y)):
        return points
    height, width = data.shape
    if height <= 0 or width <= 0:
        return points
    gx = np.floor((points[:, 0] - float(origin_x)) / float(resolution)).astype(np.int64)
    gy = np.floor((points[:, 1] - float(origin_y)) / float(resolution)).astype(np.int64)
    in_bounds = (gx >= 0) & (gx < width) & (gy >= 0) & (gy < height)
    is_free = np.zeros(len(points), dtype=np.bool_)
    is_free[in_bounds] = data[gy[in_bounds], gx[in_bounds]] == 0
    if not np.any(is_free):
        return points
    # ground_mask values: 1 = explicit 3D ground_cells, -1 = explicit 3D obstacle_cells, 0 = scan points.
    keep = (~is_free) | (ground_mask == 1)
    scan_free = is_free & (ground_mask == 0)
    if np.any(scan_free):
        clearance = float(ground_clearance_m)
        if not math.isfinite(clearance) or clearance < 0:
            clearance = 0.15
        floor_z = float(np.percentile(local_z, 5))
        keep |= scan_free & (local_z <= floor_z + clearance)
    kept = int(np.count_nonzero(keep))
    if kept == 0 or kept == len(points):
        return points
    return points[keep]


def _load(sources, stride, *, max_height_m=None, return_metadata=False):
    clip_z = (
        float(max_height_m)
        if (max_height_m is not None
            and not isinstance(max_height_m, bool)
            and isinstance(max_height_m, (int, float))
            and math.isfinite(max_height_m) and max_height_m > 0)
        else None
    )
    clouds = []
    local_zs = []
    ground_masks = []
    for node_id, pose, cells, ground, scan, scan_info in sources:
        local = None
        gmask = None
        obs_pts = _unpack(cells) if cells else None
        gnd_pts = _unpack(ground) if ground else None
        if obs_pts is not None and len(obs_pts):
            local = obs_pts
            gmask = np.full(len(obs_pts), -1, dtype=np.int8)
        if gnd_pts is not None and len(gnd_pts):
            gnd_mask = np.ones(len(gnd_pts), dtype=np.int8)
            if local is None:
                local, gmask = gnd_pts, gnd_mask
            else:
                local = np.concatenate((local, gnd_pts))
                gmask = np.concatenate((gmask, gnd_mask))
        if local is None and scan:
            points = _unpack(scan)
            # Pinned scan_info: seven float32 metadata values, then 3x4 transform.
            transform = _matrix(scan_info[28:])
            if points is not None and transform is not None:
                local = _transform(points, transform)   # sensor frame -> node frame
                if clip_z is not None:
                    below = local[local[:, 2] <= clip_z]
                    if len(below):
                        local = below
                gmask = np.zeros(len(local), dtype=np.int8)
        if local is None or not len(local):
            continue
        matrix = _matrix(pose)
        if matrix is None:
            continue
        sampled = local[::stride]
        clouds.append(_transform(sampled, matrix))  # node frame -> map frame
        if return_metadata:
            local_zs.append(sampled[:, 2].copy())
            ground_masks.append(gmask[::stride])
    if return_metadata:
        return clouds, local_zs, ground_masks
    return clouds


def rebuild(database_path, *, max_points, fallback=None, places=(), max_height_m=None,
            occupancy_grid=None, ground_clearance_m=0.15):
    """Return a complete ``sensor/mapping`` packet, or ``fallback`` on any problem."""
    started = time.monotonic()
    try:
        if fallback is None or len(fallback) < 17:
            return fallback
        marker = _marker(fallback)
        flags = fallback[12]
        reference = 'camera_optical' if flags & 8 else 'body' if flags & 16 else None
        database = Path(database_path).resolve()
        connection = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
        try:
            if connection.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
                raise ValueError('database integrity check failed')
            graph = _graph_nodes(connection)
            sources, stride, optimized = _plan(connection, graph, max_points)
            if optimized is not None:
                located = [node_id for node_id in graph if node_id in optimized]
                if located:
                    marker = optimized[max(located)]
            clouds, local_zs, ground_masks = _load(
                sources, stride,
                max_height_m=None if reference == 'camera_optical' else max_height_m,
                return_metadata=True,
            )
            grid = None
            if reference != 'camera_optical':
                grid = (occupancy_grid if occupancy_grid is not None
                        else _build_db_occupancy_grid(connection, graph, optimized))
        finally:
            connection.close()
        if not clouds:
            raise ValueError('no graph node data in database')
        points = np.concatenate(clouds)
        if not len(points) or not np.isfinite(points).all():
            raise ValueError('no finite graph points')
        if grid is not None:
            local_z = np.concatenate(local_zs)
            ground_mask = np.concatenate(ground_masks)
            points = _prune_cleared_obstacles(
                points, local_z, ground_mask, grid, ground_clearance_m=ground_clearance_m
            )
        packet = encode_mapping(points, marker, max_points=int(max_points), pose_reference=reference)
        # Historical caches without optimized poses retain their original marker.
        if optimized is None:
            packet = fallback[:13] + packet[13:]
        log.info('rebuilt saved map snapshot from database: graph_nodes=%d '
                 'points=%d bytes=%d time=%.2fs',
                 len(sources), len(points), len(packet), time.monotonic() - started)
        if optimized is not None:
            for place in places:
                anchor = optimized.get(place.get('node_id'))
                if anchor is not None:
                    update_place_position(place, anchor)
        return packet
    except Exception as error:  # never break saving because diagnostics failed
        log.warning('keeping preview snapshot, database rebuild failed: %s', error)
        return fallback
