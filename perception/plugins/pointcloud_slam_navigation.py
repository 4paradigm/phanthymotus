"""Planar global scan localization in one immutable, body-referenced RTAB-Map segment."""
from __future__ import annotations

import math
import sqlite3
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from utils.cv2_compat import cuda_available
from .pointcloud_slam_snapshot import _matrix, _optimized_poses, _transform, _unpack


# Fit in five height bands so a floor or a common wall alone cannot dominate XY correlation.
_HEIGHTS = np.array([.18, .60, 1.15, 1.70, 2.25, 3.06])
_RESOLUTION = .20  # Fine planar search. ICP and verification use the 3-D reference.
_COARSE_RESOLUTION = .40  # 2x pyramid level for fast 360-deg coarse search.
_COARSE_ANGLE_STEP = 10
_FINE_ANGLE_OFFSETS = (-4., 0., 4.)
_MAX_GLOBAL_FIT_POINTS = 220
_SCAN_RANGE = 6.
_INLIER_DIST = .18
_GLOBAL_ACCEPT_INLIER = .72
_GLOBAL_ACCEPT_MEDIAN = .10
_WINDOW = 22
_MIN_POINTS = 60
_MAX_MATCH_GAP_NS = 15_000_000_000
_GPU_CONV_MIN_AREA = 1_200
_COARSE_PAD = int(math.ceil(_SCAN_RANGE / _COARSE_RESOLUTION)) + 1
_MAX_IPC_FRAME_BYTES = 64 * 1024 * 1024
_GPU_CROSS_KF_MAX_DIST = 38.


def _voxel(points, size):
    if not len(points):
        return points
    cells = np.floor(points / size).astype(np.int32)
    keys = cells.view(np.dtype((np.void, cells.dtype.itemsize * 3))).ravel()
    _, indices = np.unique(keys, return_index=True)
    return np.ascontiguousarray(points[indices], dtype=np.float32)


def _scan(points):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('body scan must contain XYZ points')
    keep = (np.isfinite(points).all(axis=1) & (points[:, 2] >= _HEIGHTS[0])
            & (points[:, 2] < _HEIGHTS[-1]) & (np.hypot(points[:, 0], points[:, 1]) < _SCAN_RANGE))
    return _voxel(points[keep], .11)


_GRID_CACHE_VERSION = 4
_VKF_CACHE_VERSION = 4
_MIN_VISUAL_KEYFRAMES = 120
_MAX_VISUAL_KEYFRAMES = 1000
_ORB_MAX_HAMMING_DIST = 45


def _gpu_visual_match_counts(pairs, kf_idx, kf_poses, *, max_dist=_GPU_CROSS_KF_MAX_DIST, ratio=.75):
    """Count Lowe-ratio ORB matches per keyframe without adjacent-keyframe self-suppression."""
    n_kf = len(kf_poses)
    counts = np.zeros(n_kf, dtype=np.int32)
    if not n_kf:
        return counts
    xy = np.array([p[:2, 3] for p in kf_poses], dtype=float)
    yaws = np.array([_yaw(p) for p in kf_poses], dtype=float)
    for pair in pairs:
        if len(pair) < 2:
            continue
        m0 = pair[0]
        if m0.distance > max_dist:
            continue
        k0 = int(kf_idx[m0.trainIdx])
        # Ignore runner-ups from spatially nearby keyframes of the same view so
        # overlapping keyframes do not cannibalize each other in cross-KF knnMatch.
        second = None
        for m in pair[1:]:
            km = int(kf_idx[m.trainIdx])
            if km == k0:
                second = m
                break
            if (math.hypot(float(xy[km, 0] - xy[k0, 0]), float(xy[km, 1] - xy[k0, 1])) >= 2.5
                    or abs(math.remainder(float(yaws[km] - yaws[k0]), 2 * math.pi)) >= math.radians(50)):
                second = m
                break
        if second is None or m0.distance < ratio * second.distance:
            counts[k0] += 1
    return counts


def _accept_global_match(score, rival, med_err, *, has_visual_query, moved_parallax,
                         best_vm=0, rival_vm=0, scan_points=None):
    """Decide whether a refined global relocalization candidate is safe to lock.

    Scan-only mode preserves the strict parallax + 0.12 uniqueness requirement.
    With live RGB keyframes, enables autonomous stationary lock when strong
    geometry is corroborated by visual matches or a high-precision unique peak.
    """
    if not has_visual_query:
        return (moved_parallax and score >= .78 and (score - rival) >= .12
                and med_err <= _GLOBAL_ACCEPT_MEDIAN)
    if med_err > _GLOBAL_ACCEPT_MEDIAN:
        return False
    # With RANSAC-verified visual inliers, false office-texture aliases collapse to ~0-4,
    # allowing fast, high-recall stationary locks without risking look-alike corridors.
    visual_confirmed = (
        best_vm >= 12
        and best_vm >= max(int(rival_vm * 1.5), rival_vm + 4)
    )
    if visual_confirmed:
        if (best_vm >= 18
                and best_vm >= max(int(rival_vm * 1.8), rival_vm + 6)
                and score >= .65):
            return True
        return score >= _GLOBAL_ACCEPT_INLIER
    # Sparse scans (e.g. pitched-down floor views with < 300 points) can falsely
    # achieve >0.95 inlier fraction on small map patches; require visual confirmation.
    if scan_points is not None and scan_points < 300:
        return False
    # Without strong visual confirmation, require clear geometric uniqueness (margin >= 0.08)
    # or multi-view parallax so narrow-FOV views of straight corridors do not false-lock.
    if score >= .90 and med_err <= .07 and (score - rival) >= .08:
        return True
    if moved_parallax and score >= .78 and (score - rival) >= .08:
        return True
    return score >= .82 and (score - rival) >= .12


def _grid(database, *, stop_event=None, timeout_s=30.):
    import os
    cache_path = database.with_suffix('.grid.npz')
    db_stat = None
    try:
        st = database.stat()
        db_stat = (int(st.st_mtime_ns), int(st.st_size))
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cached:
                if (int(cached.get('cache_ver', 0)) == _GRID_CACHE_VERSION
                        and int(cached['db_mtime_ns']) == db_stat[0]
                        and int(cached['db_size']) == db_stat[1]):
                    data = np.asarray(cached['data'], dtype=np.int8)
                    return dict(
                        width=int(cached['width']), height=int(cached['height']),
                        origin_x=float(cached['origin_x']), origin_y=float(cached['origin_y']),
                        resolution=float(cached['resolution']), data=data,
                    )
    except Exception:
        pass
    uri = database.as_uri() + '?mode=ro&immutable=1'
    process = subprocess.Popen(['motus-saved-grid', uri], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                process.terminate()
                try:
                    process.wait(timeout=1.)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise ValueError('saved occupancy grid export cancelled')
            remaining = deadline - time.monotonic()
            if remaining <= 0.:
                process.kill()
                process.wait()
                raise ValueError('saved occupancy grid export timed out')
            try:
                stdout, stderr = process.communicate(timeout=min(.1, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        raise
    if process.returncode:
        raise ValueError('saved occupancy grid unavailable: ' +
                         stderr[-500:].decode(errors='replace'))
    header, raw = stdout.split(b'\n', 1)
    width, height, x, y, size = header.split()
    width, height = int(width), int(height)
    x, y, size = float(x), float(y), float(size)
    if (width <= 0 or height <= 0 or width * height != len(raw) or size <= 0
            or not np.isfinite([x, y, size]).all()):
        raise ValueError('invalid saved occupancy grid')
    data = np.frombuffer(raw, dtype=np.int8).reshape(height, width).copy()
    # Clear blind-spot unknown (-1) cells along the traversed mapping trajectory,
    # and carve out phantom occupied (100) cells directly on consecutive traversed
    # odometry edges (transient pedestrians, pitch-tilted floor noise, or slight
    # loop overlap). Real-time depth avoidance still guards every physical obstacle.
    try:
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            poses = _optimized_poses(conn)
            edges = []
            odom_edges = []
            try:
                has_link = any(r[0] == 'Link' for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='Link'"))
                if has_link:
                    for fid, tid, ltype in conn.execute('SELECT from_id, to_id, type FROM Link WHERE type IN (0, 1)'):
                        if fid in poses and tid in poses and fid > 0 and tid > 0:
                            pair = (poses[fid][:2, 3], poses[tid][:2, 3])
                            edges.append(pair)
                            if ltype == 0:
                                odom_edges.append(pair)
            except sqlite3.Error:
                edges = []
                odom_edges = []
        ordered = [poses[k][:2, 3] for k in sorted(poses) if k > 0]
        if ordered:
            # Clear blind-spot unknown (-1) cells wide enough for larger-chassis
            # planning envelopes (e.g. turn_radius_m ~0.35 m + margin), while
            # keeping occupied (100) carving conservative at 0.35 m so real
            # walls/furniture beside the path are never erased.
            clear_unk_r = .55
            unk_rad = int(math.ceil(clear_unk_r / size))
            uyy, uxx = np.ogrid[-unk_rad:unk_rad + 1, -unk_rad:unk_rad + 1]
            unk_disk = (uxx * uxx + uyy * uyy) * (size * size) <= clear_unk_r * clear_unk_r
            pts = list(ordered)
            seg_pairs = edges if edges else list(zip(ordered, ordered[1:]))
            for pt, nxt in seg_pairs:
                d = float(np.linalg.norm(nxt - pt))
                if 0. < d < 2.0:
                    steps = max(1, int(math.ceil(d / (size * .5))))
                    for s in range(1, steps):
                        pts.append(pt + (nxt - pt) * (s / steps))
            for px, py in pts:
                gx, gy = int(math.floor((px - x) / size)), int(math.floor((py - y) / size))
                y0, y1 = max(0, gy - unk_rad), min(height, gy + unk_rad + 1)
                x0, x1 = max(0, gx - unk_rad), min(width, gx + unk_rad + 1)
                if y0 >= y1 or x0 >= x1:
                    continue
                sub = unk_disk[y0 - (gy - unk_rad):y1 - (gy - unk_rad), x0 - (gx - unk_rad):x1 - (gx - unk_rad)]
                patch = data[y0:y1, x0:x1]
                patch[sub & (patch == -1)] = 0
            # Carve occupied cells along the robot's own consecutive traversed path.
            clear_occ_r = .45
            occ_rad = int(math.ceil(clear_occ_r / size))
            oyy, oxx = np.ogrid[-occ_rad:occ_rad + 1, -occ_rad:occ_rad + 1]
            occ_disk = (oxx * oxx + oyy * oyy) * (size * size) <= clear_occ_r * clear_occ_r
            occ_pts = list(ordered)
            occ_pairs = odom_edges if odom_edges else list(zip(ordered, ordered[1:]))
            for pt, nxt in occ_pairs:
                d = float(np.linalg.norm(nxt - pt))
                if 0. < d < 1.5:
                    steps = max(1, int(math.ceil(d / (size * .5))))
                    for s in range(1, steps):
                        occ_pts.append(pt + (nxt - pt) * (s / steps))
            for px, py in occ_pts:
                gx, gy = int(math.floor((px - x) / size)), int(math.floor((py - y) / size))
                y0, y1 = max(0, gy - occ_rad), min(height, gy + occ_rad + 1)
                x0, x1 = max(0, gx - occ_rad), min(width, gx + occ_rad + 1)
                if y0 >= y1 or x0 >= x1:
                    continue
                sub = occ_disk[y0 - (gy - occ_rad):y1 - (gy - occ_rad), x0 - (gx - occ_rad):x1 - (gx - occ_rad)]
                patch = data[y0:y1, x0:x1]
                patch[sub & (patch == 100)] = 0
    except sqlite3.Error:
        pass
    _fill_unknown_speckles(data)
    _clear_isolated_occupied_speckles(data)
    result = dict(width=width, height=height, origin_x=x, origin_y=y, resolution=size, data=data)
    if db_stat is not None:
        tmp_path = database.with_name(f'.{database.stem}.{os.getpid()}.grid.tmp.npz')
        try:
            np.savez_compressed(
                tmp_path, cache_ver=_GRID_CACHE_VERSION,
                db_mtime_ns=db_stat[0], db_size=db_stat[1],
                width=width, height=height, origin_x=x, origin_y=y,
                resolution=size, data=data,
            )
            os.replace(tmp_path, cache_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
    return result


def _clear_isolated_occupied_speckles(data, *, max_area=2):
    """Clear tiny isolated occupied (100) speckles completely surrounded by free (0) cells."""
    height, width = data.shape
    if height < 3 or width < 3:
        return
    occ = data == 100
    if not np.any(occ[1:-1, 1:-1]):
        return
    visited = np.zeros((height, width), dtype=np.bool_)
    ys, xs = np.nonzero(occ[1:-1, 1:-1])
    for sy, sx in zip(ys + 1, xs + 1):
        sy, sx = int(sy), int(sx)
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        queue = deque([(sy, sx)])
        component = [(sy, sx)]
        valid = True
        while queue:
            cy, cx = queue.popleft()
            if cy == 0 or cy == height - 1 or cx == 0 or cx == width - 1:
                valid = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if not (0 <= ny < height and 0 <= nx < width):
                        valid = False
                        continue
                    val = int(data[ny, nx])
                    if val == 100:
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            if len(component) < max_area:
                                component.append((ny, nx))
                                queue.append((ny, nx))
                            else:
                                valid = False
                    elif val != 0:
                        valid = False
        if valid and len(component) <= max_area:
            for cy, cx in component:
                data[cy, cx] = 0


def _fill_unknown_speckles(data, *, max_area=25):
    """Fill small isolated unknown (-1) speckles enclosed purely by free (0) cells."""
    height, width = data.shape
    if height < 3 or width < 3:
        return
    unknown = data == -1
    if not np.any(unknown[1:-1, 1:-1]):
        return
    free = data == 0
    adj_free = np.zeros_like(unknown)
    adj_free[1:-1, 1:-1] = (
        unknown[1:-1, 1:-1]
        & (free[:-2, 1:-1] | free[2:, 1:-1] | free[1:-1, :-2] | free[1:-1, 2:])
    )
    seeds = np.argwhere(adj_free)
    if not len(seeds):
        return
    visited = np.zeros((height, width), dtype=np.bool_)
    for sy, sx in seeds:
        sy, sx = int(sy), int(sx)
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        queue = deque([(sy, sx)])
        component = [(sy, sx)]
        component_set = {(sy, sx)}
        valid = True
        while queue:
            cy, cx = queue.popleft()
            if cy == 0 or cy == height - 1 or cx == 0 or cx == width - 1:
                valid = False
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if not (0 <= ny < height and 0 <= nx < width):
                    valid = False
                    continue
                val = int(data[ny, nx])
                if val == -1:
                    if visited[ny, nx]:
                        if (ny, nx) not in component_set:
                            valid = False
                    else:
                        visited[ny, nx] = True
                        if len(component) < max_area:
                            component.append((ny, nx))
                            component_set.add((ny, nx))
                            queue.append((ny, nx))
                        else:
                            valid = False
                elif val != 0:
                    valid = False
        if valid:
            for cy, cx in component:
                data[cy, cx] = 0


def _reference(database):
    points = []
    with closing(sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)) as conn:
        poses = _optimized_poses(conn)
        if not poses:
            raise ValueError('saved optimized graph required for navigation')
        for node_id, scan, info in conn.execute('SELECT id,scan,scan_info FROM Data WHERE scan IS NOT NULL'):
            if node_id <= 0 or node_id not in poses or not info:
                continue
            mount, sensor = _matrix(info[28:]), _unpack(scan)
            if mount is not None and sensor is not None:
                body = _scan(_transform(sensor, mount))
                if len(body):
                    # Level each node's scan to pure planar (x, y, yaw) at z=0 so planar
                    # localization is immune to both Z drift and roll/pitch tilt in legacy 6-DoF maps.
                    p = poses[node_id]
                    pose_flat = _planar(float(p[0, 3]), float(p[1, 3]), _yaw(p))
                    points.append(_transform(body, pose_flat))
    if not points:
        raise ValueError('saved optimized graph has no XYZ scans')
    height = float(np.median([p[2, 3] for i, p in poses.items() if i > 0]))
    reference = _voxel(np.concatenate(points), .09)
    return reference, height


def _rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _planar(x, y, yaw):
    pose = np.eye(4)
    pose[:2, :2] = _rotation(yaw)
    pose[:2, 3] = x, y
    return pose


def _yaw(pose):
    return math.atan2(pose[1, 0], pose[0, 0])


def _near(a, b):
    return (np.linalg.norm(a[:2, 3] - b[:2, 3]) < .8 and
            abs(math.remainder(_yaw(a) - _yaw(b), 2 * math.pi)) < math.radians(18))


def _build_layers(reference, origin, resolution, sigma, cv2):
    shape = np.ceil((reference[:, :2].max(axis=0) + 1 - origin) / resolution)
    if shape.prod() > 2_000_000:
        raise ValueError('saved map exceeds planar search capacity')
    grid_shape = shape[::-1].astype(int)
    layers = []
    for lo, hi in zip(_HEIGHTS, _HEIGHTS[1:]):
        band = reference[(reference[:, 2] >= lo) & (reference[:, 2] < hi), :2]
        x, y = np.rint((band - origin) / resolution).astype(int).T
        raster = np.ones(grid_shape, dtype=np.uint8)
        raster[y, x] = 0
        if len(band):
            distance = cv2.distanceTransform(raster, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            raster = np.exp(-.5 * (distance * resolution / sigma) ** 2).astype(np.float32, copy=False)
        else:
            raster = np.zeros(grid_shape, dtype=np.float32)
        layers.append(raster)
        time.sleep(0)
    return layers


def _decode_gray(image_or_bytes, cv2):
    if image_or_bytes is None:
        return None
    if isinstance(image_or_bytes, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(image_or_bytes, dtype=np.uint8)
        if not arr.size:
            return None
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    else:
        img = np.asarray(image_or_bytes)
        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.ndim == 2:
            gray = img
        else:
            return None
    if gray is None or gray.size == 0:
        return None
    return gray


def _orb_features(image_or_bytes, cv2, orb, *, orb_gpu=None):
    """Extract ORB 2D keypoints (float32 Nx2) and descriptors (uint8 Nx32)."""
    if image_or_bytes is None or (orb is None and orb_gpu is None):
        return None, None
    gray = _decode_gray(image_or_bytes, cv2)
    if gray is None:
        return None, None
    if orb_gpu is not None and gray.shape[0] >= 64 and gray.shape[1] >= 64:
        try:
            gpu_gray = cv2.cuda_GpuMat()
            gpu_gray.upload(np.ascontiguousarray(gray, dtype=np.uint8))
            gpu_kp, gpu_des = orb_gpu.detectAndComputeAsync(gpu_gray, None)
            if gpu_des is None or gpu_des.empty():
                return None, None
            des = gpu_des.download()
            if des is None or len(des) < 8:
                return None, None
            kps = orb_gpu.convert(gpu_kp)
            if kps is None or len(kps) != len(des):
                return None, None
            pts = np.asarray([kp.pt for kp in kps], dtype=np.float32)
            return pts, np.ascontiguousarray(des, dtype=np.uint8)
        except Exception:
            pass
    if orb is None:
        return None, None
    kps, des = orb.detectAndCompute(gray, None)
    if des is None or len(des) < 8:
        return None, None
    pts = None
    if kps is not None and len(kps) == len(des) and all(hasattr(kp, 'pt') for kp in kps):
        pts = np.asarray([kp.pt for kp in kps], dtype=np.float32)
    return pts, np.ascontiguousarray(des, dtype=np.uint8)


def _orb_descriptors(image_or_bytes, cv2, orb, *, orb_gpu=None):
    _, des = _orb_features(image_or_bytes, cv2, orb, orb_gpu=orb_gpu)
    return des


def _dynamic_max_keyframes(distinct_poses):
    """Scale visual keyframe budget with explored map size, bounded for memory/latency."""
    if not distinct_poses:
        return _MIN_VISUAL_KEYFRAMES
    xy = np.array([p[:2, 3] for p in distinct_poses], dtype=float)
    span_x = float(xy[:, 0].max() - xy[:, 0].min()) + 2.0
    span_y = float(xy[:, 1].max() - xy[:, 1].min()) + 2.0
    area_budget = int(math.ceil(span_x * span_y * 2.5))
    budget = max(_MIN_VISUAL_KEYFRAMES, len(distinct_poses), area_budget)
    return min(_MAX_VISUAL_KEYFRAMES, budget)


def _unpack_rtabmap_calibration(blob, img_w, img_h):
    """Parse RTAB-Map Data.calibration (fx, fy, cx, cy + 3x4 local_transform)."""
    import struct
    if not blob or len(blob) < 64:
        return None, None
    # RTAB-Map DBDriverSqlite3 writes either 4*f32 + 12*f32 (64B) or
    # 2*i32 (w,h) + 4*f32 + 12*f32 (72B) per camera model.
    for offset in (0, 8):
        if len(blob) < offset + 64:
            continue
        fx, fy, cx, cy = struct.unpack_from('<ffff', blob, offset)
        if not (50.0 < fx < 4000.0 and 50.0 < fy < 4000.0
                and 0.0 < cx < max(img_w, 1) * 1.1 and 0.0 < cy < max(img_h, 1) * 1.1):
            continue
        vals = np.frombuffer(blob, dtype='<f4', count=12, offset=offset + 16).reshape(3, 4).astype(float)
        if not np.isfinite(vals).all():
            continue
        rot = vals[:3, :3]
        if float(np.max(np.abs(rot.T @ rot - np.eye(3)))) > 0.05:
            continue
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :] = vals
        return K, tf
    return None, None


def _keyframe_pts3d(pts_2d, depth_blob, cal_blob, img_w, img_h, cv2):
    """Back-project keyframe 2D ORB keypoints into body-frame 3D using Data.depth + calibration."""
    if pts_2d is None or not len(pts_2d) or not depth_blob or not cal_blob:
        return None, None, None
    K, local_tf = _unpack_rtabmap_calibration(cal_blob, img_w, img_h)
    if K is None or local_tf is None:
        return None, None, None
    try:
        arr = np.frombuffer(depth_blob, dtype=np.uint8)
        depth = cv2.imdecode(arr, getattr(cv2, 'IMREAD_UNCHANGED', -1))
    except Exception:
        return None, None, None
    if depth is None or depth.ndim != 2 or depth.size == 0:
        return None, None, None
    dh, dw = depth.shape
    scale_x = dw / float(max(img_w, 1))
    scale_y = dh / float(max(img_h, 1))
    us = np.clip(np.rint(pts_2d[:, 0] * scale_x).astype(int), 0, dw - 1)
    vs = np.clip(np.rint(pts_2d[:, 1] * scale_y).astype(int), 0, dh - 1)
    raw_z = depth[vs, us].astype(np.float64)
    z_m = raw_z * 0.001 if depth.dtype == np.uint16 else raw_z
    pts3d = np.full((len(pts_2d), 3), np.nan, dtype=np.float32)
    valid = np.isfinite(z_m) & (z_m >= 0.25) & (z_m <= 5.5)
    if int(np.count_nonzero(valid)) < 8:
        return None, None, None
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    zv = z_m[valid]
    xv = (pts_2d[valid, 0] - cx) * zv / fx
    yv = (pts_2d[valid, 1] - cy) * zv / fy
    cam_pts = np.column_stack((xv, yv, zv))
    body_pts = _transform(cam_pts, local_tf)
    pts3d[valid] = body_pts.astype(np.float32)
    return pts3d, K, local_tf


def _visual_keyframes(database, cv2, orb, *, orb_gpu=None, max_keyframes=None):
    if (orb is None and orb_gpu is None) or not hasattr(cv2, 'imdecode'):
        return []
    import os
    cache_path = database.with_suffix('.vkf.npz') if max_keyframes is None else None
    use_gpu_flag = 1 if orb_gpu is not None else 0
    db_stat = None
    if cache_path is not None:
        try:
            st = database.stat()
            db_stat = (int(st.st_mtime_ns), int(st.st_size))
            if cache_path.is_file():
                with np.load(cache_path, allow_pickle=False) as cached:
                    if (int(cached.get('cache_ver', 0)) == _VKF_CACHE_VERSION
                            and int(cached['db_mtime_ns']) == db_stat[0]
                            and int(cached['db_size']) == db_stat[1]
                            and int(cached.get('use_gpu', -1)) == use_gpu_flag):
                        poses_arr = np.asarray(cached['poses'], dtype=float)
                        des_flat = np.asarray(cached['des'], dtype=np.uint8)
                        pts_flat = np.asarray(cached['pts'], dtype=np.float32)
                        pts3d_flat = np.asarray(cached['pts3d'], dtype=np.float32) if 'pts3d' in cached else None
                        ks_arr = np.asarray(cached['Ks'], dtype=float) if 'Ks' in cached else None
                        tfs_arr = np.asarray(cached['local_tfs'], dtype=float) if 'local_tfs' in cached else None
                        offsets = np.asarray(cached['offsets'], dtype=np.int64)
                        if len(poses_arr) + 1 == len(offsets) and len(pts_flat) == len(des_flat):
                            out = []
                            for i in range(len(poses_arr)):
                                if offsets[i + 1] <= offsets[i]:
                                    continue
                                s, e = int(offsets[i]), int(offsets[i + 1])
                                p3 = np.ascontiguousarray(pts3d_flat[s:e]) if pts3d_flat is not None else None
                                K_i = ks_arr[i].copy() if ks_arr is not None and np.isfinite(ks_arr[i]).all() and ks_arr[i, 0, 0] > 0 else None
                                tf_i = tfs_arr[i].copy() if tfs_arr is not None and np.isfinite(tfs_arr[i]).all() and K_i is not None else None
                                out.append((poses_arr[i].copy(),
                                            np.ascontiguousarray(des_flat[s:e]),
                                            np.ascontiguousarray(pts_flat[s:e]),
                                            p3, K_i, tf_i))
                            return out
        except Exception:
            pass
    keyframes = []
    try:
        with closing(sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)) as conn:
            cols = {row[1] for row in conn.execute('PRAGMA table_info(Data)')}
            if 'image' not in cols:
                return []
            has_depth_cal = ('depth' in cols) and ('calibration' in cols)
            poses = _optimized_poses(conn)
            if not poses:
                return []
            avail_ids = [
                row[0] for row in conn.execute('SELECT id FROM Data WHERE image IS NOT NULL ORDER BY id')
                if row[0] > 0 and row[0] in poses
            ]
            # Select spatially/angularly distinct poses across the whole trajectory first,
            # then scale budget with map size so large multi-room maps stay well covered.
            distinct = []
            for nid in avail_ids:
                pose = poses[nid]
                planar = _planar(float(pose[0, 3]), float(pose[1, 3]), _yaw(pose))
                if any(np.linalg.norm(planar[:2, 3] - prev[:2, 3]) < .45
                       and abs(math.remainder(_yaw(planar) - _yaw(prev), 2 * math.pi)) < math.radians(14)
                       for _, prev in distinct):
                    continue
                distinct.append((nid, planar))
            limit = (_dynamic_max_keyframes([p for _, p in distinct])
                     if max_keyframes is None else max(1, int(max_keyframes)))
            if len(distinct) > limit:
                pick = np.linspace(0, len(distinct) - 1, limit, dtype=int)
                distinct = [distinct[int(i)] for i in pick]
            if not distinct:
                return []
            planar_by_id = {nid: planar for nid, planar in distinct}
            placeholders = ','.join('?' for _ in distinct)
            sel_cols = 'id, image, depth, calibration' if has_depth_cal else 'id, image'
            for row in conn.execute(
                f'SELECT {sel_cols} FROM Data WHERE id IN ({placeholders}) ORDER BY id',
                [nid for nid, _ in distinct],
            ):
                node_id = row[0]
                blob = row[1]
                depth_blob = row[2] if has_depth_cal else None
                cal_blob = row[3] if has_depth_cal else None
                if not blob:
                    continue
                gray = _decode_gray(blob, cv2)
                if gray is None:
                    continue
                pts, des = _orb_features(gray, cv2, orb, orb_gpu=orb_gpu)
                time.sleep(0)
                if des is not None:
                    pts_arr = pts if pts is not None else np.zeros((len(des), 2), dtype=np.float32)
                    p3, K_i, tf_i = (
                        _keyframe_pts3d(pts, depth_blob, cal_blob, gray.shape[1], gray.shape[0], cv2)
                        if (pts is not None and has_depth_cal) else (None, None, None)
                    )
                    keyframes.append((planar_by_id[node_id], des, pts_arr, p3, K_i, tf_i))
    except sqlite3.Error:
        return []
    if cache_path is not None and db_stat is not None and keyframes:
        try:
            poses_arr = np.asarray([k[0] for k in keyframes], dtype=float)
            des_flat = np.ascontiguousarray(np.vstack([k[1] for k in keyframes]), dtype=np.uint8)
            pts_flat = np.ascontiguousarray(np.vstack([k[2] for k in keyframes]), dtype=np.float16)
            pts3d_list = [
                (k[3] if k[3] is not None else np.full((len(k[1]), 3), np.nan, dtype=np.float32))
                for k in keyframes
            ]
            pts3d_flat = np.ascontiguousarray(np.vstack(pts3d_list), dtype=np.float16)
            ks_arr = np.asarray([k[4] if k[4] is not None else np.zeros((3, 3)) for k in keyframes], dtype=np.float32)
            tfs_arr = np.asarray([k[5] if k[5] is not None else np.eye(4) for k in keyframes], dtype=np.float32)
            offsets = np.zeros(len(keyframes) + 1, dtype=np.int64)
            np.cumsum([len(k[1]) for k in keyframes], out=offsets[1:])
            tmp = cache_path.with_name(f'.{cache_path.name}.{os.getpid()}.tmp.npz')
            np.savez(
                tmp,
                cache_ver=np.int32(_VKF_CACHE_VERSION),
                db_mtime_ns=np.int64(db_stat[0]),
                db_size=np.int64(db_stat[1]),
                use_gpu=np.int32(use_gpu_flag),
                poses=poses_arr,
                des=des_flat,
                pts=pts_flat,
                pts3d=pts3d_flat,
                Ks=ks_arr,
                local_tfs=tfs_arr,
                offsets=offsets,
            )
            os.replace(tmp, cache_path)
        except Exception:
            pass
    return keyframes


def _orb_match_pnp(des_q, des_kf, bf, *, pts_q=None, pts_kf=None, pts3d_kf=None,
                   K=None, local_tf=None, kf_pose=None, cv2=None,
                   max_dist=_ORB_MAX_HAMMING_DIST):
    """Count RANSAC-verified ORB matches, using 3D-2D solvePnPRansac when depth+K exist.

    Returns `(inlier_count, metric_map_pose_or_None)`.
    """
    if des_q is None or des_kf is None or len(des_q) < 2 or len(des_kf) < 2:
        return 0, None
    pairs = bf.knnMatch(des_q, des_kf, k=2)
    good = [
        pair[0] for pair in pairs
        if len(pair) == 2 and pair[0].distance <= max_dist and pair[0].distance < .75 * pair[1].distance
    ]
    if pts_q is None or pts_kf is None or cv2 is None or len(good) < 8:
        return len(good), None
    # Prefer metric 3D-2D solvePnPRansac when keyframe 3D body points + intrinsics are available.
    if (pts3d_kf is not None and K is not None and local_tf is not None and kf_pose is not None
            and hasattr(cv2, 'solvePnPRansac') and hasattr(cv2, 'Rodrigues')):
        obj_list, img_list = [], []
        for m in good:
            p3 = pts3d_kf[m.trainIdx]
            if np.isfinite(p3).all():
                obj_list.append(p3)
                img_list.append(pts_q[m.queryIdx])
        if len(obj_list) >= 8:
            obj_pts = np.asarray(obj_list, dtype=np.float64)
            img_pts = np.asarray(img_list, dtype=np.float64)
            try:
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    obj_pts, img_pts, K, None,
                    iterationsCount=100, reprojectionError=6.0, confidence=0.99,
                    flags=getattr(cv2, 'SOLVEPNP_EPNP', 1),
                )
                if ok and inliers is not None and len(inliers) >= 8:
                    n_in = int(len(inliers))
                    R_ck, _ = cv2.Rodrigues(rvec)
                    cam_from_kf_body = np.eye(4, dtype=np.float64)
                    cam_from_kf_body[:3, :3] = R_ck
                    cam_from_kf_body[:3, 3] = tvec.ravel()
                    # Map query body pose into map frame: map_from_q = kf_pose @ inv(cam_from_kf) @ inv(local_tf)
                    rel_body = np.linalg.inv(cam_from_kf_body) @ np.linalg.inv(local_tf)
                    if np.isfinite(rel_body).all() and float(np.linalg.norm(rel_body[:2, 3])) <= 6.0:
                        q_map = kf_pose @ rel_body
                        return n_in, _planar(float(q_map[0, 3]), float(q_map[1, 3]), _yaw(q_map))
                    return n_in, None
                return 0, None
            except Exception:
                pass
    if not hasattr(cv2, 'findFundamentalMat'):
        return len(good), None
    src = np.asarray([pts_q[m.queryIdx] for m in good], dtype=np.float32)
    dst = np.asarray([pts_kf[m.trainIdx] for m in good], dtype=np.float32)
    if float(np.std(src[:, 0]) + np.std(src[:, 1])) < 1.0 or float(np.std(dst[:, 0]) + np.std(dst[:, 1])) < 1.0:
        return 0, None
    try:
        flag = getattr(cv2, 'FM_RANSAC', 8)
        _, mask = cv2.findFundamentalMat(src, dst, flag, 3.0, 0.99)
        if mask is None:
            return 0, None
        return int(np.count_nonzero(mask)), None
    except Exception:
        return len(good), None


def _orb_match_count(des_q, des_kf, bf, *, pts_q=None, pts_kf=None, cv2=None,
                     max_dist=_ORB_MAX_HAMMING_DIST):
    return _orb_match_pnp(
        des_q, des_kf, bf, pts_q=pts_q, pts_kf=pts_kf, cv2=cv2, max_dist=max_dist,
    )[0]


class SavedMapNavigation:
    """Own one serial worker per selected segment. No methods perform ROS I/O."""
    _accepts_stop_event = True
    _supports_subprocess = True

    def __init__(self, database_path, *, stop_event=None):
        import cv2

        database = Path(database_path).resolve(strict=True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            if stop_event is not None:
                grid_future = pool.submit(_grid, database, stop_event=stop_event)
            else:
                grid_future = pool.submit(_grid, database)
            self._reference, self._height = _reference(database)
            if stop_event is not None and stop_event.is_set():
                grid_future.result()
                raise ValueError('saved occupancy grid export cancelled')
            self._tree = cv2.flann_Index(self._reference, dict(algorithm=1, trees=4))
            self._origin = np.floor(self._reference[:, :2].min(axis=0) / _RESOLUTION) * _RESOLUTION - 1
            self._layers = _build_layers(self._reference, self._origin, _RESOLUTION, .14, cv2)
            self._coarse_layers = _build_layers(self._reference, self._origin, _COARSE_RESOLUTION, .32, cv2)
            use_cuda = cuda_available() and hasattr(cv2, 'cuda')
            self._conv_gpu = None
            self._coarse_layers_gpu = None
            self._padded_coarse_layers_gpu = None
            self._padded_coarse_layers_cpu = [
                np.pad(layer, ((_COARSE_PAD, _COARSE_PAD), (_COARSE_PAD, _COARSE_PAD)), mode='constant')
                for layer in self._coarse_layers
            ]
            if (use_cuda and self._coarse_layers
                    and self._coarse_layers[0].size >= _GPU_CONV_MIN_AREA
                    and hasattr(cv2.cuda, 'createConvolution')
                    and hasattr(cv2.cuda, 'copyMakeBorder')):
                try:
                    self._conv_gpu = cv2.cuda.createConvolution()
                    layers_gpu = []
                    padded_gpu = []
                    for layer in self._coarse_layers:
                        gm = cv2.cuda_GpuMat()
                        gm.upload(np.ascontiguousarray(layer, dtype=np.float32))
                        layers_gpu.append(gm)
                        padded_gpu.append(
                            cv2.cuda.copyMakeBorder(
                                gm, _COARSE_PAD, _COARSE_PAD, _COARSE_PAD, _COARSE_PAD,
                                cv2.BORDER_CONSTANT, 0.,
                            )
                        )
                    self._coarse_layers_gpu = layers_gpu
                    self._padded_coarse_layers_gpu = padded_gpu
                except Exception:
                    self._conv_gpu = None
                    self._coarse_layers_gpu = None
                    self._padded_coarse_layers_gpu = None
            self._orb_gpu = self._bf_gpu = None
            self._visual_all_des_gpu = None
            self._visual_kf_idx = None
            if hasattr(cv2, 'ORB_create') and hasattr(cv2, 'BFMatcher'):
                self._orb = cv2.ORB_create(400)
                self._bf = cv2.BFMatcher(cv2.NORM_HAMMING)
                if (use_cuda and hasattr(cv2.cuda, 'ORB_create')
                        and hasattr(cv2.cuda, 'DescriptorMatcher_createBFMatcher')):
                    try:
                        self._orb_gpu = cv2.cuda.ORB_create(400)
                        self._bf_gpu = cv2.cuda.DescriptorMatcher_createBFMatcher(cv2.NORM_HAMMING)
                        # Warm up CUDA ORB context during parallel load so the first global search is fast.
                        _warm = cv2.cuda_GpuMat()
                        _warm.upload(np.zeros((64, 64), dtype=np.uint8))
                        self._orb_gpu.detectAndComputeAsync(_warm, None)
                    except Exception:
                        self._orb_gpu = self._bf_gpu = None
                self._visual_keyframes = _visual_keyframes(
                    database, cv2, self._orb, orb_gpu=self._orb_gpu)
                if self._bf_gpu is not None and self._visual_keyframes:
                    try:
                        all_des = np.ascontiguousarray(
                            np.vstack([kf[1] for kf in self._visual_keyframes]),
                            dtype=np.uint8,
                        )
                        kf_idx = np.concatenate([
                            np.full(len(kf[1]), i, dtype=np.int32)
                            for i, kf in enumerate(self._visual_keyframes)
                        ])
                        all_gpu = cv2.cuda_GpuMat()
                        all_gpu.upload(all_des)
                        self._visual_all_des_gpu = all_gpu
                        self._visual_kf_idx = kf_idx
                    except Exception:
                        self._visual_all_des_gpu = None
                        self._visual_kf_idx = None
            else:
                self._orb = self._bf = None
                self._visual_keyframes = []
            self.grid = grid_future.result()
        self.reset()

    def reset(self):
        self._window = deque(maxlen=_WINDOW)
        self._regular_search_stamp = 0
        self._last_search = None
        self._last_search_frames = 0
        self._frames_seen = 0
        self._correction = None
        self._last_mapped = None
        self._stamp = 0
        self._match_stamp = 0
        self._match_odom = None
        self._icp_sigma = 0.15
        self._hypotheses = []

    def _nearest(self, points, *, checks=16):
        indices, squared = self._tree.knnSearch(np.ascontiguousarray(points, dtype=np.float32),
                                                1, params=dict(checks=checks))
        return indices.ravel(), np.sqrt(squared.ravel())

    def _refine(self, fit, pose, steps=16, *, checks=16, adaptive_thresh=None):
        # Fit XY/yaw around the predicted base centre using KISS-ICP-style adaptive
        # correspondence cutoff + Geman-McClure robust kernel to reject dynamic obstacles.
        pose = pose.copy()
        cutoff = float(adaptive_thresh) if adaptive_thresh is not None else .40
        sigma = max(.05, cutoff / 3.0) if adaptive_thresh is not None else .14
        kappa = sigma * sigma
        for _ in range(steps):
            moved = _transform(fit, pose)
            ids, distances = self._nearest(moved, checks=checks)
            take = distances < cutoff
            if np.count_nonzero(take) < 15:
                break
            arm = moved[take, :2] - pose[:2, 3]
            diff = self._reference[ids[take], :2] - moved[take, :2]
            d2 = distances[take] * distances[take]
            w = (kappa / (kappa + d2)) ** 2
            ax, ay = arm[:, 0], arm[:, 1]
            dx, dy = diff[:, 0], diff[:, 1]
            sw = float(np.sum(w))
            if sw < 1e-9:
                break
            wax = float(np.dot(w, ax))
            way = float(np.dot(w, ay))
            H = np.array([[sw, 0., -way],
                          [0., sw, wax],
                          [-way, wax, float(np.dot(w, ax * ax + ay * ay)) + 1e-9]])
            b = np.array([float(np.dot(w, dx)),
                          float(np.dot(w, dy)),
                          float(np.dot(w, ax * dy - ay * dx))])
            try:
                delta = np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                break
            pose[:2, 3] += delta[:2]
            pose[:2, :3] = _rotation(delta[2]) @ pose[:2, :3]
            if np.linalg.norm(delta) < .0004:
                break
        return pose

    def _validation(self, points, pose):
        distances = self._nearest(_transform(points, pose))[1]
        return float(np.mean(distances < _INLIER_DIST)), float(np.median(distances))

    def _sparse_score_patch(self, band_points, yaw, cx, cy, half=2):
        rot_t = _rotation(yaw).T
        offsets_1d = np.arange(-half, half + 1, dtype=int)
        gy, gx = np.meshgrid(cy + offsets_1d, cx + offsets_1d, indexing='ij')
        gx_flat = gx.ravel()[:, None]
        gy_flat = gy.ravel()[:, None]
        scores = np.zeros(gx_flat.shape[0], dtype=np.float32)
        for layer, pts in zip(self._layers, band_points):
            if not len(pts):
                continue
            h, w = layer.shape
            oxy = np.rint((pts @ rot_t) / _RESOLUTION).astype(int)
            xs = gx_flat + oxy[:, 0][None, :]
            ys = gy_flat + oxy[:, 1][None, :]
            valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            scores += np.where(valid, layer[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)], 0.).sum(axis=1)
        best_idx = int(np.argmax(scores))
        return float(scores[best_idx]), int(gx_flat[best_idx, 0]), int(gy_flat[best_idx, 0])

    def _candidates(self, fit):
        import cv2

        if not len(fit):
            return []
        bands = np.searchsorted(_HEIGHTS, fit[:, 2], side='right') - 1
        band_points = [fit[bands == i, :2] for i in range(len(self._layers))]
        max_r = float(np.max(np.linalg.norm(fit[:, :2], axis=1)))
        coarse_radius = int(np.ceil(max_r / _COARSE_RESOLUTION)) + 1
        coarse_shape = self._coarse_layers[0].shape
        h_c, w_c = coarse_shape
        padded_gpu = None
        use_prepad_gpu = (
            self._conv_gpu is not None
            and getattr(self, '_padded_coarse_layers_gpu', None) is not None
            and coarse_radius <= _COARSE_PAD
        )
        if use_prepad_gpu:
            padded_gpu = self._padded_coarse_layers_gpu
            pad_r = _COARSE_PAD
        elif self._conv_gpu is not None and self._coarse_layers_gpu is not None:
            try:
                pad_r = coarse_radius
                padded_gpu = [
                    cv2.cuda.copyMakeBorder(lg, pad_r, pad_r, pad_r, pad_r, cv2.BORDER_CONSTANT, 0.)
                    for lg in self._coarse_layers_gpu
                ]
            except Exception:
                padded_gpu = None
                pad_r = coarse_radius
        else:
            pad_r = _COARSE_PAD if coarse_radius <= _COARSE_PAD else coarse_radius
        padded_cpu = (
            getattr(self, '_padded_coarse_layers_cpu', None)
            if pad_r == _COARSE_PAD else None
        )
        if padded_cpu is None and padded_gpu is None:
            padded_cpu = [
                np.pad(layer, ((pad_r, pad_r), (pad_r, pad_r)), mode='constant')
                for layer in self._coarse_layers
            ]
        has_gpu_add = hasattr(cv2, 'cuda') and hasattr(cv2.cuda, 'add')
        coarse_candidates = []
        for angle in range(-180, 180, _COARSE_ANGLE_STEP):
            yaw = math.radians(angle)
            rot_t = _rotation(yaw).T
            score = None
            score_gpu = None
            for idx, (layer, pts) in enumerate(zip(self._coarse_layers, band_points)):
                if not len(pts):
                    continue
                oxy = np.rint((pts @ rot_t) / _COARSE_RESOLUTION).astype(int)
                if padded_gpu is not None:
                    try:
                        xy = oxy + pad_r
                        kernel = np.zeros((pad_r * 2 + 1, pad_r * 2 + 1), np.float32)
                        np.add.at(kernel, (xy[:, 1], xy[:, 0]), 1.)
                        k_gpu = cv2.cuda_GpuMat()
                        k_gpu.upload(kernel)
                        conv_out = self._conv_gpu.convolve(padded_gpu[idx], k_gpu, ccorr=True)
                        if has_gpu_add:
                            score_gpu = conv_out if score_gpu is None else cv2.cuda.add(score_gpu, conv_out)
                        else:
                            part = conv_out.download()
                            score = part if score is None else (score + part)
                        continue
                    except Exception:
                        padded_gpu = None
                        if padded_cpu is None:
                            padded_cpu = [
                                np.pad(ly, ((pad_r, pad_r), (pad_r, pad_r)), mode='constant')
                                for ly in self._coarse_layers
                            ]
                # Sparse CPU fallback: accumulate only occupied kernel offsets instead of dense filter2D.
                if score is None:
                    score = np.zeros(coarse_shape, dtype=np.float32)
                uniq, counts = np.unique(oxy, axis=0, return_counts=True)
                pad_layer = padded_cpu[idx]
                for (dx, dy), cnt in zip(uniq.tolist(), counts.tolist()):
                    y0 = pad_r + dy
                    x0 = pad_r + dx
                    if 0 <= y0 and y0 + h_c <= pad_layer.shape[0] and 0 <= x0 and x0 + w_c <= pad_layer.shape[1]:
                        if cnt == 1:
                            score += pad_layer[y0:y0 + h_c, x0:x0 + w_c]
                        else:
                            score += float(cnt) * pad_layer[y0:y0 + h_c, x0:x0 + w_c]
            if score_gpu is not None:
                gpu_part = score_gpu.download()
                score = gpu_part if score is None else (score + gpu_part)
            if score is None:
                score = np.zeros(coarse_shape, dtype=np.float32)
            for _ in range(4):
                y, x = np.unravel_index(np.argmax(score), score.shape)
                val = float(score[y, x])
                if not np.isfinite(val):
                    break
                tx, ty = self._origin + np.array([x, y]) * _COARSE_RESOLUTION
                coarse_candidates.append((val, tx, ty, yaw))
                score[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = -np.inf
        seeds = []
        for val, tx, ty, yaw in sorted(coarse_candidates, reverse=True, key=lambda c: c[0]):
            if not any(math.hypot(tx - sx, ty - sy) < .6
                       and abs(math.remainder(yaw - syaw, 2 * math.pi)) < math.radians(15)
                       for sx, sy, syaw in seeds):
                seeds.append((tx, ty, yaw))
                if len(seeds) == 20:
                    break
        fine_candidates = []
        for tx, ty, base_yaw in seeds:
            cx = int(round((tx - self._origin[0]) / _RESOLUTION))
            cy = int(round((ty - self._origin[1]) / _RESOLUTION))
            for d_deg in _FINE_ANGLE_OFFSETS:
                yaw = math.remainder(base_yaw + math.radians(d_deg), 2 * math.pi)
                fscore, fx_i, fy_i = self._sparse_score_patch(band_points, yaw, cx, cy, half=2)
                fx, fy = self._origin + np.array([fx_i, fy_i]) * _RESOLUTION
                fine_candidates.append((fscore, _planar(fx, fy, yaw)))
        distinct = []
        for _, candidate in sorted(fine_candidates, reverse=True, key=lambda c: c[0]):
            if not any(_near(candidate, other) for other in distinct):
                distinct.append(candidate)
                if len(distinct) == 8:
                    break
        return distinct

    def _visual_scores_with_des(self, rgb_image):
        if rgb_image is None or not self._visual_keyframes or self._orb is None or self._bf is None:
            return [], None, None
        import cv2
        if (self._orb_gpu is not None and self._bf_gpu is not None
                and self._visual_all_des_gpu is not None and self._visual_kf_idx is not None):
            gray = _decode_gray(rgb_image, cv2)
            if gray is not None and gray.shape[0] >= 64 and gray.shape[1] >= 64:
                try:
                    gpu_gray = cv2.cuda_GpuMat()
                    gpu_gray.upload(np.ascontiguousarray(gray, dtype=np.uint8))
                    gpu_kp, gpu_des = self._orb_gpu.detectAndComputeAsync(gpu_gray, None)
                    if gpu_des is None or gpu_des.empty() or gpu_des.size()[1] < 8:
                        return [], None, None
                    pairs = self._bf_gpu.knnMatch(gpu_des, self._visual_all_des_gpu, 4)
                    counts = _gpu_visual_match_counts(
                        pairs, self._visual_kf_idx, [kf[0] for kf in self._visual_keyframes]
                    )
                    des_q = gpu_des.download()
                    kps = self._orb_gpu.convert(gpu_kp)
                    pts_q = (np.asarray([kp.pt for kp in kps], dtype=np.float32)
                             if kps is not None and len(kps) == len(des_q) else None)
                    # Geometrically verify Top-12 coarse GPU keyframes with 3D-2D PnP RANSAC
                    # (falling back to 2D-2D Fundamental RANSAC) so repetitive office textures
                    # cannot outrank true visual matches, and capture direct metric PnP poses.
                    verified = np.zeros(len(self._visual_keyframes), dtype=np.int32)
                    pnp_poses = {}
                    top_ids = np.argsort(counts)[::-1][:12]
                    for idx in top_ids:
                        if counts[idx] < 6:
                            break
                        i_int = int(idx)
                        kf = self._visual_keyframes[i_int]
                        kf_pts = kf[2] if len(kf) >= 3 else None
                        kf_p3 = kf[3] if len(kf) >= 6 else None
                        kf_K = kf[4] if len(kf) >= 6 else None
                        kf_tf = kf[5] if len(kf) >= 6 else None
                        n_in, pnp_pose = _orb_match_pnp(
                            des_q, kf[1], self._bf,
                            pts_q=pts_q, pts_kf=kf_pts, pts3d_kf=kf_p3,
                            K=kf_K, local_tf=kf_tf, kf_pose=kf[0], cv2=cv2,
                        )
                        verified[i_int] = n_in
                        if pnp_pose is not None:
                            pnp_poses[i_int] = pnp_pose
                    return ([(int(verified[i]), pnp_poses.get(i, self._visual_keyframes[i][0]))
                             for i in range(len(self._visual_keyframes))],
                            des_q, pts_q)
                except Exception:
                    pass
        pts_q, des_q = _orb_features(rgb_image, cv2, self._orb)
        if des_q is None:
            return [], None, None
        scored = []
        for kf in self._visual_keyframes:
            kf_pts = kf[2] if len(kf) >= 3 else None
            kf_p3 = kf[3] if len(kf) >= 6 else None
            kf_K = kf[4] if len(kf) >= 6 else None
            kf_tf = kf[5] if len(kf) >= 6 else None
            n_in, pnp_pose = _orb_match_pnp(
                des_q, kf[1], self._bf,
                pts_q=pts_q, pts_kf=kf_pts, pts3d_kf=kf_p3,
                K=kf_K, local_tf=kf_tf, kf_pose=kf[0], cv2=cv2,
            )
            scored.append((n_in, pnp_pose if pnp_pose is not None else kf[0]))
        return scored, des_q, pts_q

    def _visual_scores(self, rgb_image):
        return self._visual_scores_with_des(rgb_image)[0]

    def _in_free_space(self, pose):
        """Return True when pose (x, y) lies inside a known free cell (0) of the saved grid."""
        grid = getattr(self, 'grid', None)
        if not isinstance(grid, dict) or 'data' not in grid:
            return True
        data = grid['data']
        res = grid['resolution']
        gx = int(math.floor((float(pose[0, 3]) - grid['origin_x']) / res))
        gy = int(math.floor((float(pose[1, 3]) - grid['origin_y']) / res))
        if not (0 <= gx < grid['width'] and 0 <= gy < grid['height']):
            return False
        return int(data[gy, gx]) == 0

    def _global(self, *, rgb_image=None):
        anchor = self._window[0][2]
        inv = np.linalg.inv(anchor)
        relative = [inv @ pose for _, _, pose in self._window]
        has_visual_query = bool(self._visual_keyframes) and rgb_image is not None
        moved_parallax = any(
            np.linalg.norm(p[:2, 3]) >= 2 * _RESOLUTION or abs(_yaw(p)) >= math.radians(15)
            for p in relative
        )
        # Near-identical stationary scans repeat the same features in both the
        # fit and validation sets, producing confident aliases in long corridors.
        # Only bypass the parallax requirement when live RGB matches saved visual keyframes.
        if not moved_parallax and not has_visual_query:
            return None, 0., 0., 1., 0
        if any(np.linalg.norm(p[:3, 3]) > 2 * _SCAN_RANGE for p in relative):
            return None, 0., 0., 1., 0
        vis_matches, des_q, pts_q = (self._visual_scores_with_des(rgb_image)
                                     if has_visual_query else ([], None, None))
        scans = [_transform(scan, p) for (_, scan, _), p in zip(self._window, relative)]
        if len(scans) == 1:
            sampled = _voxel(scans[0], .17)
            fit, hold = sampled[::2], sampled[1::2]
            if len(fit) < 15 or len(hold) < 15:
                return None, 0., 0., 1., 0
        else:
            fit = _voxel(np.concatenate(scans[::3]), .19)
            hold = _voxel(np.concatenate([s for n, s in enumerate(scans) if n % 3]), .17)
        if len(fit) > _MAX_GLOBAL_FIT_POINTS:
            fit = fit[::max(1, len(fit) // _MAX_GLOBAL_FIT_POINTS)]
        if len(hold) > _MAX_GLOBAL_FIT_POINTS:
            hold = hold[::max(1, len(hold) // _MAX_GLOBAL_FIT_POINTS)]
        candidates = self._candidates(fit)
        # Visual retrieval: inject top strong ORB keyframes as extra candidates so
        # narrow-FOV cameras can disambiguate geometrically identical walls.
        if vis_matches:
            # Map each visual keyframe (captured at the latest window pose) back to window[0].
            rel_last = relative[-1]
            rel_last_inv = np.linalg.inv(rel_last)
            added = 0
            for count, kf_pose in sorted(vis_matches, key=lambda c: c[0], reverse=True):
                if count < 10:
                    break
                anchor_guess = kf_pose @ rel_last_inv
                if not any(_near(anchor_guess, other) for other in candidates):
                    candidates.append(anchor_guess)
                    added += 1
                    if added == 4:
                        break
        if not candidates:
            return None, 0., 0., 1., 0

        def _vis_support(anchor_pose):
            if not vis_matches:
                return 0., 0
            latest_pose = anchor_pose @ relative[-1]
            best_m = 0
            nearby = []
            for idx, (count, kf_pose) in enumerate(vis_matches):
                dist = float(np.linalg.norm(latest_pose[:2, 3] - kf_pose[:2, 3]))
                dyaw = abs(math.remainder(_yaw(latest_pose) - _yaw(kf_pose), 2 * math.pi))
                if dist < 2.5 and dyaw < math.radians(50):
                    if count > best_m:
                        best_m = count
                    nearby.append((dist / 2.5 + dyaw / math.radians(50), idx))
            # Direct 1-to-1 RANSAC-verified ORB check against the closest local keyframes
            # avoids cross-building Lowe ratio suppression on large multi-room maps.
            if des_q is not None and self._bf is not None and nearby:
                import cv2
                nearby.sort(key=lambda item: item[0])
                for _, idx in nearby[:3]:
                    if idx < len(self._visual_keyframes):
                        kf = self._visual_keyframes[idx]
                        kf_pts = kf[2] if len(kf) >= 3 else None
                        local_m = _orb_match_count(
                            des_q, kf[1], self._bf, pts_q=pts_q, pts_kf=kf_pts, cv2=cv2,
                        )
                        if local_m > best_m:
                            best_m = local_m
            return min(1., best_m / 30.), best_m

        # Refine all distinct candidates in 3D before picking the best.
        # Reject physically impossible candidates whose latest pose lands inside
        # an occupied or unknown cell of the saved occupancy grid.
        stage1 = []
        for candidate in candidates:
            pose = self._refine(fit, candidate, steps=6, checks=8)
            if not self._in_free_space(pose @ relative[-1]):
                continue
            score, med_err = self._validation(hold, pose)
            vscore, vm = _vis_support(pose)
            stage1.append((score, med_err, vscore, vm, pose))
        if not stage1:
            return None, 0., 0., 1., 0
        stage1.sort(key=lambda c: (c[0] - .5 * c[1] + .35 * c[2], c[0]), reverse=True)
        # Polish top 3 candidates with full-accuracy FLANN checks and rank by geometry + visual support.
        checks = []
        for idx, (s1, e1, v1, vm1, pose) in enumerate(stage1):
            if idx < 3:
                pose = self._refine(fit, pose, steps=8, checks=16)
                if not self._in_free_space(pose @ relative[-1]):
                    continue
                s2, e2 = self._validation(hold, pose)
                v2, vm2 = _vis_support(pose)
                checks.append((s2, e2, v2, vm2, pose))
            else:
                checks.append((s1, e1, v1, vm1, pose))
        if not checks:
            return None, 0., 0., 1., 0
        checks.sort(key=lambda c: (c[0] - .5 * c[1] + .35 * c[2], c[0]), reverse=True)
        score, med_err, _, best_vm, best = checks[0]
        rival = max((s for s, _, _, _, p in checks[1:] if not _near(best, p)), default=0.)
        best_latest = best @ relative[-1]
        rival_vm = max(
            (vm for s, _, _, vm, p in checks[1:]
             if s >= _GLOBAL_ACCEPT_INLIER
             and (np.linalg.norm(p[:2, 3] - best[:2, 3]) >= 2.5
                  or abs(math.remainder(_yaw(p) - _yaw(best), 2 * math.pi)) >= math.radians(50))),
            default=0,
        )
        accepted = _accept_global_match(
            score, rival, med_err,
            has_visual_query=has_visual_query,
            moved_parallax=moved_parallax,
            best_vm=best_vm,
            rival_vm=rival_vm,
            scan_points=len(scans[-1]),
        )
        if not accepted and score >= .78 and med_err <= _GLOBAL_ACCEPT_MEDIAN and len(checks) >= 2:
            # Multi-hypothesis tracking: preserve up to 3 distinct ambiguous corridor
            # candidates so subsequent motion/turns rapidly prune false aliases.
            hyps = []
            for sc, me, _, vm_c, cand_pose in checks:
                if sc < .72 or me > .12:
                    continue
                cand_latest = cand_pose @ relative[-1]
                if any(_near(cand_latest, existing[4]) for existing in hyps):
                    continue
                hyps.append([cand_pose @ inv, float(sc), int(vm_c), 1, cand_latest.copy()])
                if len(hyps) == 3:
                    break
            if len(hyps) >= 2:
                self._hypotheses = hyps
        elif accepted:
            self._hypotheses = []
        correction = best @ inv if accepted else None
        return correction, score, rival, med_err, best_vm

    def _verify_after_odom_gap(self, fit, hold, mapped, score):
        # Only the current scan can distinguish the predicted location from
        # an identical corridor after an unobserved change in odometry.
        for candidate in self._candidates(fit):
            rival = self._refine(fit, candidate, steps=8, checks=16)
            if not _near(rival, mapped) and score - self._validation(hold, rival)[0] < .12:
                return False
        return True

    def observe(self, stamp_ns, body_points, odom_from_body, *, stationary_since_ns=None,
                reacquiring=False, odom_gap_stamp_ns=None, rgb_image=None, prior_map_pose=None):
        """Accept matched capture-time inputs. Every emitted pose verifies the current scan."""
        result = dict(status='searching', pose=None, stamp_ns=stamp_ns, last_match_stamp_ns=None,
                      inlier_fraction=0., median_error=None, scan_points=0)
        if stamp_ns <= self._stamp or (odom_gap_stamp_ns is not None and stamp_ns < odom_gap_stamp_ns):
            return result
        previous_stamp, self._stamp = self._stamp, stamp_ns
        pose = np.asarray(odom_from_body, dtype=float)
        scan = _scan(body_points)
        result['scan_points'] = len(scan)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            self.reset()
            return result
        if len(scan) < _MIN_POINTS:
            return result
        if self._window and stamp_ns - self._window[-1][0] > _MAX_MATCH_GAP_NS:
            self._window.clear()
        # Every global fit and its held-out views must belong to the current
        # odometry run, including during initial acquisition or another search.
        while self._window and odom_gap_stamp_ns is not None and self._window[0][0] < odom_gap_stamp_ns:
            self._window.popleft()
        # A jump must not become a displacement-sized correlation kernel.
        while self._window and np.linalg.norm(self._window[0][2][:3, 3] - pose[:3, 3]) > 2 * _SCAN_RANGE:
            self._window.popleft()
        self._window.append((stamp_ns, scan, pose.copy()))
        self._frames_seen += 1
        correction = self._correction
        odom_gap = (correction is not None and odom_gap_stamp_ns is not None
                    and self._match_stamp < odom_gap_stamp_ns)
        if odom_gap:
            # Try the old transform once as a hypothesis. If the new scan
            # cannot distinguish it globally, collect a fresh cold-start window.
            self._correction = None
        # A poor frame emits no pose. Its next neighbour may still verify the last
        # map/odom transform. Beyond a short odometry baseline require global evidence.
        long_gap = stamp_ns - self._match_stamp > _MAX_MATCH_GAP_NS
        stayed_still = stationary_since_ns is not None and stationary_since_ns <= self._match_stamp
        if correction is not None and ((long_gap and not stayed_still) or
                np.linalg.norm(pose[:3, 3] - self._match_odom[:3, 3]) > _SCAN_RANGE):
            self._correction = correction = None
            # A cold reacquisition needs new viewpoints. Pre-loss scans can
            # otherwise decide which identical corridor the robot now occupies.
            while self._window and self._window[0][0] <= self._match_stamp:
                self._window.popleft()
        # Fast local-prior re-lock across short odometry segment resets (e.g. ESKF warm re-lock).
        if correction is None and prior_map_pose is not None:
            prior = np.asarray(prior_map_pose, dtype=float).copy()
            if prior.shape == (4, 4) and np.isfinite(prior).all():
                prior[2, 3] -= self._height
                sampled_p = _voxel(scan, .17)
                if len(sampled_p) >= 30:
                    refined_p = self._refine(sampled_p[::2], prior, steps=10, checks=16)
                    p_frac, p_err = self._validation(sampled_p[1::2], refined_p)
                    if p_frac >= .70 and p_err <= .11 and _near(refined_p, prior):
                        correction = refined_p @ np.linalg.inv(pose)
        # Multi-hypothesis parallel tracking: propagate ambiguous corridor candidates
        # with odometry and prune falsified hypotheses as soon as new geometry arrives.
        if correction is None and self._hypotheses:
            sampled_h = _voxel(scan, .17)
            if len(sampled_h) >= 30:
                surviving = []
                for h_corr, h_mean, h_vm, h_n, h_anchor in self._hypotheses:
                    pred_h = h_corr @ pose
                    ref_h = self._refine(sampled_h[::2], pred_h, steps=6, checks=12)
                    f_h, e_h = self._validation(sampled_h[1::2], ref_h)
                    if f_h >= .52 and e_h <= .18 and _near(ref_h, pred_h):
                        new_n = h_n + 1
                        new_mean = (h_mean * h_n + f_h) / new_n
                        surviving.append([ref_h @ np.linalg.inv(pose), new_mean, h_vm, new_n, h_anchor, f_h, e_h])
                if not surviving:
                    self._hypotheses = []
                else:
                    surviving.sort(key=lambda item: (item[1], item[5]), reverse=True)
                    top = surviving[0]
                    moved_from_seed = (
                        np.linalg.norm((top[0] @ pose)[:2, 3] - top[4][:2, 3]) >= 2 * _RESOLUTION
                        or abs(math.remainder(_yaw(top[0] @ pose) - _yaw(top[4]), 2 * math.pi)) >= math.radians(15)
                    )
                    converged = False
                    if len(surviving) == 1 and moved_from_seed and top[5] >= .76 and top[6] <= .10:
                        converged = True
                    elif (len(surviving) >= 2 and moved_from_seed and top[3] >= 3
                          and top[5] >= .78 and top[6] <= .10
                          and (top[1] - surviving[1][1]) >= .10):
                        converged = True
                    if converged:
                        correction = top[0]
                        self._hypotheses = []
                    else:
                        self._hypotheses = [s[:5] for s in surviving]
        has_visual_query = bool(self._visual_keyframes) and rgb_image is not None
        if correction is None:
            if len(self._window) < _WINDOW:
                if not has_visual_query:
                    return result
                if self._last_search is not None:
                    last_stamp, last_pose = self._last_search
                    dt = stamp_ns - last_stamp
                    moved_far = not _near(pose, last_pose)
                    if not ((moved_far and dt >= 1_000_000_000)
                            or (dt >= 2_000_000_000 and self._frames_seen - self._last_search_frames >= 3)):
                        return result
            # The middle timestamp advances past the regular search after
            # half a window of new scans. Extra attempts must not postpone it.
            elif self._window[_WINDOW // 2 - 1][0] >= self._regular_search_stamp:
                self._regular_search_stamp = stamp_ns
            else:
                last_stamp, last_pose = self._last_search
                dt = stamp_ns - last_stamp
                moved_far = not _near(pose, last_pose)
                if has_visual_query:
                    if not ((moved_far and dt >= 1_000_000_000)
                            or (dt >= 2_000_000_000 and self._frames_seen - self._last_search_frames >= 3)):
                        return result
                elif dt < 2_000_000_000 or not moved_far:
                    return result
            self._last_search = stamp_ns, pose.copy()
            self._last_search_frames = self._frames_seen
            correction, score, rival, med_err, vis_matches = self._global(rgb_image=rgb_image)
            result.update(global_inlier_fraction=score, alternative_fraction=rival,
                          global_median_error=med_err, visual_matches=vis_matches)
            if correction is None:
                return result
        # When the robot is verified stationary since the last match, anchor the
        # prediction to the last verified map pose rather than propagating slow
        # odometry/IMU drift into map_pose.
        if (stayed_still and not odom_gap and self._last_mapped is not None
                and self._correction is not None):
            predicted = self._last_mapped.copy()
        else:
            predicted = correction @ pose
        # Disjoint voxels from the current frame fit and independently check the update.
        sampled = _voxel(scan, .17)
        predicted_fraction, predicted_error = self._validation(sampled[1::2], predicted)
        track_cutoff = (min(.42, max(.20, 3.0 * self._icp_sigma))
                        if self._correction is not None and not reacquiring else None)
        refined = self._refine(sampled[::2], predicted, steps=5, adaptive_thresh=track_cutoff)
        fraction, error = self._validation(sampled[1::2], refined)
        # Avoid ratcheting along a repeated wall on stationary scans, while still
        # allowing ICP to pull back small odometry drift (>= 4 mm error reduction).
        reacquire_min = _GLOBAL_ACCEPT_INLIER if has_visual_query else .78
        track_min = .55 if has_visual_query else .58
        if (stayed_still and not odom_gap and self._last_mapped is not None
                and predicted_fraction >= track_min and predicted_error <= .16):
            refined, fraction, error = predicted, predicted_fraction, predicted_error
        elif (predicted_fraction >= reacquire_min
                and fraction < predicted_fraction + .015
                and predicted_error - error < .004):
            refined, fraction, error = predicted, predicted_fraction, predicted_error
        result['inlier_fraction'] = fraction
        result['median_error'] = error
        # While self._correction is still valid within the odom-bridging window, a single
        # missed scan (e.g. transient occlusion or blank wall) must NOT escalate the local
        # tracking threshold to reacquire_min (0.78) and starve drift correction.
        reacquiring = (self._correction is None or reacquiring or long_gap)
        min_inlier = reacquire_min if reacquiring else track_min
        if reacquiring and fraction < min_inlier:
            refined = self._refine(sampled[::2], predicted)
            fraction, error = self._validation(sampled[1::2], refined)
            result['inlier_fraction'] = fraction
            result['median_error'] = error
        max_med = .14 if reacquiring else .16
        if fraction < min_inlier or error > max_med or not _near(refined, predicted):
            return result
        if odom_gap and not self._verify_after_odom_gap(sampled[::2], sampled[1::2], refined, fraction):
            return result
        self._match_odom = pose.copy()
        self._match_stamp = stamp_ns
        self._correction = refined @ np.linalg.inv(pose)
        self._last_mapped = refined.copy()
        self._icp_sigma = 0.8 * self._icp_sigma + 0.2 * max(.06, min(.25, float(error)))
        self._hypotheses = []
        mapped = refined.copy()
        mapped[2, 3] += self._height
        result.update(status='localized', pose=mapped, last_match_stamp_ns=stamp_ns)
        return result


def _write_frame(stream, obj):
    import pickle
    import struct
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack('<I', len(payload)) + payload)
    stream.flush()


def _read_exact_fd(fd, size, *, stop_event=None, proc=None):
    import os
    import select
    buf = bytearray()
    while len(buf) < size:
        if stop_event is not None and stop_event.is_set():
            raise ValueError('saved map navigation cancelled')
        if stop_event is not None or proc is not None:
            ready, _, _ = select.select([fd], [], [], .05)
            if not ready:
                if proc is not None and proc.poll() is not None:
                    raise ValueError('saved map navigation worker exited unexpectedly')
                continue
        chunk = os.read(fd, size - len(buf))
        if not chunk:
            raise EOFError('saved map navigation worker closed')
        buf.extend(chunk)
    return bytes(buf)


def _read_frame(stream, *, stop_event=None, proc=None):
    import pickle
    import struct
    if stop_event is not None or proc is not None:
        fd = stream.fileno()
        header = _read_exact_fd(fd, 4, stop_event=stop_event, proc=proc)
        (size,) = struct.unpack('<I', header)
        if size > _MAX_IPC_FRAME_BYTES:
            raise ValueError(f'IPC frame too large: {size}')
        data = _read_exact_fd(fd, size, stop_event=stop_event, proc=proc)
        return pickle.loads(data)
    header = stream.read(4)
    if len(header) < 4:
        raise EOFError('saved map navigation worker closed')
    (size,) = struct.unpack('<I', header)
    if size > _MAX_IPC_FRAME_BYTES:
        raise ValueError(f'IPC frame too large: {size}')
    data = stream.read(size)
    if len(data) < size:
        raise EOFError('truncated frame from saved map navigation worker')
    return pickle.loads(data)


def _saved_nav_worker_stdio(database_path, ipc_fd=None):
    """Run SavedMapNavigation in its own process via stdin + a dedicated IPC pipe fd."""
    import os
    import sys
    stdin = sys.stdin.buffer
    if ipc_fd is not None:
        stdout = os.fdopen(int(ipc_fd), 'wb', buffering=0)
    else:
        stdout = sys.stdout.buffer
    try:
        matcher = SavedMapNavigation(database_path)
        _write_frame(stdout, ('ready', matcher.grid, len(getattr(matcher, '_visual_keyframes', ()))))
    except Exception as error:
        try:
            _write_frame(stdout, ('error', str(error)))
        except Exception:
            pass
        return
    while True:
        try:
            cmd = _read_frame(stdin)
        except (EOFError, OSError):
            break
        op = cmd[0]
        if op == 'close':
            break
        elif op == 'reset':
            matcher.reset()
            _write_frame(stdout, ('ok', None))
        elif op == 'observe':
            _, stamp_ns, points, odom, kwargs = cmd
            try:
                res = matcher.observe(stamp_ns, points, odom, **kwargs)
                _write_frame(stdout, ('ok', res))
            except Exception as error:
                _write_frame(stdout, ('error', str(error)))


class SubprocessSavedMapNavigation:
    """Proxy running SavedMapNavigation in a dedicated child process (own GIL & CPU core)."""
    _accepts_stop_event = True

    def __init__(self, database_path, *, stop_event=None):
        import os
        import sys
        import threading
        self._lock = threading.Lock()
        self._stop_event = stop_event
        self._ipc_rx = None
        perception_root = str(Path(__file__).resolve().parents[1])
        env = os.environ.copy()
        prev = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = perception_root + (os.pathsep + prev if prev else '')
        # Dedicated IPC pipe fd (passed via pass_fds) so child stdout/stderr go
        # untouched to the inherited container log without any fd 1/2 surgery.
        read_fd, write_fd = os.pipe()
        try:
            self._proc = subprocess.Popen(
                [sys.executable, '-m', 'plugins.pointcloud_slam_navigation',
                 str(database_path), '--ipc-fd', str(write_fd)],
                stdin=subprocess.PIPE,
                stdout=None,
                stderr=None,
                pass_fds=(write_fd,),
                env=env,
            )
        except Exception:
            os.close(read_fd)
            os.close(write_fd)
            raise
        os.close(write_fd)
        self._ipc_rx = os.fdopen(read_fd, 'rb', buffering=0)
        try:
            reply = self._recv()
        except Exception:
            self.close()
            raise
        if reply[0] != 'ready':
            self.close()
            raise ValueError(reply[1])
        self.grid = reply[1]
        self._visual_keyframes = [None] * int(reply[2])

    def _recv(self):
        return _read_frame(self._ipc_rx, stop_event=self._stop_event, proc=self._proc)

    def reset(self):
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                _write_frame(self._proc.stdin, ('reset',))
                self._recv()

    def observe(self, stamp_ns, points, odom, **kwargs):
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                raise ValueError('saved map navigation worker is closed')
            pts = np.ascontiguousarray(_scan(points), dtype=np.float32)
            pose = np.ascontiguousarray(odom, dtype=np.float64)
            _write_frame(self._proc.stdin, ('observe', stamp_ns, pts, pose, kwargs))
            kind, payload = self._recv()
            if kind != 'ok':
                raise ValueError(payload)
            return payload

    def close(self):
        with self._lock:
            proc, self._proc = self._proc, None
            ipc_rx, self._ipc_rx = self._ipc_rx, None
        if proc is None:
            if ipc_rx is not None:
                try:
                    ipc_rx.close()
                except Exception:
                    pass
            return
        try:
            if proc.stdin is not None:
                try:
                    _write_frame(proc.stdin, ('close',))
                except Exception:
                    pass
                proc.stdin.close()
        except Exception:
            pass
        try:
            if ipc_rx is not None:
                ipc_rx.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _constrain_degenerate_translation(
    normals: np.ndarray,
    weights: np.ndarray,
    dp: np.ndarray,
    *,
    min_ratio: float = 0.08,
) -> tuple[np.ndarray, bool]:
    """Suppress translation drift along degenerate 1D corridor directions via PCA.

    Builds the 2x2 normal information matrix `H = sum w_i (n_i n_i^T)`. When
    `eig_min / eig_max < min_ratio` (e.g. a straight hallway with walls on only
    one axis), projects `dp` solely onto the well-constrained eigenvector.
    """
    disp = np.asarray(dp, dtype=np.float64).reshape(2)
    n = np.asarray(normals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if n.ndim != 2 or n.shape[1] != 2 or len(n) < 8 or len(w) != len(n):
        return disp, False
    info = (n * w[:, None]).T @ n
    eigvals, eigvecs = np.linalg.eigh(info)
    if eigvals[1] <= 1e-6:
        return np.zeros(2, dtype=np.float64), True
    if eigvals[0] / eigvals[1] < float(min_ratio):
        v1 = eigvecs[:, 1]
        return float(np.dot(disp, v1)) * v1, True
    return disp, False


class LocalGeometryTracker:
    """Bounded local 3-DoF point-to-point ICP tracker against the saved map.

    Used as a drift-suppression bridge during native RTAB-Map localization when
    a single-pass map has no visual overlap (e.g., walking backward along a
    mapped corridor) for > 4 s. Strictly bounded to a small neighborhood around
    the odometry-propagated guess so it never hijacks global localization.
    """

    def __init__(self, database_path):
        import cv2

        if not hasattr(cv2, 'flann_Index'):
            raise RuntimeError('cv2.flann_Index unavailable')
        database = Path(database_path).resolve(strict=True)
        self._reference, _ = _reference(database)
        if len(self._reference) < 50:
            raise ValueError('saved map reference has too few geometric points')
        self._tree = cv2.flann_Index(self._reference, dict(algorithm=1, trees=4))

    def _estimate_normals(self, ref_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(ref_pts) < 12:
            return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
        sample = ref_pts[::max(1, len(ref_pts) // 80)]
        idx, _ = self._tree.knnSearch(sample.astype(np.float32), 6, params=dict(checks=16))
        normals = []
        weights = []
        for row_idx in idx:
            nbrs = self._reference[row_idx, :2].astype(np.float64)
            cov = np.cov(nbrs.T)
            if not np.isfinite(cov).all():
                continue
            evals, evecs = np.linalg.eigh(cov)
            if evals[1] <= 1e-6:
                continue
            planarity = 1.0 - max(0.0, float(evals[0])) / float(evals[1])
            if planarity > 0.25:
                normals.append(evecs[:, 0])
                weights.append(planarity)
        if not normals:
            return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
        return np.asarray(normals, dtype=np.float64), np.asarray(weights, dtype=np.float64)

    def track(
        self,
        body_points,
        guess_pose,
        *,
        max_shift_m: float = 0.65,
        max_yaw_rad: float = math.radians(15),
        min_inliers: float = 0.78,
        max_median_m: float = 0.08,
    ):
        scan = _scan(body_points)
        if len(scan) < 120:
            return None
        guess = np.asarray(guess_pose, dtype=float)
        if guess.shape != (4, 4) or not np.isfinite(guess).all():
            return None
        pose = guess.copy()
        params = dict(checks=32)
        for _ in range(6):
            world = (pose[:3, :3] @ scan.T).T + pose[:3, 3]
            idx, dist_sq = self._tree.knnSearch(world.astype(np.float32), 1, params=params)
            d2 = dist_sq[:, 0]
            keep = d2 <= 0.35 ** 2
            if int(keep.sum()) < max(80, int(0.5 * len(scan))):
                return None
            dst_xy = self._reference[idx[keep, 0], :2].astype(np.float64)
            cur_xy = world[keep, :2].astype(np.float64)
            mu_src = cur_xy.mean(axis=0)
            mu_dst = dst_xy.mean(axis=0)
            cov = (cur_xy - mu_src).T @ (dst_xy - mu_dst)
            u, _, vt = np.linalg.svd(cov)
            r = vt.T @ u.T
            if np.linalg.det(r) < 0:
                vt[-1, :] *= -1.0
                r = vt.T @ u.T
            delta = np.eye(4, dtype=float)
            delta[:2, :2] = r
            delta[:2, 3] = mu_dst - r @ mu_src
            pose = delta @ pose
        world = (pose[:3, :3] @ scan.T).T + pose[:3, 3]
        idx, dist_sq = self._tree.knnSearch(world.astype(np.float32), 1, params=params)
        dists = np.sqrt(np.maximum(0.0, dist_sq[:, 0]))
        inliers = dists <= 0.15
        inlier_frac = float(inliers.mean())
        if inlier_frac < min_inliers:
            return None
        med_err = float(np.median(dists[inliers]))
        if med_err > max_median_m:
            return None
        normals, weights = self._estimate_normals(self._reference[idx[inliers, 0]])
        raw_dp = pose[:2, 3] - guess[:2, 3]
        proj_dp, degenerate = _constrain_degenerate_translation(normals, weights, raw_dp)
        if degenerate:
            pose[0, 3] = guess[0, 3] + proj_dp[0]
            pose[1, 3] = guess[1, 3] + proj_dp[1]
        shift_m = float(np.hypot(pose[0, 3] - guess[0, 3], pose[1, 3] - guess[1, 3]))
        yaw_p = math.atan2(pose[1, 0], pose[0, 0])
        yaw_g = math.atan2(guess[1, 0], guess[0, 0])
        dyaw = abs(math.atan2(math.sin(yaw_p - yaw_g), math.cos(yaw_p - yaw_g)))
        if shift_m > max_shift_m or dyaw > max_yaw_rad:
            return None
        return {
            'pose': pose,
            'inlier_fraction': inlier_frac,
            'median_error': med_err,
            'scan_points': len(scan),
            'degenerate_axis': degenerate,
        }


def _grid_obstacle_distance(occupied: np.ndarray, res_m: float, max_dist_m: float = 0.60) -> np.ndarray:
    """2D Euclidean distance (m) to nearest occupied cell, capped at `max_dist_m`."""
    if not occupied.any():
        return np.full(occupied.shape, max_dist_m, dtype=np.float32)
    try:
        import cv2
        if hasattr(cv2, 'distanceTransform'):
            free = (~occupied).astype(np.uint8)
            dist = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            return np.minimum(dist * np.float32(res_m), np.float32(max_dist_m))
    except Exception:
        pass
    h, w = occupied.shape
    r = max(1, int(math.ceil(max_dist_m / max(res_m, 1e-3))))
    cap_sq = np.float32((r + 1) * (r + 1))
    g = np.full((h, w), cap_sq, dtype=np.float32)
    for dy in range(min(r, h - 1), 0, -1):
        d2 = np.float32(dy * dy)
        g[dy:][occupied[:-dy]] = d2
        g[:-dy][occupied[dy:]] = d2
    g[occupied] = np.float32(0.0)
    out = g.copy()
    for dx in range(1, min(r, w - 1) + 1):
        d2 = np.float32(dx * dx)
        np.minimum(out[:, dx:], g[:, :-dx] + d2, out=out[:, dx:])
        np.minimum(out[:, :-dx], g[:, dx:] + d2, out=out[:, :-dx])
    return np.minimum(np.sqrt(out) * np.float32(res_m), np.float32(max_dist_m))


class GridScanRelocalizer:
    """Pure-NumPy 2D Scan-to-Grid coarse relocalization fallback for cold starts.

    Used only when visual RTAB-Map has not localized after several seconds
    (e.g. facing textureless white walls or dark corridors). Strictly gated by:
      1. non-collinear 2D obstacle geometry (rejects single flat walls),
      2. high likelihood score + obstacle inlier fraction,
      3. uniqueness margin over the second spatially distinct peak,
      4. 2-frame odometry-consistent consensus before locking.
    """

    def __init__(self, grid: dict):
        data = np.asarray(grid['data'], dtype=np.int8)
        h = int(grid['height'])
        w = int(grid['width'])
        if data.ndim == 1:
            data = data.reshape((h, w))
        self._h, self._w = int(data.shape[0]), int(data.shape[1])
        self._res = float(grid['resolution'])
        self._ox = float(grid['origin_x'])
        self._oy = float(grid['origin_y'])
        occupied = data >= 50
        self._dist = _grid_obstacle_distance(occupied, self._res, max_dist_m=0.60)
        sigma = 0.14
        self._score_map = np.exp(-0.5 * (self._dist / np.float32(sigma)) ** 2).astype(np.float32)
        stride = max(1, int(round(0.35 / max(self._res, 1e-3))))
        free = (data == 0) & (self._dist >= 0.20)
        ys, xs = np.nonzero(free[::stride, ::stride])
        # Keep coarse search strictly bounded (< 60 ms) even on very large maps.
        max_cands = 3000
        if len(xs) > max_cands:
            pick = np.floor(np.linspace(0, len(xs) - 1, max_cands)).astype(np.int32)
            xs, ys = xs[pick], ys[pick]
        self._cand_x = self._ox + (xs * stride + 0.5) * self._res
        self._cand_y = self._oy + (ys * stride + 0.5) * self._res
        self._candidate = None

    def reset(self):
        self._candidate = None

    @staticmethod
    def _extract_2d_scan(body_points) -> np.ndarray | None:
        pts = np.asarray(body_points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 20:
            return None
        finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
        if pts.shape[1] >= 3:
            finite &= np.isfinite(pts[:, 2]) & (pts[:, 2] >= 0.15) & (pts[:, 2] <= 1.60)
        pts2 = pts[finite, :2]
        if len(pts2) < 20:
            return None
        r = np.hypot(pts2[:, 0], pts2[:, 1])
        pts2 = pts2[(r >= 0.25) & (r <= 6.0)]
        if len(pts2) < 20:
            return None
        # 12 cm 2D voxelization so close dense surfaces do not dominate distant walls.
        keys = np.floor(pts2 / 0.12).astype(np.int32)
        _, uniq_idx = np.unique(keys, axis=0, return_index=True)
        pts2 = pts2[np.sort(uniq_idx)]
        if len(pts2) < 20:
            return None
        # Reject 1D collinear flat-wall scans (ambiguous translation along the wall).
        centered = pts2 - pts2.mean(axis=0)
        evals = np.linalg.eigvalsh((centered.T @ centered) / max(1, len(pts2)))
        if float(evals[0]) < 0.22 ** 2:
            return None
        if len(pts2) > 80:
            step = len(pts2) / 80.0
            pts2 = pts2[np.floor(np.arange(80) * step).astype(np.int32)]
        return pts2

    def _eval_batch(self, xs: np.ndarray, ys: np.ndarray, rot_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx = np.floor((xs[:, None] + rot_pts[None, :, 0] - self._ox) / self._res).astype(np.int32)
        gy = np.floor((ys[:, None] + rot_pts[None, :, 1] - self._oy) / self._res).astype(np.int32)
        in_b = (gx >= 0) & (gx < self._w) & (gy >= 0) & (gy < self._h)
        cgx = np.clip(gx, 0, self._w - 1)
        cgy = np.clip(gy, 0, self._h - 1)
        scores = np.where(in_b, self._score_map[cgy, cgx], np.float32(0.0)).mean(axis=1)
        inliers = np.where(in_b, self._dist[cgy, cgx] <= 0.15, False).mean(axis=1)
        return scores, inliers

    def match(
        self,
        body_points,
        *,
        min_score: float = 0.72,
        min_inliers: float = 0.70,
        min_margin: float = 0.08,
    ) -> dict | None:
        if len(self._cand_x) == 0:
            return None
        pts2 = self._extract_2d_scan(body_points)
        if pts2 is None:
            return None
        # Coarse 36-yaw x free-space search.
        coarse_peaks: list[tuple[float, float, float, float]] = []
        yaws = np.linspace(-math.pi, math.pi, 36, endpoint=False)
        for yaw in yaws:
            c, s = math.cos(yaw), math.sin(yaw)
            rot = np.column_stack((c * pts2[:, 0] - s * pts2[:, 1], s * pts2[:, 0] + c * pts2[:, 1]))
            scores, _ = self._eval_batch(self._cand_x, self._cand_y, rot)
            if len(scores) == 0:
                continue
            top_k = np.argsort(scores)[-3:][::-1]
            for idx in top_k:
                sc = float(scores[idx])
                if sc >= 0.45:
                    coarse_peaks.append((sc, float(self._cand_x[idx]), float(self._cand_y[idx]), float(yaw)))
        if not coarse_peaks:
            return None
        coarse_peaks.sort(key=lambda t: t[0], reverse=True)
        # Keep up to 8 spatially distinct coarse peaks for fine refinement.
        distinct_coarse: list[tuple[float, float, float, float]] = []
        for cand in coarse_peaks:
            _, cx, cy, cyaw = cand
            if all(
                math.hypot(cx - ox, cy - oy) >= 0.80
                or abs(math.remainder(cyaw - oyaw, 2.0 * math.pi)) >= math.radians(30.0)
                for _, ox, oy, oyaw in distinct_coarse
            ):
                distinct_coarse.append(cand)
                if len(distinct_coarse) >= 8:
                    break
        # Local fine refinement around each distinct coarse peak.
        offs = np.arange(-0.20, 0.201, 0.05)
        ox_g, oy_g = np.meshgrid(offs, offs)
        ox_f, oy_f = ox_g.ravel(), oy_g.ravel()
        dyaws = np.radians(np.arange(-6.0, 6.1, 2.0))
        refined: list[tuple[float, float, float, float, float]] = []
        for _, cx, cy, cyaw in distinct_coarse:
            best_local = (-1.0, 0.0, cx, cy, cyaw)
            xs = cx + ox_f
            ys = cy + oy_f
            for dyaw in dyaws:
                yaw = math.remainder(cyaw + float(dyaw), 2.0 * math.pi)
                c, s = math.cos(yaw), math.sin(yaw)
                rot = np.column_stack((c * pts2[:, 0] - s * pts2[:, 1], s * pts2[:, 0] + c * pts2[:, 1]))
                scores, inliers = self._eval_batch(xs, ys, rot)
                j = int(np.argmax(scores))
                sc = float(scores[j])
                if sc > best_local[0]:
                    best_local = (sc, float(inliers[j]), float(xs[j]), float(ys[j]), yaw)
            refined.append(best_local)
        refined.sort(key=lambda t: t[0], reverse=True)
        best_sc, best_inl, bx, by, byaw = refined[0]
        if best_sc < min_score or best_inl < min_inliers:
            return None
        rival_sc = 0.0
        for sc, _, rx, ry, ryaw in refined[1:]:
            if (math.hypot(rx - bx, ry - by) >= 1.0
                    or abs(math.remainder(ryaw - byaw, 2.0 * math.pi)) >= math.radians(35.0)):
                rival_sc = sc
                break
        margin = best_sc - rival_sc
        if margin < min_margin:
            return None
        pose = np.eye(4, dtype=float)
        c, s = math.cos(byaw), math.sin(byaw)
        pose[0, 0], pose[0, 1] = c, -s
        pose[1, 0], pose[1, 1] = s, c
        pose[0, 3], pose[1, 3] = bx, by
        return {
            'pose': pose,
            'score': best_sc,
            'inlier_fraction': best_inl,
            'margin': margin,
            'scan_points': len(pts2),
        }

    def observe(self, body_points, odom_from_body, now_mono: float) -> dict | None:
        """Require 2 odometry-consistent scan-to-grid matches within 6 s before locking."""
        odom = np.asarray(odom_from_body, dtype=float)
        if odom.shape != (4, 4) or not np.isfinite(odom).all():
            return None
        hit = self.match(body_points)
        if hit is None:
            return None
        cand = self._candidate
        if cand is not None and (now_mono - cand[2]) <= 6.0:
            try:
                pred = cand[0] @ np.linalg.solve(cand[1], odom)
                c_xy = math.hypot(
                    float(hit['pose'][0, 3]) - float(pred[0, 3]),
                    float(hit['pose'][1, 3]) - float(pred[1, 3]),
                )
                pyaw = math.atan2(float(pred[1, 0]), float(pred[0, 0]))
                hyaw = math.atan2(float(hit['pose'][1, 0]), float(hit['pose'][0, 0]))
                c_yaw = abs(math.remainder(hyaw - pyaw, 2.0 * math.pi))
                if c_xy <= 0.35 and c_yaw <= math.radians(15.0):
                    self._candidate = None
                    return hit
            except np.linalg.LinAlgError:
                pass
        self._candidate = (hit['pose'].copy(), odom.copy(), float(now_mono))
        return None


if __name__ == '__main__':
    import sys as _sys
    if len(_sys.argv) >= 2:
        _ipc_fd = None
        if len(_sys.argv) >= 4 and _sys.argv[2] == '--ipc-fd':
            _ipc_fd = int(_sys.argv[3])
        _saved_nav_worker_stdio(_sys.argv[1], ipc_fd=_ipc_fd)
