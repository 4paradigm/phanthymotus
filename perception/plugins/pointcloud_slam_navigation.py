"""Planar global scan localization in one immutable, body-referenced RTAB-Map segment."""
import math
import sqlite3
import subprocess
import time
from collections import deque
from contextlib import closing
from pathlib import Path

import numpy as np

from .pointcloud_slam_snapshot import _matrix, _optimized_poses, _transform, _unpack


# Fit in five height bands so a floor or a common wall alone cannot dominate XY correlation.
_HEIGHTS = np.array([.18, .60, 1.15, 1.70, 2.25, 3.06])
_RESOLUTION = .20  # Coarse search only. ICP and verification use the 3-D reference.
_SCAN_RANGE = 6.
_WINDOW = 22
_MIN_POINTS = 60
_MAX_MATCH_GAP_NS = 15_000_000_000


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


def _grid(database, *, stop_event=None, timeout_s=30.):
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
    # Mark unknown (-1) blind-spot cells directly under the robot's traversed mapping
    # trajectory as free (0), without ever overwriting detected obstacles (100).
    try:
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            poses = _optimized_poses(conn)
        ordered = [poses[k][:2, 3] for k in sorted(poses) if k > 0]
        if ordered:
            clear_r = .35
            rad = int(math.ceil(clear_r / size))
            yy, xx = np.ogrid[-rad:rad + 1, -rad:rad + 1]
            disk = (xx * xx + yy * yy) * (size * size) <= clear_r * clear_r
            pts = []
            for i, pt in enumerate(ordered):
                pts.append(pt)
                if i + 1 < len(ordered):
                    nxt = ordered[i + 1]
                    d = float(np.linalg.norm(nxt - pt))
                    if 0. < d < 2.0:
                        steps = max(1, int(math.ceil(d / (size * .5))))
                        for s in range(1, steps):
                            pts.append(pt + (nxt - pt) * (s / steps))
            for px, py in pts:
                gx, gy = int(math.floor((px - x) / size)), int(math.floor((py - y) / size))
                y0, y1 = max(0, gy - rad), min(height, gy + rad + 1)
                x0, x1 = max(0, gx - rad), min(width, gx + rad + 1)
                if y0 >= y1 or x0 >= x1:
                    continue
                sub = disk[y0 - (gy - rad):y1 - (gy - rad), x0 - (gx - rad):x1 - (gx - rad)]
                patch = data[y0:y1, x0:x1]
                patch[sub & (patch == -1)] = 0
    except sqlite3.Error:
        pass
    _fill_unknown_speckles(data)
    return dict(width=width, height=height, origin_x=x, origin_y=y, resolution=size, data=data)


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
                    points.append(_transform(body, poses[node_id]))
    if not points:
        raise ValueError('saved optimized graph has no XYZ scans')
    height = float(np.median([p[2, 3] for i, p in poses.items() if i > 0]))
    reference = _voxel(np.concatenate(points), .09)
    reference[:, 2] -= height  # Search relative to the body height of this floor.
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


class SavedMapNavigation:
    """Own one serial worker per selected segment. No methods perform ROS I/O."""
    _accepts_stop_event = True

    def __init__(self, database_path, *, stop_event=None):
        import cv2

        database = Path(database_path).resolve(strict=True)
        self.grid = _grid(database, stop_event=stop_event) if stop_event is not None else _grid(database)
        self._reference, self._height = _reference(database)
        self._tree = cv2.flann_Index(self._reference, dict(algorithm=1, trees=4))
        self._origin = np.floor(self._reference[:, :2].min(axis=0) / _RESOLUTION) * _RESOLUTION - 1
        shape = np.ceil((self._reference[:, :2].max(axis=0) + 1 - self._origin) / _RESOLUTION)
        if shape.prod() > 2_000_000:
            raise ValueError('saved map exceeds planar search capacity')
        self._layers = []
        for lo, hi in zip(_HEIGHTS, _HEIGHTS[1:]):
            band = self._reference[(self._reference[:, 2] >= lo) & (self._reference[:, 2] < hi), :2]
            x, y = np.rint((band - self._origin) / _RESOLUTION).astype(int).T
            raster = np.ones(shape[::-1].astype(int), dtype=np.uint8)
            raster[y, x] = 0
            if len(band):
                distance = cv2.distanceTransform(raster, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                raster = np.exp(-.5 * (distance * _RESOLUTION / .14) ** 2)
            else:
                raster = np.zeros_like(raster, dtype=np.float32)
            self._layers.append(raster)
        self.reset()

    def reset(self):
        self._window = deque(maxlen=_WINDOW)
        self._regular_search_stamp = 0
        self._last_search = None
        self._correction = None
        self._stamp = 0
        self._match_stamp = 0
        self._match_odom = None

    def _nearest(self, points):
        indices, squared = self._tree.knnSearch(np.ascontiguousarray(points, dtype=np.float32),
                                                1, params=dict(checks=32))
        return indices.ravel(), np.sqrt(squared.ravel())

    def _refine(self, fit, pose, steps=16):
        # Fit XY/yaw around the predicted base centre. Preserve roll, pitch and height.
        pose = pose.copy()
        for _ in range(steps):
            moved = _transform(fit, pose)
            ids, distances = self._nearest(moved)
            take = distances < .40
            if np.count_nonzero(take) < 15:
                break
            arm = moved[take, :2] - pose[:2, 3]
            diff = self._reference[ids[take], :2] - moved[take, :2]
            weight = np.sqrt(np.minimum(1., .12 / np.maximum(distances[take], 1e-7)))
            A = np.zeros((len(arm), 2, 3))
            A[:, 0, 0] = A[:, 1, 1] = 1.
            A[:, 0, 2], A[:, 1, 2] = -arm[:, 1], arm[:, 0]
            delta = np.linalg.lstsq((A * weight[:, None, None]).reshape(-1, 3),
                                    (diff * weight[:, None]).ravel(), rcond=None)[0]
            pose[:2, 3] += delta[:2]
            pose[:2, :3] = _rotation(delta[2]) @ pose[:2, :3]
            if np.linalg.norm(delta) < .0004:
                break
        return pose

    def _validation(self, points, pose):
        distances = self._nearest(_transform(points, pose))[1]
        return float(np.mean(distances < .15)), float(np.median(distances))

    def _candidates(self, fit):
        import cv2

        bands = np.searchsorted(_HEIGHTS, fit[:, 2], side='right') - 1
        radius = int(np.ceil(np.max(np.linalg.norm(fit[:, :2], axis=1)) / _RESOLUTION)) + 1
        candidates = []
        for angle in range(-180, 180, 5):
            yaw = math.radians(angle)
            offsets = np.rint(fit[:, :2] @ _rotation(yaw).T / _RESOLUTION).astype(int)
            score = np.zeros_like(self._layers[0])
            for i, layer in enumerate(self._layers):
                xy = offsets[bands == i] + radius
                if len(xy):
                    kernel = np.zeros((radius * 2 + 1, radius * 2 + 1), np.float32)
                    np.add.at(kernel, (xy[:, 1], xy[:, 0]), 1)
                    score += cv2.filter2D(layer, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            for _ in range(4):
                y, x = np.unravel_index(np.argmax(score), score.shape)
                tx, ty = self._origin + np.array([x, y]) * _RESOLUTION
                candidates.append((score[y, x], _planar(tx, ty, yaw)))
                score[max(0, y-5):y+6, max(0, x-5):x+6] = -np.inf
        distinct = []
        for _, candidate in sorted(candidates, reverse=True, key=lambda c: c[0]):
            if not any(_near(candidate, other) for other in distinct):
                distinct.append(candidate)
                if len(distinct) == 8:
                    break
        return distinct

    def _global(self):
        anchor = self._window[0][2]
        inv = np.linalg.inv(anchor)
        relative = [inv @ pose for _, _, pose in self._window]
        # Stationary cold-start scans require a stricter score and margin to
        # prevent confident aliases in long corridors.
        moved = any(np.linalg.norm(p[:2, 3]) >= 2 * _RESOLUTION or
                    abs(_yaw(p)) >= math.radians(15) for p in relative)
        if any(np.linalg.norm(p[:3, 3]) > 2 * _SCAN_RANGE for p in relative):
            return None, 0., 0.
        scans = [_transform(scan, p) for (_, scan, _), p in zip(self._window, relative)]
        fit = _voxel(np.concatenate(scans[::3]), .19)
        hold = _voxel(np.concatenate([s for n, s in enumerate(scans) if n % 3]), .17)
        checks = []
        for candidate in self._candidates(fit):
            pose = self._refine(fit, candidate)
            checks.append((self._validation(hold, pose)[0], pose))
        checks.sort(key=lambda c: c[0], reverse=True)
        score, best = checks[0]
        rival = max((s for s, p in checks[1:] if not _near(best, p)), default=0.)
        if moved:
            accepted = score >= .78 and score - rival >= .12
        else:
            margin = score - rival
            accepted = (score >= .88 and margin >= .12) or (score >= .94 and margin >= .06)
        correction = best @ inv if accepted else None
        return correction, score, rival

    def _verify_after_odom_gap(self, fit, hold, mapped, score):
        # Only the current scan can distinguish the predicted location from
        # an identical corridor after an unobserved change in odometry.
        for candidate in self._candidates(fit):
            rival = self._refine(fit, candidate)
            if not _near(rival, mapped) and score - self._validation(hold, rival)[0] < .12:
                return False
        return True

    def observe(self, stamp_ns, body_points, odom_from_body, *, stationary_since_ns=None,
                reacquiring=False, odom_gap_stamp_ns=None):
        """Accept matched capture-time inputs. Every emitted pose verifies the current scan."""
        result = dict(status='searching', pose=None, stamp_ns=stamp_ns, last_match_stamp_ns=None,
                      inlier_fraction=0.)
        if stamp_ns <= self._stamp or (odom_gap_stamp_ns is not None and stamp_ns < odom_gap_stamp_ns):
            return result
        previous_stamp, self._stamp = self._stamp, stamp_ns
        pose = np.asarray(odom_from_body, dtype=float)
        scan = _scan(body_points)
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
        if correction is None:
            if len(self._window) < 3:
                return result
            if len(self._window) < _WINDOW:
                if self._last_search is not None:
                    last_stamp, last_pose = self._last_search
                    if stamp_ns - last_stamp < 3_000_000_000 or _near(pose, last_pose):
                        return result
            # The middle timestamp advances past the regular search after
            # half a window of new scans. Extra attempts must not postpone it.
            elif self._window[_WINDOW // 2 - 1][0] >= self._regular_search_stamp:
                self._regular_search_stamp = stamp_ns
            else:
                last_stamp, last_pose = self._last_search
                if stamp_ns - last_stamp < 2_000_000_000 or _near(pose, last_pose):
                    return result
            self._last_search = stamp_ns, pose.copy()
            correction, score, rival = self._global()
            result.update(global_inlier_fraction=score, alternative_fraction=rival)
            if correction is None:
                return result
        predicted = correction @ pose
        # Disjoint voxels from the current frame fit and independently check the update.
        sampled = _voxel(scan, .17)
        predicted_fraction, predicted_error = self._validation(sampled[1::2], predicted)
        refined = self._refine(sampled[::2], predicted, steps=5)
        fraction, error = self._validation(sampled[1::2], refined)
        # Avoid ratcheting along a repeated wall on stationary scans.
        if predicted_fraction >= .78 and fraction < predicted_fraction + .04 and predicted_error - error < .012:
            refined, fraction = predicted, predicted_fraction
        result['inlier_fraction'] = fraction
        # A global window can match earlier views even when the current scan has left the map.
        reacquiring = (self._correction is None or reacquiring or long_gap
                       or previous_stamp != self._match_stamp)
        if reacquiring and fraction < .78:
            refined = self._refine(sampled[::2], predicted)
            fraction, _ = self._validation(sampled[1::2], refined)
            result['inlier_fraction'] = fraction
        if fraction < (.78 if reacquiring else .64) or not _near(refined, predicted):
            return result
        if odom_gap and not self._verify_after_odom_gap(sampled[::2], sampled[1::2], refined, fraction):
            return result
        self._match_odom = pose.copy()
        self._match_stamp = stamp_ns
        self._correction = refined @ np.linalg.inv(pose)
        mapped = refined.copy()
        mapped[2, 3] += self._height
        result.update(status='localized', pose=mapped, last_match_stamp_ns=stamp_ns)
        return result
