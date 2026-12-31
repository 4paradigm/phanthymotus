"""Validate original bytes before normalizing native XYZ layout."""
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import uuid
import numpy as np

def decode_cloud(msg, *, max_points, sample=False):
    """Read finite XYZ float32 points, including padded and organized clouds."""
    try:
        stamp = msg.header.stamp
        sec, nsec = stamp.sec, stamp.nanosec
        frame = msg.header.frame_id
        width, height, step, row = msg.width, msg.height, msg.point_step, msg.row_step
        if (type(sec) is not int or type(nsec) is not int or
                not 0 <= nsec < 1_000_000_000 or not isinstance(frame, str)):
            raise ValueError('cloud needs an integer timestamp and string frame')
        if (any(type(v) is not int or v <= 0 for v in (width, height, step, row)) or
                (not sample and width * height > max_points) or row < width * step or len(msg.data) != row * height or len(msg.data) > 64*1024*1024):
            raise ValueError('invalid cloud dimensions or capacity')
        fields = {}
        for field in msg.fields:
            if field.name in ('x', 'y', 'z'):
                if (field.name in fields or field.datatype != 7 or
                        field.count != 1 or type(field.offset) is not int or
                        field.offset < 0 or field.offset + 4 > step):
                    raise ValueError('unsupported XYZ fields')
                fields[field.name] = field.offset
        offsets = sorted(fields.values())
        if (set(fields) != {'x', 'y', 'z'} or
                any(b - a < 4 for a, b in zip(offsets, offsets[1:]))):
            raise ValueError('missing or overlapping XYZ fields')
        raw = memoryview(msg.data)
        dtype = '>f4' if msg.is_bigendian else '<f4'
        indices = np.linspace(0, width * height - 1, min(max_points, width * height), dtype=int)
        points = np.stack([np.ndarray((height, width), dtype=dtype, buffer=raw,
                                     offset=fields[key], strides=(row, step))[indices // width, indices % width]
                           for key in ('x', 'y', 'z')], axis=1)
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            raise ValueError('cloud has no finite points')
        return sec * 1_000_000_000 + nsec, frame, points
    except (AttributeError, TypeError, BufferError) as error:
        raise ValueError('invalid PointCloud2') from error


def filter_far_range_outliers(points, *, far_range_m=4.5, max_range_m=None,
                              voxel_size_m=0.25, min_neighbors=3):
    """Drop isolated far-range depth spikes without altering near-range or surviving points."""
    if not len(points):
        return points
    ranges_sq = np.einsum('ij,ij->i', points, points)
    keep = np.ones(len(points), dtype=bool)
    if max_range_m is not None:
        max_r = float(max_range_m)
        if not np.isfinite(max_r) or max_r <= 0.0:
            raise ValueError('max_range_m must be a positive finite number')
        keep &= ranges_sq <= max_r * max_r
    if far_range_m is not None and int(min_neighbors) > 1:
        far_r = float(far_range_m)
        voxel = float(voxel_size_m)
        if not np.isfinite(far_r) or far_r <= 0.0 or not np.isfinite(voxel) or voxel <= 0.0:
            raise ValueError('far_range_m and voxel_size_m must be positive finite numbers')
        far_idx = np.nonzero(keep & (ranges_sq >= far_r * far_r))[0]
        if far_idx.size:
            coords = np.floor(points[far_idx] / voxel).astype(np.int64)
            unique_voxels, inverse, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
            voxel_counts = {tuple(v): int(c) for v, c in zip(unique_voxels.tolist(), counts.tolist())}
            neighborhood_counts = np.empty(len(unique_voxels), dtype=np.int64)
            for idx, (vx, vy, vz) in enumerate(unique_voxels.tolist()):
                total = 0
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            total += voxel_counts.get((vx + dx, vy + dy, vz + dz), 0)
                neighborhood_counts[idx] = total
            keep[far_idx[neighborhood_counts[inverse] < int(min_neighbors)]] = False
    return points[keep]


@dataclass(frozen=True)
class NormalizedCloud:
    message: object
    source_digest: str
    output_digest: str
    source_digest_verified: bool
    context: object
    points: object = None


def repack_xyz_cloud(message, points):
    """Repack an (N, 3) float32 array into a dense little-endian XYZ PointCloud2."""
    from array import array
    raw_bytes = np.ascontiguousarray(points, dtype='<f4').tobytes()
    try:
        out = type(message)()
        out.header = deepcopy(message.header)
    except Exception:
        out = deepcopy(message)
    out.fields = [deepcopy(next(f for f in message.fields if f.name == name)) for name in ('x', 'y', 'z')]
    for index, field in enumerate(out.fields):
        field.offset = index * 4
    out.width, out.height = len(points), 1
    out.point_step, out.row_step = 12, len(points) * 12
    out.is_bigendian, out.is_dense = False, True
    out.data = array('B', raw_bytes)
    return out, raw_bytes


class DynamicPointFilter:
    """Reject transient moving objects via sliding-window dual-offset voxel consistency.

    Designed to tolerate legged-robot gait sway (Bumi) without dropping static obstacles:
    - Anisotropic XY (0.22 m) / Z (0.30 m) dual-offset (half-shifted) voxels absorb
      pitch/vertical bobbing and +/-0.11 m XY jitter while rejecting walking motion.
    - Only filters near-field points (<= 3.5 m), leaving far walls untouched where
      angular sway magnifies translation jitter.
    - Bypasses the frame cleanly if overlap drops below 30% or 64 points (fast turns
      or stumbles) so SLAM is never starved of geometry.
    """

    def __init__(self, *, xy_voxel_m=0.22, z_voxel_m=0.30, max_filter_range_m=3.5,
                 window_frames=6, max_gap_ns=3_000_000_000, max_pose_jump_m=2.0,
                 min_keep_points=64, min_keep_ratio=0.30):
        from collections import deque
        self._scale = np.array([float(xy_voxel_m), float(xy_voxel_m), float(z_voxel_m)], dtype=np.float64)
        self._half = self._scale * 0.5
        self._max_range_sq = float(max_filter_range_m) ** 2
        self._history = deque(maxlen=max(1, int(window_frames) - 1))
        self._max_gap_ns = int(max_gap_ns)
        self._max_pose_jump_sq = float(max_pose_jump_m) ** 2
        self._min_keep_points = int(min_keep_points)
        self._min_keep_ratio = float(min_keep_ratio)
        self._last_stamp_ns = None
        self._last_origin = None
        self._last_pos = None

    def reset(self):
        self._history.clear()
        self._last_stamp_ns = None
        self._last_origin = None
        self._last_pos = None

    @staticmethod
    def _pack_voxels(pts_world, scale, offset):
        coords = np.floor((pts_world + offset) / scale).astype(np.int64)
        # 21-bit signed offset per axis (+/-1,048,575 voxels -> >200 km range).
        ix = np.clip(coords[:, 0] + 1_048_576, 0, 2_097_151)
        iy = np.clip(coords[:, 1] + 1_048_576, 0, 2_097_151)
        iz = np.clip(coords[:, 2] + 1_048_576, 0, 2_097_151)
        return ix | (iy << 21) | (iz << 42)

    def filter_points(self, points_cloud, world_from_cloud, stamp_ns, *, origin_key=None):
        pts = np.asarray(points_cloud, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < self._min_keep_points:
            return pts
        transform = np.asarray(world_from_cloud, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            return pts
        pos = transform[:3, 3]
        if (self._last_stamp_ns is not None and (
                origin_key != self._last_origin
                or stamp_ns < self._last_stamp_ns
                or stamp_ns - self._last_stamp_ns > self._max_gap_ns
                or float(np.sum((pos - self._last_pos) ** 2)) > self._max_pose_jump_sq)):
            self._history.clear()
        self._last_stamp_ns = int(stamp_ns)
        self._last_origin = origin_key
        self._last_pos = pos.copy()

        ranges_sq = np.sum(pts.astype(np.float64) ** 2, axis=1)
        near = ranges_sq <= self._max_range_sq
        if not np.any(near):
            return pts
        near_world = pts[near].astype(np.float64) @ transform[:3, :3].T + pos
        keys_a = self._pack_voxels(near_world, self._scale, 0.0)
        keys_b = self._pack_voxels(near_world, self._scale, self._half)
        uniq_a = np.unique(keys_a)
        uniq_b = np.unique(keys_b)

        if not self._history:
            self._history.append((uniq_a, uniq_b))
            return pts

        hist_a = np.concatenate([h[0] for h in self._history])
        hist_b = np.concatenate([h[1] for h in self._history])
        matched_near = np.isin(keys_a, hist_a) | np.isin(keys_b, hist_b)
        self._history.append((uniq_a, uniq_b))

        keep = ~near
        keep[near] = matched_near
        kept_count = int(np.count_nonzero(keep))
        if kept_count < self._min_keep_points or kept_count < len(pts) * self._min_keep_ratio:
            return pts
        if kept_count == len(pts):
            return pts
        return np.ascontiguousarray(pts[keep], dtype=np.float32)


def normalize_cloud(message, source_context, validated_source_digest, *, max_points=1_000_000,
                    max_range_m=None, far_outlier_range_m=None,
                    far_outlier_voxel_m=0.25, far_outlier_min_neighbors=3,
                    source_digest=None):
    digest = source_digest or hashlib.sha256(message.data).hexdigest()
    _, _, points = decode_cloud(message, max_points=max_points)
    range_filtered = False
    if max_range_m is not None or far_outlier_range_m is not None:
        before = len(points)
        points = filter_far_range_outliers(
            points,
            far_range_m=far_outlier_range_m,
            max_range_m=max_range_m,
            voxel_size_m=far_outlier_voxel_m,
            min_neighbors=far_outlier_min_neighbors,
        )
        if not len(points):
            raise ValueError('cloud has no finite points after range filtering')
        range_filtered = len(points) != before
    xyz = {f.name:f.offset for f in message.fields if f.name in ('x', 'y', 'z')}
    changed = (message.is_bigendian or message.row_step != message.width*message.point_step or
               xyz != dict(x=0,y=4,z=8) or len(points) != message.width*message.height)
    if changed:
        out, raw_bytes = repack_xyz_cloud(message, points)
        out_digest = hashlib.sha256(raw_bytes).hexdigest()
    else:
        out = deepcopy(message)
        out_digest = digest
    context = source_context
    if context is not None and changed:
        transforms = context.transformations + ('normalize_xyz',)
        if range_filtered:
            transforms = transforms + ('filter_far_outliers',)
        context = replace(context, observation_id=uuid.uuid4().hex,
                          parent_observation_ids=(context.observation_id,),
                          transformations=transforms)
    return NormalizedCloud(out, digest, out_digest,
                           validated_source_digest == digest, context, points)


def decode_depth_to_cloud(msg, camera_info, *, min_depth_m=0.1, max_depth_m=6.0, max_points=30000):
    """Decode one compressed `image/depth-zlib` message into metric XYZ points,
    a lightweight dense `PointCloud2` message, and the full dense `measured_depth` tuple.
    """
    from array import array
    from types import SimpleNamespace
    from .camera_geometry import CameraModel, decode_depth_zlib, depth_scale
    from .pointcloud_math import backproject_depth, decimation_stride, filter_far_depth_outliers, pinhole_of

    if not isinstance(camera_info, dict):
        raise ValueError('depth input requires camera_info with intrinsics and dimensions')
    stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
    sec, nsec = getattr(stamp, 'sec', None), getattr(stamp, 'nanosec', None)
    if type(sec) is not int or type(nsec) is not int or not 0 <= nsec < 1_000_000_000:
        raise ValueError('depth frame needs an integer timestamp')
    stamp_ns = sec * 1_000_000_000 + nsec

    raw_frame = getattr(getattr(msg, 'header', None), 'frame_id', '')
    vendor = camera_info.get('vendor') if isinstance(camera_info.get('vendor'), dict) else {}
    frame = str(raw_frame or vendor.get('frame_id') or camera_info.get('frame_id') or '')

    width = int(camera_info['width'])
    height = int(camera_info['height'])
    if width <= 0 or height <= 0:
        raise ValueError('depth camera_info dimensions must be positive')
    fmt = str(getattr(msg, 'format', '') or '').lower()
    floating = ('32fc1' in fmt) or ('f32' in fmt)
    raw = decode_depth_zlib(bytes(msg.data), width, height, floating=floating)
    scale = 1.0 if floating else float(depth_scale(camera_info))
    depth_m = raw.astype(np.float32) * np.float32(scale)

    try:
        source_model = CameraModel(camera_info)
        fx = float(source_model.K[0, 0])
        fy = float(source_model.K[1, 1])
        cx = float(source_model.K[0, 2])
        cy = float(source_model.K[1, 2])
    except ValueError:
        fx, fy, cx, cy = pinhole_of(camera_info, width, height)
        source_model = (float(fx), float(fy), float(cx), float(cy))

    stride = decimation_stride(width, height, int(max_points))
    xyz = backproject_depth(depth_m, fx, fy, cx, cy, stride, float(min_depth_m), float(max_depth_m))
    xyz = filter_far_depth_outliers(xyz)
    points = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError('depth frame has no finite points')

    raw_bytes = np.ascontiguousarray(points, dtype='<f4').tobytes()
    header = deepcopy(msg.header)
    header.frame_id = frame
    try:
        from sensor_msgs.msg import PointCloud2, PointField
        fields = [
            PointField(name=name, offset=i * 4, datatype=7, count=1)
            for i, name in enumerate(('x', 'y', 'z'))
        ]
        cloud_msg = PointCloud2(
            header=header,
            height=1,
            width=len(points),
            fields=fields,
            is_bigendian=False,
            point_step=12,
            row_step=len(points) * 12,
            is_dense=True,
            data=array('B', raw_bytes),
        )
    except Exception:
        fields = [
            SimpleNamespace(name=name, offset=i * 4, datatype=7, count=1)
            for i, name in enumerate(('x', 'y', 'z'))
        ]
        cloud_msg = SimpleNamespace(
            header=header,
            height=1,
            width=len(points),
            fields=fields,
            is_bigendian=False,
            point_step=12,
            row_step=len(points) * 12,
            is_dense=True,
            data=array('B', raw_bytes),
        )
    measured_depth = (depth_m, source_model, float(min_depth_m), float(max_depth_m))
    return stamp_ns, frame, points, cloud_msg, measured_depth
