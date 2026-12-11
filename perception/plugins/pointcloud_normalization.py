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


def normalize_cloud(message, source_context, validated_source_digest, *, max_points=1_000_000,
                    max_range_m=None, far_outlier_range_m=None,
                    far_outlier_voxel_m=0.25, far_outlier_min_neighbors=3,
                    source_digest=None):
    from array import array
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
        raw_bytes = np.ascontiguousarray(points, dtype='<f4').tobytes()
        try:
            out = type(message)()
            out.header = deepcopy(message.header)
        except Exception:
            out = deepcopy(message)
        out.fields = [deepcopy(next(f for f in message.fields if f.name == name)) for name in ('x','y','z')]
        for index, field in enumerate(out.fields):field.offset = index*4
        out.width, out.height = len(points), 1
        out.point_step, out.row_step = 12, len(points)*12
        out.is_bigendian, out.is_dense = False, True
        out.data = array('B', raw_bytes)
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
                           validated_source_digest == digest, context)
