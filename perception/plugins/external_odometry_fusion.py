"""Card-lifetime body odometry with ordered external motion and visual corrections."""
from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import math
import uuid

import numpy as np

from .external_motion_learning import ExternalMotionLearner, se3_exp, se3_log, se3_right_jacobian
from .pointcloud_slam_contract import declares_measured_body
from .pointcloud_slam_transforms import rigid, within_measured_motion_bounds
from .rgbd_fusion import quaternion
from .rgbd_imu import rotation_from_quaternion

_GRAVITY_BRIDGE_NS = 500_000_000
_HISTORY_NS = 10_000_000_000
_MAX_EVENTS = 512
_MAX_INTERVAL_NS = 1_500_000_000
_ATTITUDE_INTERVAL_NS = 250_000_000
_IMU_RP_TOLERANCE_RAD = math.radians(3.0)
_IMU_GYRO_SCALE_TOL = 0.15
_LATE_STEP_MIN_M = 0.02
_PLANAR_POSE = ('planar',)
_MEASURED_PLANAR = ('measured_planar_chassis',)
_MEASURED_SPATIAL = ('measured_spatial_body',)
_MEASURED_MODELS = (_MEASURED_PLANAR, _MEASURED_SPATIAL)
_FULL = np.ones(6, dtype=bool)
_FULL.setflags(write=False)
_ANGULAR = np.array([False, False, False, True, True, True])
_ANGULAR.setflags(write=False)
_PLANAR_MASK = np.array([True, True, False, False, False, True])
_PLANAR_MASK.setflags(write=False)
_ZERO_MASK = np.zeros(6, dtype=bool)
_ZERO_MASK.setflags(write=False)
_DEFAULT_VARIANCE = np.square([.025, .025, .035, .03, .03, .03])
_DEFAULT_COVARIANCE = np.diag(_DEFAULT_VARIANCE)
_DEFAULT_COVARIANCE.setflags(write=False)
_EYE4 = np.eye(4)
_EYE4.setflags(write=False)
_OFF_DIAG_MASK_6 = ~np.eye(6, dtype=bool)
_STEP_CACHE_MAX = 2048
_INTERVAL_CACHE_MAX = 1024


def _se3_inv(matrix):
    rot = matrix[:3, :3]
    result = np.empty((4, 4), dtype=float)
    result[:3, :3] = rot.T
    result[:3, 3] = -(rot.T @ matrix[:3, 3])
    result[3, 0] = result[3, 1] = result[3, 2] = 0.
    result[3, 3] = 1.
    return result


def _se3_rel(left, right):
    rot = left[:3, :3].T
    result = np.empty((4, 4), dtype=float)
    result[:3, :3] = rot @ right[:3, :3]
    result[:3, 3] = rot @ (right[:3, 3] - left[:3, 3])
    result[3, 0] = result[3, 1] = result[3, 2] = 0.
    result[3, 3] = 1.
    return result


def _so3_log(rotation):
    r00 = float(rotation[0, 0]); r01 = float(rotation[0, 1]); r02 = float(rotation[0, 2])
    r10 = float(rotation[1, 0]); r11 = float(rotation[1, 1]); r12 = float(rotation[1, 2])
    r20 = float(rotation[2, 0]); r21 = float(rotation[2, 1]); r22 = float(rotation[2, 2])
    ax = .5 * (r21 - r12)
    ay = .5 * (r02 - r20)
    az = .5 * (r10 - r01)
    sine = math.sqrt(ax * ax + ay * ay + az * az)
    cosine = (r00 + r11 + r22 - 1.) * .5
    angle = math.atan2(sine, cosine)
    if angle > math.pi - 1e-5:
        _, vectors = np.linalg.eigh((rotation + rotation.T) * .5)
        dx = float(vectors[0, -1]); dy = float(vectors[1, -1]); dz = float(vectors[2, -1])
        sign = -1. if (dx * ax + dy * ay + dz * az) < 0. else 1.
        scale = angle * sign
        return dx * scale, dy * scale, dz * scale
    scale = (1. + angle * angle / 6.) if angle < 1e-6 else (angle / sine)
    return ax * scale, ay * scale, az * scale


def _so3_exp(wx, wy, wz):
    squared = wx * wx + wy * wy + wz * wz
    angle = math.sqrt(squared)
    if angle < 1e-3:
        sin_ratio = 1. - squared / 6. + squared * squared / 120.
        cos_ratio = .5 - squared / 24. + squared * squared / 720.
    else:
        sin_ratio = math.sin(angle) / angle
        half_sin = math.sin(.5 * angle) / angle
        cos_ratio = 2. * half_sin * half_sin
    xx = wx * wx; yy = wy * wy; zz = wz * wz
    xy = wx * wy; xz = wx * wz; yz = wy * wz
    return np.array((
        (1. - cos_ratio * (yy + zz), cos_ratio * xy - sin_ratio * wz, cos_ratio * xz + sin_ratio * wy),
        (cos_ratio * xy + sin_ratio * wz, 1. - cos_ratio * (xx + zz), cos_ratio * yz - sin_ratio * wx),
        (cos_ratio * xz - sin_ratio * wy, cos_ratio * yz + sin_ratio * wx, 1. - cos_ratio * (xx + yy)),
    ), dtype=float)


def _vector(value, shape):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError('odometry requires finite numeric vectors')
    return array


def _scale(packet, name):
    value = packet.get(name, 1.)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not np.isfinite(value) or value <= 0.):
        raise ValueError(name + ' must be finite and positive')
    return value


def pose_matrix(pose):
    xyz = _vector(pose.get('position'), (3,))
    q = _vector(pose.get('quaternion'), (4,))
    scale = np.max(np.abs(q))
    if scale == 0:
        raise ValueError('odometry quaternion is zero')
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_from_quaternion(q / scale / np.linalg.norm(q / scale))
    matrix[:3, 3] = xyz
    return matrix


def _rot_adjoint(rotation):
    result = np.zeros((6, 6))
    result[:3, :3] = result[3:, 3:] = rotation
    return result


def _adjoint_inv(matrix):
    """Adjoint of matrix^{-1} for SE(3) without allocating the inverse matrix."""
    rt = matrix[:3, :3].T
    x = float(matrix[0, 3]); y = float(matrix[1, 3]); z = float(matrix[2, 3])
    result = np.zeros((6, 6))
    result[:3, :3] = result[3:, 3:] = rt
    if x != 0. or y != 0. or z != 0.:
        # Ad(T^{-1})[:3, 3:] = -R^T [t]_x = [(-R^T t)]_x R^T
        # Column j of -[t]_x: [0, -z, y], [z, 0, -x], [-y, x, 0]
        r0 = rt[:, 0]; r1 = rt[:, 1]; r2 = rt[:, 2]
        result[:3, 3] = y * r2 - z * r1
        result[:3, 4] = z * r0 - x * r2
        result[:3, 5] = x * r1 - y * r0
    return result


def _adjoint(matrix):
    rotation = matrix[:3, :3]
    x = float(matrix[0, 3]); y = float(matrix[1, 3]); z = float(matrix[2, 3])
    result = np.zeros((6, 6))
    result[:3, :3] = result[3:, 3:] = rotation
    if x != 0. or y != 0. or z != 0.:
        r0 = rotation[0]; r1 = rotation[1]; r2 = rotation[2]
        result[0, 3:] = y * r2 - z * r1
        result[1, 3:] = z * r0 - x * r2
        result[2, 3:] = x * r1 - y * r0
    return result


def _yaw_rotation(angle):
    a = float(angle)
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)), dtype=float)


def _heading(rotation):
    # When body X points straight up, use the horizontal projection of body Y.
    axis = 0 if math.hypot(float(rotation[0, 0]), float(rotation[1, 0])) > 1e-6 else 1
    x = float(rotation[0, axis]); y = float(rotation[1, axis])
    return math.atan2(y, x) - axis * (math.pi * .5), axis


def _footprint(pose, basis):
    """Planar pose, and maps between body perturbations and planar perturbations."""
    rotation = basis.T @ pose[:3, :3]
    heading, axis = _heading(rotation)
    x = float(rotation[0, axis]); y = float(rotation[1, axis])
    inv_sq = 1. / (x * x + y * y)
    # v = rotation.T @ [-y, x, 0]
    v0 = (-y * float(rotation[0, 0]) + x * float(rotation[1, 0])) * inv_sq
    v1 = (-y * float(rotation[0, 1]) + x * float(rotation[1, 1])) * inv_sq
    v2 = (-y * float(rotation[0, 2]) + x * float(rotation[1, 2])) * inv_sq
    projection = np.zeros((3, 6))
    projection[:2, :3] = rotation[:2]
    if axis == 0:
        projection[2, 4] = -v2
        projection[2, 5] = v1
    else:
        projection[2, 3] = v2
        projection[2, 5] = -v0
    lift = np.zeros((6, 3))
    lift[:3, :2] = rotation[:2].T
    lift[3:, 2] = rotation[2]
    t = pose[:3, 3]
    coords = np.array((
        float(basis[0, 0] * t[0] + basis[1, 0] * t[1] + basis[2, 0] * t[2]),
        float(basis[0, 1] * t[0] + basis[1, 1] * t[1] + basis[2, 1] * t[2]),
        heading,
    ), dtype=float)
    return coords, projection, lift


def _footprint_lift(pose, basis):
    rotation = basis.T @ pose[:3, :3]
    lift = np.zeros((6, 3))
    lift[:3, :2] = rotation[:2].T
    lift[3:, 2] = rotation[2]
    return lift


def _move_footprint(pose, basis, change):
    """Apply horizontal displacement and heading about the body's own origin."""
    moved = pose.copy()
    moved[:3, 3] += basis[:, :2] @ change[:2]
    moved[:3, :3] = basis @ _yaw_rotation(change[2]) @ basis.T @ pose[:3, :3]
    return moved


def _planar_visual_update(state, target, variance, gate_roll_pitch=False):
    # Work in the predicted heading axes so the planar correction keeps its usual
    # forward/lateral bounds. The accepted visual pose supplies the other three DoF.
    plane = state.planar_basis
    heading, _ = _heading(plane.T @ state.transform[:3, :3])
    if gate_roll_pitch:
        vis_heading, _ = _heading(plane.T @ target[:3, :3])
        dyaw = math.atan2(math.sin(vis_heading - heading), math.cos(vis_heading - heading))
        target = target.copy()
        target[:3, :3] = plane @ _yaw_rotation(dyaw) @ plane.T @ state.transform[:3, :3]
    basis = plane @ _yaw_rotation(heading)
    predicted, prior_axes, _ = _footprint(state.transform, basis)
    visual, visual_axes, visual_lift = _footprint(target, basis)
    residual = visual - predicted
    residual[2] = math.atan2(math.sin(float(residual[2])), math.cos(float(residual[2])))
    prior_var = np.diag(prior_axes @ state.covariance @ prior_axes.T)
    visual_var = (visual_axes**2) @ variance
    gain = np.clip(prior_var / (prior_var + visual_var), 0., .8)
    correction = gain * residual
    applied = np.clip(correction, -.05, .05)
    transform = _move_footprint(target, basis, applied - residual)
    _, _, lift = _footprint(transform, basis)
    prior = (lift * (1.-gain)) @ prior_axes
    measurement = np.eye(6) + (lift * gain - visual_lift) @ visual_axes
    # Only the shared planar coordinates blend two uncertainties; height and tilt
    # keep the visual measurement uncertainty. Retain prior/visual cross-axis terms.
    prior_noise = prior @ state.noise @ prior.T
    unapplied = lift @ (correction - applied)
    prior_noise += np.outer(unapplied, unapplied)
    noise = prior_noise + (measurement * variance) @ measurement.T
    relative = measurement - np.eye(6)
    carry = prior_noise + (relative * variance) @ relative.T
    return transform, noise, prior @ state.sensitivity, carry


def _world_pose_offset(reference, target):
    """Pose-origin displacement and rotation-vector error in fixed world axes."""
    wx, wy, wz = _so3_log(target[:3, :3] @ reference[:3, :3].T)
    return np.array((
        float(target[0, 3] - reference[0, 3]),
        float(target[1, 3] - reference[1, 3]),
        float(target[2, 3] - reference[2, 3]),
        wx, wy, wz,
    ), dtype=float)


def body_pose_observation(pose, body_from_camera):
    camera = pose_matrix(pose)
    body = camera @ _se3_inv(body_from_camera)
    covariance = pose.get('covariance')
    if covariance is None:
        return body, None
    covariance = _vector(covariance, (36,)).reshape(6, 6)
    camera_axes = np.eye(4)
    camera_axes[:3, :3] = camera[:3, :3].T
    transport = _adjoint(body_from_camera) @ _adjoint(camera_axes)
    variance = np.maximum(np.diag(transport @ covariance @ transport.T), _DEFAULT_VARIANCE)
    return body, variance


def _positive_covariance(matrix):
    if not np.isfinite(matrix).all():
        return None
    scale = float(np.max(np.abs(matrix)))
    if scale == 0.:
        return matrix
    normalized = matrix / scale
    if float(np.max(np.abs(normalized - normalized.T))) > 1e-10:
        return None
    normalized = .5 * (normalized + normalized.T)
    if normalized.shape == (6, 6) and not normalized[_OFF_DIAG_MASK_6].any():
        diag = normalized.diagonal()
        min_val = float(np.min(diag))
        if min_val < -1e-10:
            return None
        if min_val < 0.:
            normalized = np.diag(np.maximum(diag, 0.))
        return normalized * scale
    try:
        np.linalg.cholesky(normalized)
        return normalized * scale
    except np.linalg.LinAlgError:
        pass
    values, axes = np.linalg.eigh(normalized)
    if values[0] < -1e-10:
        return None
    if values[0] < 0.:
        normalized = (axes * np.maximum(values, 0.)) @ axes.T
    return normalized * scale


def _optional_covariance(value, units):
    try:
        covariance = _vector(value, (36,)).reshape(6, 6)
        units = np.asarray(units)
        with np.errstate(over='ignore', invalid='ignore'):
            return _positive_covariance(covariance * units[:, None] * units)
    except (TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
        return None  # An optional covariance must not interrupt valid motion.


@dataclass(frozen=True)
class Motion:
    pose: np.ndarray | None
    twist: np.ndarray | None
    mask: np.ndarray
    origin: tuple
    reset: bool
    covariance: np.ndarray
    model: tuple | None
    process_covariance: np.ndarray | None = None
    body_from_sensor: np.ndarray | None = None
    body_angular_velocity: np.ndarray | None = None
    body_gravity: tuple | None = None

    def order_key(self):
        vector = self.pose if self.pose is not None else self.twist
        covariance = self.process_covariance
        return (self.reset, self.pose is not None, vector.tobytes() if vector is not None else b'',
                self.mask.tobytes(), repr(self.origin), self.covariance.tobytes(), repr(self.model),
                covariance is not None, covariance.tobytes() if covariance is not None else b'',
                self.body_from_sensor.tobytes() if self.body_from_sensor is not None else b'',
                self.body_angular_velocity.tobytes() if self.body_angular_velocity is not None else b'',
                self.body_gravity or ())


def decode_motion(packet, receipt_ns):
    """Normalize body-frame pose or twist, with numeric time and an optional transform."""
    if not isinstance(packet, dict) or packet.get('schema') != 'motus.odom/1':
        raise ValueError('external odometry requires motus.odom/1')
    vendor = packet.get('vendor')
    vendor = vendor if isinstance(vendor, dict) else {}
    quality = vendor.get('motus_slam')
    quality = quality if isinstance(quality, dict) else {}
    if quality.get('pose_source') == 'external_fusion' or vendor.get('source') in (
            'rgbd_eskf', 'rtabmap_rgbd_odometry', 'rgbd_external_fusion'):
        raise ValueError('a visual odometry output cannot feed its own external motion path')
    stamp = packet.get('stamp_ns', quality.get('stamp_ns'))
    if stamp is None:
        ms = packet.get('stamp_ms')
        stamp = receipt_ns if ms is None else ms * 1_000_000 if type(ms) is int else None
    offset = packet.get('time_offset_ns', 0)
    if type(stamp) is not int or type(offset) is not int or stamp + offset <= 0:
        raise ValueError('external odometry timestamp must be positive integer nanoseconds')
    stamp += offset
    sensor = packet.get('body_from_sensor')
    mount = rigid(sensor) if sensor is not None else None
    record = packet.get('pose')
    pose = pose_matrix(record) if isinstance(record, dict) else None
    process_covariance = None
    body_angular_velocity = None
    if pose is not None:
        length_scale = _scale(packet, 'length_scale_m')
        pose[:3, 3] *= length_scale
        # Explicit cumulative process noise in this pose origin's world axes.
        # Total pose covariance is not generally an additive process accumulator.
        process_covariance = _optional_covariance(record.get('process_covariance'),
                                                  [length_scale]*3 + [1.]*3)
        rate = packet.get('twist')
        if isinstance(rate, (list, tuple)) and len(rate) == 6:
            try:
                body_angular_velocity = _vector(rate[3:], (3,)) * _scale(packet, 'angular_scale_radps')
                if mount is not None:
                    body_angular_velocity = mount[:3, :3] @ body_angular_velocity
            except (TypeError, ValueError, OverflowError):
                pass  # Attitude continuity is optional evidence.
    if pose is not None and mount is not None:
        pose = pose @ _se3_inv(mount)
    measured_body = (pose is not None and declares_measured_body(quality) and
                     (quality.get('planar') is True or quality.get('pose_kind') == 'measured') and
                     quality.get('status') == 'tracking' and quality.get('stamp_source') == 'measurement' and
                     quality.get('stamp_ns') == stamp - offset and
                     all(isinstance(v, str) and v for v in (quality.get('segment_id'), record.get('frame_id'),
                                                             record.get('child_frame_id'))))
    planar = quality['planar'] if measured_body else packet.get('motion_model') == 'planar'
    pose_mask = _PLANAR_MASK if planar else _FULL
    twist, mask = None, pose_mask if pose is not None else _ZERO_MASK
    covariance = _DEFAULT_COVARIANCE
    if pose is None and isinstance(packet.get('twist'), (list, tuple)) and len(packet['twist']) == 6:
        mask = np.array([value is not None for value in packet['twist']])
        twist = _vector([0. if value is None else value for value in packet['twist']], (6,))
        units = [_scale(packet, 'linear_scale_mps')]*3 + [_scale(packet, 'angular_scale_radps')]*3
        twist *= units
        supplied = _optional_covariance(packet.get('twist_covariance'), units)
        if supplied is not None:
            # A zero marginal is conventionally unspecified in legacy inputs.
            covariance = supplied + np.diag(np.where(supplied.diagonal() > 0., 0., _DEFAULT_VARIANCE))
        if mount is not None:
            adjoint = _adjoint(mount)
            twist = adjoint @ twist
            covariance = adjoint @ covariance @ adjoint.T
            mask = ~((np.abs(adjoint)[:, ~mask] > 1e-10).any(axis=1))
        if not mask.any():
            twist = None
    reset = packet.get('reset') is True
    if pose is None and twist is None and not reset:
        raise ValueError('no usable external pose or twist')
    origin = (record.get('frame_id'), record.get('child_frame_id')) if pose is not None else ()
    model = ('planar' if planar else 'pose',) if pose is not None else ('twist',) if twist is not None else None
    if model == _PLANAR_POSE and not measured_body:
        # Form the chassis increment from its observed footprint coordinates.
        # Masking a 3-D screw after differencing would leak tilt/height into x and y.
        heading, _ = _heading(pose[:3, :3])
        pose[:3, :3] = _yaw_rotation(heading)
        pose[2, 3] = 0.
    if measured_body:
        model = _MEASURED_PLANAR if planar else _MEASURED_SPATIAL
        origin += (quality['segment_id'],)
    gravity = None
    observation = vendor.get('body_gravity')
    if isinstance(observation, dict):
        capture = observation.get('stamp_ns')
        frame = observation.get('frame_id')
        if (type(capture) is int and capture > 0 and isinstance(frame, str) and frame and
                abs(capture + offset - stamp) <= 50_000_000):
            try:
                up = _vector(observation.get('up'), (3,))
                norm = np.linalg.norm(up)
                bound = observation.get('variance_bound_rad2', 0.)
                if abs(norm-1.) < .01 and type(bound) in (float, int) and np.isfinite(bound) and bound >= 0.:
                    gravity = (frame, capture+offset, tuple(up/norm), float(bound))
            except (TypeError, ValueError, OverflowError):
                pass  # Invalid optional IMU data cannot interrupt chassis odometry.
    return stamp, Motion(pose, twist, mask, origin, reset, covariance, model,
                         process_covariance, _EYE4 if mount is None else mount,
                         body_angular_velocity, gravity)


def _continuous_chassis(left, right, interval_ns):
    if right.reset or left.model != right.model or left.origin != right.origin or not 0 < interval_ns <= _MAX_INTERVAL_NS:
        return False
    distance = np.linalg.norm(right.pose[:3, 3] - left.pose[:3, 3])
    cosine = (np.sum(left.pose[:3, :3] * right.pose[:3, :3]) - 1.) / 2.
    return within_measured_motion_bounds(distance, np.arccos(np.clip(cosine, -1., 1.)), interval_ns / 1e9)


def _origin_attitude(left, right, duration_ns):
    """Carry only measured attitude corroborated by body rates across origins."""
    if (duration_ns > _ATTITUDE_INTERVAL_NS or left.reset or right.reset or
            left.body_angular_velocity is None or right.body_angular_velocity is None or
            not all(left.origin) or not all(right.origin) or left.origin[1] != right.origin[1]):
        return None
    # A producer can rebase position while retaining its attitude reference.
    # Require numeric agreement with both endpoint rates before crossing it.
    change = np.eye(4)
    change[:3, :3] = left.pose[:3, :3].T @ right.pose[:3, :3]
    measured = se3_log(change)
    seconds = duration_ns / 1e9
    predicted = .5 * (left.body_angular_velocity + change[:3, :3] @ right.body_angular_velocity) * seconds
    # Allow endpoint-rate sampling error during a short reference transition.
    tolerance = np.deg2rad(2.) + .3 * np.linalg.norm(predicted)
    error = np.linalg.norm(measured[3:] - predicted)
    if not np.isfinite(error) or error > tolerance:
        return None
    return measured / seconds


def _angular_pose_profile(stamps, samples):
    """Raw body screws between physical rate knots, anchored at both measured poses."""
    left, right = samples[0], samples[-1]
    if (not left.mask.all() or not right.mask.all() or left.body_angular_velocity is None or
            any(not np.array_equal(sample.mask, _ANGULAR) for sample in samples[1:-1])):
        return {}
    rates = np.array([left.body_angular_velocity, *(sample.twist[3:] for sample in samples[1:-1])])
    if not np.isfinite(rates).all():
        return {}
    elapsed = np.array([stamp - stamps[0] for stamp in stamps])
    durations = np.diff(elapsed) / 1e9
    increments = np.zeros((len(durations), 6))
    increments[:, 3:] = rates * durations[:, None]
    integrated = [np.eye(3)]
    for rotation in se3_exp(increments)[:, :3, :3]:
        integrated.append(integrated[-1] @ rotation)

    delta = np.linalg.inv(left.pose) @ right.pose
    residual = np.eye(4)
    residual[:3, :3] = integrated[-1].T @ delta[:3, :3]
    fractions = (elapsed / elapsed[-1])[:, None]
    # Preserve the original body screw's translation at each physical knot.
    poses = left.pose @ se3_exp(fractions * se3_log(delta))
    correction = se3_exp(fractions * se3_log(residual))
    poses[:, :3, :3] = left.pose[:3, :3] @ np.array(integrated) @ correction[:, :3, :3]
    poses[0], poses[-1] = left.pose, right.pose
    velocities = se3_log(np.linalg.inv(poses[:-1]) @ poses[1:]) / durations[:, None]
    return {stamp: (stamp, pose.copy(), velocity.copy()) for stamp, pose, velocity in
            zip(stamps[:-1], poses[:-1], velocities)}


def _pose_endpoint_covariance(left, right):
    """Map the full interval growth into the measured end body axes once per endpoint pair."""
    start, end = left.process_covariance, right.process_covariance
    mount = right.body_from_sensor
    if (start is None or end is None or not all(left.origin) or
            not np.array_equal(left.body_from_sensor, mount)):
        return None
    with np.errstate(over='ignore', invalid='ignore'):
        growth = _positive_covariance(end - start)
        if growth is None:
            return None
        sensor = right.pose @ mount if mount is not None else right.pose
        transport = _rot_adjoint(sensor[:3, :3].T)
        if mount is not None and mount is not _EYE4:
            transport = _adjoint(mount) @ transport
        step = transport @ growth @ transport.T
    return .5 * step + .5 * step.T if np.isfinite(step).all() else None


def _pose_increment_covariance(left, right, velocity, elapsed_s, fraction, at_measured_end,
                               step_origin=None, endpoint_cov=None):
    """Map the growth in upstream odometry axes into the step's end body axes."""
    if endpoint_cov is None:
        endpoint_cov = _pose_endpoint_covariance(left, right)
        if endpoint_cov is None:
            return None
    with np.errstate(over='ignore', invalid='ignore'):
        step = endpoint_cov * fraction
        if not at_measured_end:
            # The accumulator describes error at the measured endpoint. Split
            # its growth in that tangent, then carry it back along the remaining
            # motion so later propagation cannot add the same lever arm twice.
            origin = left.pose if step_origin is None else step_origin
            body = origin @ se3_exp(velocity * elapsed_s)
            transport = _adjoint(_se3_rel(body, right.pose))
            step = transport @ step @ transport.T
    return .5 * step + .5 * step.T if np.isfinite(step).all() else None


@dataclass(frozen=True)
class _State:
    stamp: int
    transform: np.ndarray
    noise: np.ndarray
    sensitivity: np.ndarray
    learner: ExternalMotionLearner
    alignments: dict = field(default_factory=dict)
    visual: tuple | None = None
    training: tuple | None = None
    mask: np.ndarray | None = None
    twist: np.ndarray | None = None
    last_update: str | None = None
    motion_since_visual: bool = False
    motion_model: tuple | None = None
    planar_basis: np.ndarray | None = None
    visual_carry: tuple | None = None
    corroborated_attitude_since: int | None = None
    last_chassis: tuple | None = None
    chassis_break_ns: int | None = None

    @property
    def covariance(self):
        return self.noise + self.sensitivity @ self.learner.covariance @ self.sensitivity.T


class ExternalOdometry:
    """Replay raw samples in timestamp order and publish in one local body frame."""

    def __init__(self, *, learning=True, body_frame='body', solve_learning=None, publish_replay=None,
                 offline_prior=None):
        self.segment = 'rgbd_body_' + uuid.uuid4().hex[:12]
        self.body_frame = body_frame
        self.solve_learning = solve_learning
        self.publish_replay = publish_replay
        self.raw_motion = {}
        self.raw_vision = {}
        self._pose_profiles = {}
        self._pose_intervals = {}
        self._pose_endpoints = {}
        self._learned_steps = {}
        self.checkpoints = {}
        learner = ExternalMotionLearner(enabled=learning)
        if isinstance(offline_prior, dict) and 'external_scale' in offline_prior and 'external_bias' in offline_prior:
            learner.load_prior(offline_prior['external_scale'], offline_prior['external_bias'])
        self.base = _State(0, np.eye(4), np.eye(6), np.zeros((6, 12)), learner)
        self.current = self.base
        self._motion_times = []
        self._vision_times = []
        self._checkpoint_times = []
        self._output_stamp = 0
        self._output_pose = None
        self._tilt_reference = None
        self._slewing_output = False
        self._batch_changes = None

    @contextmanager
    def batch(self):
        """Rebuild once after staging a batch of observations."""
        changes = []
        self._batch_changes = changes
        try:
            yield
        finally:
            self._batch_changes = None
            if changes:
                self._rebuild(min(changes))

    def _changed(self, stamp):
        if self._batch_changes is None:
            self._rebuild(stamp)
        else:
            self._batch_changes.append(stamp)

    def motion(self, stamp, motion):
        prior = self.raw_motion.get(stamp)
        if stamp <= self.base.stamp or (prior is not None and prior.order_key() >= motion.order_key()):
            return False
        times = self._motion_times
        index = bisect_left(times, stamp)
        previous = times[index-1] if index else stamp-1
        if motion.pose is not None or index < len(times):
            # A pose can complete an interval across partial reports. Inserting
            # or replacing *any* endpoint can also break an existing bracket,
            # invalidating every interpolated checkpoint after its left pose.
            first = self._pose_start(times, index-1)
            if first is not None:
                previous = times[first]
        if index < len(times):
            # Any interior amendment can change the residual at every knot.
            self._pose_profiles = {bounds: profile for bounds, profile in self._pose_profiles.items()
                                   if not bounds[0] <= stamp <= bounds[1]}
        if prior is None:
            times.insert(index, stamp)
        self.raw_motion[stamp] = motion
        self._changed(previous+1)
        return True

    def vision(self, stamp, segment, body_pose, variance=None):
        prior = self.raw_vision.get(stamp)
        if stamp <= self.base.stamp or (prior is not None and
                (prior[0], prior[1].tobytes()) >= (segment, body_pose.tobytes())):
            return False
        if prior is None:
            insort(self._vision_times, stamp)
        self.raw_vision[stamp] = (segment, body_pose, variance)
        self._changed(stamp)
        return True

    def revise_vision(self, stamp, segment, body_pose, variance=None):
        """Replace or retract an owned projection after its dependencies change."""
        if stamp <= self.base.stamp:
            return False
        prior = self.raw_vision.get(stamp)
        if body_pose is None:
            if prior is None or prior[0] != segment:
                return False
            del self.raw_vision[stamp]
            idx = bisect_left(self._vision_times, stamp)
            if idx < len(self._vision_times) and self._vision_times[idx] == stamp:
                del self._vision_times[idx]
        else:
            if (prior is not None and prior[0] == segment and
                    np.array_equal(prior[1], body_pose) and np.array_equal(prior[2], variance)):
                return False
            if prior is None:
                insort(self._vision_times, stamp)
            self.raw_vision[stamp] = (segment, body_pose, variance)
        self._changed(stamp)
        return True

    def replay_learning(self, stamp):
        # The solve's former endpoint can have been withdrawn or frozen while
        # work was in flight. Resume at the first surviving mutable observation.
        begin = max(stamp, self.base.stamp+1)
        idx = bisect_left(self._vision_times, begin)
        if idx < len(self._vision_times):
            self._changed(self._vision_times[idx])

    def _pose_interval(self, t0, t1, left, right, end, overlap, knot=None):
        # A visual correction can replay these exact measured intervals many
        # times. A replacement at the same timestamp invalidates either end.
        key = (t0, t1, end, overlap)
        cached = self._pose_intervals.get(key)
        if cached is not None and cached[0] is left and cached[1] is right and cached[2] is knot:
            return cached[3], cached[4], cached[5]
        bounds = (t0, t1)
        endpoints = self._pose_endpoints.get(bounds)
        if endpoints is None or endpoints[0] is not left or endpoints[1] is not right:
            duration = t1 - t0
            velocity_full = se3_log(_se3_rel(left.pose, right.pose)) / (duration / 1e9)
            fixed_full = ((left.mask & right.mask)[3:].all() and
                          _origin_attitude(left, right, duration) is not None)
            endpoint_cov = _pose_endpoint_covariance(left, right)
            endpoints = self._pose_endpoints[bounds] = (
                left, right, velocity_full, fixed_full, endpoint_cov)
            if len(self._pose_endpoints) > max(_INTERVAL_CACHE_MAX, _MAX_EVENTS):
                del self._pose_endpoints[next(iter(self._pose_endpoints))]
        endpoint_cov = endpoints[4]
        if knot is None:
            start, origin = t0, left.pose
            velocity, fixed_attitude = endpoints[2], endpoints[3]
        else:
            start, origin, velocity = knot
            fixed_attitude = False
        if endpoint_cov is None:
            covariance = None
        else:
            covariance = _pose_increment_covariance(
                left, right, velocity, (end-start)/1e9,
                overlap/(t1-t0), end == t1, origin, endpoint_cov)
        self._pose_intervals[key] = (left, right, knot, velocity, covariance, fixed_attitude)
        if len(self._pose_intervals) > max(_INTERVAL_CACHE_MAX, _MAX_EVENTS):
            del self._pose_intervals[next(iter(self._pose_intervals))]
        return velocity, covariance, fixed_attitude

    def _pose_start(self, times, index):
        while index >= 0:
            candidate = self.raw_motion[times[index]]
            if candidate.pose is not None:
                return index
            if candidate.reset or candidate.twist is None or candidate.mask.all():
                break
            index -= 1
        return None

    def _pose_bracket(self, times, t0, t1):
        """Accepted pose endpoints around partial reports, without a reset."""
        first = self._pose_start(times, bisect_right(times, t0)-1)
        if first is None:
            return None
        last = bisect_left(times, t1)
        while last < len(times) and self.raw_motion[times[last]].pose is None:
            candidate = self.raw_motion[times[last]]
            if candidate.reset or candidate.twist is None or candidate.mask.all():
                return None
            last += 1
        if last >= len(times):
            return None
        begin, end = times[first], times[last]
        left, right = self.raw_motion[begin], self.raw_motion[end]
        if (begin >= end or end-begin > _MAX_INTERVAL_NS or right.reset or
                left.origin != right.origin or left.model != right.model or
                any(self.raw_motion[t].reset for t in times[first+1:last])):
            return None
        return begin, end, left, right

    def _intervals(self, times, begin, end):
        """Return ordered clipped raw intervals in the producer's body tangent."""
        first = max(0, bisect_right(times, begin) - 1)
        last = min(len(times)-1, bisect_left(times, end))
        raw_motion = self.raw_motion
        for i in range(first, last):
            t0 = times[i]
            t1 = times[i + 1]
            left, right = raw_motion[t0], raw_motion[t1]
            if right.reset or t1-t0 > _MAX_INTERVAL_NS:
                continue
            clipped_end = t1 if t1 < end else end
            overlap = clipped_end - (t0 if t0 > begin else begin)
            if overlap <= 0:
                continue
            if (left.pose is not None and right.pose is not None and
                    left.model == right.model and left.origin == right.origin):
                if left.model in _MEASURED_MODELS and not _continuous_chassis(left, right, t1 - t0):
                    continue
                velocity, increment_covariance, fixed_attitude = self._pose_interval(
                    t0, t1, left, right, clipped_end, overlap)
                mask = left.mask if left.mask is right.mask else (left.mask & right.mask)
                if mask is _FULL or mask.all():
                    yield (velocity, overlap/1e9, mask, left.covariance,
                           increment_covariance, 0., fixed_attitude)
                elif mask.any():
                    yield (np.where(mask, velocity, 0.), overlap/1e9, mask, left.covariance,
                           increment_covariance, 0., fixed_attitude)
                continue
            increment_covariance = None
            seconds_to_knot = 0.
            fixed_attitude = False
            bracket = (self._pose_bracket(times, t0, t1)
                       if left.pose is None or right.pose is None else None)
            if bracket is not None or (left.pose is not None and right.pose is not None):
                first_stamp, last_stamp, a, b = bracket or (t0, t1, left, right)
                if a.model == b.model and a.model in _MEASURED_MODELS and not _continuous_chassis(a, b, last_stamp-first_stamp):
                    continue
            if bracket is not None:
                p0, p1, pose_left, pose_right = bracket
                bounds = (p0, p1)
                if bounds not in self._pose_profiles:
                    stamps = times[bisect_left(times, p0):bisect_right(times, p1)]
                    self._pose_profiles[bounds] = _angular_pose_profile(
                        stamps, [raw_motion[t] for t in stamps])
                knot = self._pose_profiles[bounds].get(t0)
                # Map each shaped piece's covariance into the physical end
                # tangent before applying any learned scales or clipping.
                noise_end = t1 if knot is not None else clipped_end
                seconds_to_knot = (noise_end - clipped_end) / 1e9
                velocity, increment_covariance, _ = self._pose_interval(
                    p0, p1, pose_left, pose_right, noise_end, overlap, knot)
                mask = pose_left.mask & pose_right.mask
                covariance = pose_left.covariance
            elif left.model != right.model:
                # Only a pose with a measured rate and an angular-only report
                # can carry gyro through loss or recovery of translation.
                pose, partial = (left, right) if left.pose is not None else (right, left)
                if (pose.body_angular_velocity is None or partial.twist is None or
                        partial.mask[:3].any()):
                    continue
                if left.reset and t1-t0 > _ATTITUDE_INTERVAL_NS:
                    continue
                rate = left.twist[3:] if left.twist is not None else left.body_angular_velocity
                velocity = np.r_[np.zeros(3), rate]
                mask = _ANGULAR & left.mask & right.mask
                covariance = left.covariance
            elif left.origin != right.origin:
                velocity = _origin_attitude(left, right, t1-t0)
                if velocity is None:
                    continue
                mask = _ANGULAR & left.mask & right.mask
                fixed_attitude = mask[3:].all()
                covariance = left.covariance
            elif left.pose is not None and right.pose is not None:
                velocity, increment_covariance, fixed_attitude = self._pose_interval(
                    t0, t1, left, right, clipped_end, overlap)
                mask = left.mask & right.mask
                covariance = left.covariance
            elif left.twist is not None and right.twist is not None:
                mask = left.mask & right.mask
                velocity = np.where(mask, left.twist, 0.)
                covariance = left.covariance
            else:
                continue
            if mask.any():
                yield (velocity if mask is _FULL or mask.all() else np.where(mask, velocity, 0.),
                       overlap/1e9, mask, covariance,
                       increment_covariance, seconds_to_knot, fixed_attitude)

    def _learned_step(self, learner, velocity, dt, observed, fixed_attitude, measured_chassis):
        # Delayed visual measurements often replay the same measured motion.
        # Its increment, noise scaling and parameter sensitivity depend only on this step.
        param_bytes = b'' if (measured_chassis or not learner.enabled) else learner.parameters.tobytes()
        key = (param_bytes, velocity.tobytes(), dt, observed.tobytes(),
               fixed_attitude, measured_chassis, learner.enabled)
        step = self._learned_steps.get(key)
        if step is None:
            calibrated = observed
            if fixed_attitude:
                calibrated = observed.copy()
                calibrated[3:] = False
            if measured_chassis:
                calibrated = _ZERO_MASK
            twist = velocity.copy() if measured_chassis else learner.corrected_velocity(velocity, calibrated)
            if fixed_attitude:
                # Independently corroborated angular increments already measure
                # body motion. A visual fit cannot add angular drift to them.
                twist[3:] = velocity[3:]
            integrated = twist * dt
            delta = se3_exp(integrated)
            sensitivity_increment = None
            if learner.enabled:
                sensitivity_increment = (
                    se3_right_jacobian(integrated) @ learner.velocity_parameter_jacobian(velocity, calibrated) * dt)
            if measured_chassis or not learner.enabled:
                scales = observed.astype(float)
            elif calibrated is _FULL:
                scales = learner._exp_scale()
            else:
                scales = np.where(calibrated, learner._exp_scale(), 1.) * observed
            step = (twist, delta, _adjoint_inv(delta), sensitivity_increment, np.outer(scales, scales))
            self._learned_steps[key] = step
            if len(self._learned_steps) > max(_STEP_CACHE_MAX, _MAX_EVENTS * 4):
                del self._learned_steps[next(iter(self._learned_steps))]
        return step

    def _advance(self, state, stamp, motion_times):
        transform, noise, sensitivity = state.transform, state.noise, state.sensitivity
        motion = self.raw_motion.get(stamp)
        model = motion.model if motion is not None and motion.model is not None else state.motion_model
        if motion is not None and motion.pose is None:
            bracket = self._pose_bracket(motion_times, stamp, stamp)
            if bracket is not None:
                model = bracket[2].model
        plane = None
        if model == _PLANAR_POSE:
            plane = state.planar_basis if state.planar_basis is not None else transform[:3, :3]
        learner = state.learner
        if state.motion_model is not None and model != state.motion_model:
            noise, sensitivity = state.covariance, np.zeros((6, 12))
            learner = ExternalMotionLearner(enabled=learner.enabled)
        mask = None
        mask_owned = False
        twist = None
        corroborated_span = 0.
        measured_chassis = model in _MEASURED_MODELS
        pieces = self._intervals(motion_times, state.stamp, stamp)
        for velocity, dt, observed, covariance, increment, seconds_to_knot, fixed_attitude in pieces:
            twist, delta, adjoint, sensitivity_increment, noise_scale = self._learned_step(
                learner, velocity, dt, observed, fixed_attitude, measured_chassis)
            planar_step = plane is not None and not (observed[2] or observed[3] or observed[4])
            if planar_step:
                coords, projection, old_lift = _footprint(transform, plane)
                yaw = math.atan2(float(delta[1, 0]), float(delta[0, 0]))
                cy = math.cos(float(coords[2])); sy = math.sin(float(coords[2]))
                dx = float(delta[0, 3]); dy = float(delta[1, 3])
                sx = cy * dx - sy * dy
                sy_disp = sy * dx + cy * dy
                transform = _move_footprint(transform, plane, (sx, sy_disp, yaw))
                lift = _footprint_lift(transform, plane)
                # The displacement rotates with heading but is independent of tilt.
                step_jacobian = np.array(((1., 0., -sy_disp), (0., 1., sx), (0., 0., 1.)), dtype=float)
                adjoint = np.eye(6) + (lift @ step_jacobian - old_lift) @ projection
                to_body = _rot_adjoint(transform[:3, :3].T @ plane @ _yaw_rotation(coords[2] + yaw))
            else:
                transform = transform @ delta
            if fixed_attitude:
                corroborated_span += dt
            if increment is None:
                # Preserve the stream's variance-per-second propagation while
                # retaining its full spatial covariance and learned unit scale.
                process_noise = covariance * noise_scale * dt
            else:
                # The increment already covers dt. Apply the learned velocity
                # scales and retain the default uncertainty on unobserved axes.
                process_noise = increment * noise_scale
                if seconds_to_knot:
                    # Later propagation uses this calibrated screw. Transport
                    # the knot's share back to the current clip in its tangent.
                    transport = _adjoint(se3_exp(twist * seconds_to_knot))
                    process_noise = transport @ process_noise @ transport.T
            if observed is not _FULL and not observed.all():
                process_noise = process_noise + np.diag(np.where(observed, 0., .25 * dt))
            if planar_step:
                process_noise = to_body @ process_noise @ to_body.T
                if sensitivity_increment is not None:
                    sensitivity_increment = to_body @ sensitivity_increment
            noise = adjoint @ noise @ adjoint.T + process_noise
            if learner.enabled:
                sensitivity = adjoint @ sensitivity + sensitivity_increment
            if mask is None:
                mask = observed
            else:
                if not mask_owned:
                    mask = mask.copy()
                    mask_owned = True
                mask |= observed
        attitude_since = state.corroborated_attitude_since
        if stamp > state.stamp:
            if abs(corroborated_span - (stamp-state.stamp)/1e9) > 1e-9:
                attitude_since = None
            elif attitude_since is None:
                attitude_since = state.stamp
        last_chassis, chassis_break = state.last_chassis, state.chassis_break_ns
        if motion is not None and motion.model in _MEASURED_MODELS:
            if last_chassis is not None and not _continuous_chassis(last_chassis[1], motion, stamp-last_chassis[0]):
                chassis_break = stamp
            last_chassis = (stamp, motion)
        interval_update = mask is not None and bool(mask.any())
        return _State(
            stamp=stamp, transform=transform, noise=noise, sensitivity=sensitivity,
            learner=learner, alignments=state.alignments, visual=state.visual,
            training=state.training, mask=mask if interval_update else state.mask,
            twist=twist, last_update='external' if interval_update else None,
            motion_since_visual=state.motion_since_visual or interval_update,
            motion_model=model, planar_basis=plane, visual_carry=state.visual_carry,
            corroborated_attitude_since=attitude_since, last_chassis=last_chassis,
            chassis_break_ns=chassis_break,
        )

    def _fresh_gravity_at(self, stamp, motion_times):
        idx = bisect_right(motion_times, stamp) - 1
        while idx >= 0:
            t = motion_times[idx]
            if stamp - t > _GRAVITY_BRIDGE_NS:
                return None
            motion = self.raw_motion[t]
            if motion.reset:
                return None
            if motion.body_gravity is not None:
                frame, capture, up, bound = motion.body_gravity
                if frame == self.body_frame and abs(t - capture) <= 50_000_000:
                    return np.asarray(up, dtype=float), bound
                return None
            idx -= 1
        return None

    def _imu_roll_pitch_inconsistent(self, state, target, observed, same_segment, motion_times):
        """Gate visual roll/pitch when fresh IMU gyro or gravity strongly disagrees."""
        # 1. Compare visual relative rotation against gyro-integrated attitude.
        if same_segment and state.visual is not None and state.stamp > state.visual[0]:
            t_prev, t_curr = state.visual[0], state.stamp
            start_idx = max(0, bisect_right(motion_times, t_prev) - 1)
            end_idx = bisect_right(motion_times, t_curr)
            if end_idx < len(motion_times):
                end_idx += 1
            if end_idx - start_idx >= 2 and abs(motion_times[start_idx] - t_prev) <= _ATTITUDE_INTERVAL_NS:
                r_gyro = np.eye(3)
                covered = 0
                ok = True
                for i in range(start_idx, end_idx - 1):
                    t0, t1 = motion_times[i], motion_times[i + 1]
                    if t1 <= t_prev:
                        continue
                    if t0 >= t_curr:
                        break
                    if t1 - t0 > _ATTITUDE_INTERVAL_NS:
                        ok = False
                        break
                    m0, m1 = self.raw_motion[t0], self.raw_motion[t1]
                    if m0.reset or m1.reset:
                        ok = False
                        break
                    w0 = (m0.body_angular_velocity if m0.body_angular_velocity is not None
                          else (m0.twist[3:] if m0.twist is not None and m0.mask[3:].all() else None))
                    w1 = (m1.body_angular_velocity if m1.body_angular_velocity is not None
                          else (m1.twist[3:] if m1.twist is not None and m1.mask[3:].all() else None))
                    if w0 is None or w1 is None:
                        ok = False
                        break
                    c0 = t_prev if t0 < t_prev else t0
                    c1 = t_curr if t1 > t_curr else t1
                    dt = (c1 - c0) * 1e-9
                    covered += c1 - c0
                    r_gyro = r_gyro @ _so3_exp(
                        .5 * (float(w0[0]) + float(w1[0])) * dt,
                        .5 * (float(w0[1]) + float(w1[1])) * dt,
                        .5 * (float(w0[2]) + float(w1[2])) * dt,
                    )
                if ok and covered >= (t_curr - t_prev) - _ATTITUDE_INTERVAL_NS and covered > 0:
                    r_vis_rel = state.visual[2][:3, :3].T @ observed[:3, :3]
                    ex, ey, _ = _so3_log(r_gyro.T @ r_vis_rel)
                    rp_err = math.hypot(ex, ey)
                    gx, gy, gz = _so3_log(r_gyro)
                    gyro_angle = math.sqrt(gx * gx + gy * gy + gz * gz)
                    if rp_err > _IMU_RP_TOLERANCE_RAD + _IMU_GYRO_SCALE_TOL * gyro_angle:
                        return True
        # 2. Compare visual tilt against fresh IMU gravity vector.
        grav_now = self._fresh_gravity_at(state.stamp, motion_times)
        if grav_now is not None:
            up_now, bound_now = grav_now
            if same_segment and state.visual is not None:
                grav_prev = self._fresh_gravity_at(state.visual[0], motion_times)
                if grav_prev is not None:
                    up_prev, bound_prev = grav_prev
                    r_vis_rel = state.visual[2][:3, :3].T @ observed[:3, :3]
                    up_vis = r_vis_rel.T @ up_prev
                    dot = min(1., max(-1., float(up_vis @ up_now)))
                    grav_err = math.acos(dot)
                    tol = max(_IMU_RP_TOLERANCE_RAD, 3.0 * math.sqrt(bound_now + bound_prev))
                    if grav_err > tol:
                        return True
            world_up = state.planar_basis[:, 2] if state.planar_basis is not None else np.array((0., 0., 1.))
            pred_dot = min(1., max(-1., float((state.transform[:3, :3] @ up_now) @ world_up)))
            vis_dot = min(1., max(-1., float((target[:3, :3] @ up_now) @ world_up)))
            pred_err = math.acos(pred_dot)
            vis_err = math.acos(vis_dot)
            tol = max(_IMU_RP_TOLERANCE_RAD, 3.0 * math.sqrt(bound_now))
            if pred_err < _IMU_RP_TOLERANCE_RAD and vis_err > tol and vis_err > pred_err + math.radians(1.0):
                return True
        return False

    def _correct(self, state, segment, observed, variance, motion_times):
        variance = _DEFAULT_VARIANCE if variance is None else variance
        visual = (state.stamp, segment, observed, variance)
        same_segment = state.visual is not None and state.visual[1] == segment
        alignment = state.alignments.get(segment)
        # A measured chassis interval already supplies the body displacement.
        # Align this visual observation to it so vision can take over from
        # this pose if the next chassis measurement is missing.
        chassis_interval = (state.motion_model in _MEASURED_MODELS and
                            state.last_update == 'external' and state.mask[[0, 1, 5]].all())
        if alignment is None or chassis_interval:
            seeded = state.mask is None
            transform = observed if seeded else state.transform
            alignments = dict(state.alignments, **{segment: transform @ _se3_inv(observed)})
            if len(alignments) > 8:
                del alignments[next(iter(alignments))]
            # The first visual seed may choose a rotated world gauge. Its initial body axes define the local plane.
            plane = observed[:3, :3] if seeded and state.planar_basis is not None else state.planar_basis
            return replace(state, transform=transform, alignments=alignments, planar_basis=plane,
                           visual=visual, training=visual, mask=_FULL if seeded else state.mask,
                           noise=np.diag(variance) if seeded else state.noise,
                           last_update='vision' if seeded else state.last_update,
                           visual_carry=(np.zeros((6, 6)), np.zeros((6, 12))) if seeded else
                                        (state.noise + np.diag(variance), state.sensitivity),
                           motion_since_visual=False)
        if same_segment and not state.motion_since_visual:
            # The new native pose supplies the motion AND the measurement.
            # Updating a prior propagated with it as if independent would count
            # that evidence twice. Carry the fixed alignment uncertainty and
            # replace the previous native measurement's noise with the new one.
            delta = _se3_rel(state.visual[2], observed)
            adjoint = _adjoint(_se3_inv(delta))
            carry_noise, carry_sensitivity = state.visual_carry
            carry_noise = adjoint @ carry_noise @ adjoint.T
            carry_sensitivity = adjoint @ carry_sensitivity
            return replace(state, transform=state.transform @ delta,
                           noise=carry_noise + np.diag(variance), sensitivity=carry_sensitivity,
                           visual=visual, training=visual, mask=_FULL, last_update='vision',
                           visual_carry=(carry_noise, carry_sensitivity))
        target = alignment @ observed
        gate_rp = self._imu_roll_pitch_inconsistent(state, target, observed, same_segment, motion_times)
        if state.planar_basis is not None:
            transform, noise, sensitivity, carry_noise = _planar_visual_update(
                state, target, variance, gate_roll_pitch=gate_rp)
        else:
            transform, noise, sensitivity, carry_noise = self._spatial_visual_update(
                state, target, variance, same_segment, gate_roll_pitch=gate_rp)
        learner = state.learner
        training = visual
        previous = state.training[0]
        if learner.enabled and same_segment and state.stamp-previous >= 100_000_000:
            intervals = [(velocity, dt, observed, fixed_attitude)
                         for velocity, dt, observed, _, _, _, fixed_attitude
                         in self._intervals(motion_times, previous, state.stamp)]
            if intervals and abs(sum(x[1] for x in intervals)-(state.stamp-previous)/1e9) < 1e-6:
                learner = learner.checkpoint()
                delta = _se3_rel(state.training[2], observed)
                transport = _adjoint(_se3_inv(delta))
                end_variance = variance
                if state.planar_basis is not None:
                    # Compare vision with the same horizontal motion used in propagation.
                    # Keep the actual tilt change for the learner's missing-axis check.
                    previous_body = alignment @ state.training[2]
                    heading, _ = _heading(state.planar_basis.T @ previous_body[:3, :3])
                    level = np.eye(4)
                    level[:3, :3] = (_yaw_rotation(heading).T @ state.planar_basis.T
                                      @ previous_body[:3, :3])
                    delta = level @ delta @ level.T
                    axes = _adjoint(level)
                    transport = axes @ transport
                    end_variance = np.square(axes) @ variance
                start_variance = np.square(transport) @ state.training[3]
                # Endpoint errors share visual history. With unknown cross-
                # correlation, the sum of sigmas bounds each relative error;
                # a weak endpoint must not become a precise training target.
                sigma = np.sqrt(start_variance) + np.sqrt(end_variance)
                learner.add(previous, state.stamp, intervals, delta, noise=sigma,
                            solve=self.solve_learning)
        elif learner.enabled and same_segment:
            training = state.training
        return _State(
            stamp=state.stamp, transform=transform, noise=noise, sensitivity=sensitivity,
            learner=learner, alignments=state.alignments, visual=visual, training=training,
            mask=_FULL, twist=state.twist, last_update='vision', motion_since_visual=False,
            motion_model=state.motion_model, planar_basis=state.planar_basis,
            visual_carry=(carry_noise, sensitivity),
            corroborated_attitude_since=state.corroborated_attitude_since,
            last_chassis=state.last_chassis, chassis_break_ns=state.chassis_break_ns,
        )

    @staticmethod
    def _spatial_visual_update(state, target, variance, same_segment, gate_roll_pitch=False):
        predicted = state.transform
        residual = se3_log(_se3_rel(predicted, target))
        s = state.sensitivity
        if state.learner.enabled:
            diag = state.noise.diagonal() + np.sum((s @ state.learner.covariance) * s, axis=1)
        else:
            diag = state.noise.diagonal()
        gain = np.clip(diag / (diag + variance), 0., .8)
        if (same_segment and state.corroborated_attitude_since is not None and
                state.visual[0] >= state.corroborated_attitude_since):
            # The independent pose and gyro cover the whole visual interval.
            # Use the visual position, without interpreting its tilt as
            # angular motion or coupling that tilt into the translation residual.
            gain[3:] = 0.
            residual[:3] = predicted[:3, :3].T @ (target[:3, 3] - predicted[:3, 3])
        elif gate_roll_pitch:
            # Visual roll/pitch disagrees with fresh IMU attitude. Retain visual
            # position and yaw without coupling drifted tilt into translation.
            gain[3] = 0.
            gain[4] = 0.
            residual[3] = 0.
            residual[4] = 0.
            residual[:3] = predicted[:3, :3].T @ (target[:3, 3] - predicted[:3, 3])
        correction = gain * residual
        applied = np.clip(correction, -.05, .05)
        increment = se3_exp(applied)
        transform = predicted @ increment
        d = 1. - gain
        d_noise = (d[:, None] * state.noise) * d
        noise = d_noise.copy()
        idx6 = np.arange(6)
        noise[idx6, idx6] += gain * gain * variance
        reframe = _rot_adjoint(increment[:3, :3].T)
        noise = reframe @ noise @ reframe.T
        sensitivity = reframe @ (d[:, None] * state.sensitivity)
        # For a following visual-only interval, posterior-minus-current-visual
        # contains (I-K) of both prior and visual error, not K of visual error.
        d_carry = d_noise.copy()
        d_carry[idx6, idx6] += d * d * variance
        carry_noise = reframe @ d_carry @ reframe.T
        if np.any(correction != applied):
            # A finite SE(3) log's linear part is not a pose-origin offset.
            # Keep the actual unresolved mean error in the bounded body axes.
            nominal = predicted @ se3_exp(correction)
            unapplied = _rot_adjoint(transform[:3, :3].T) @ _world_pose_offset(transform, nominal)
            outer_unapplied = np.outer(unapplied, unapplied)
            noise = noise + outer_unapplied
            carry_noise = carry_noise + outer_unapplied
        return transform, noise, sensitivity, carry_noise

    def _rebuild(self, begin):
        times = self._motion_times
        ckpt_times = self._checkpoint_times
        before_idx = bisect_left(ckpt_times, begin) - 1
        before = ckpt_times[before_idx] if before_idx >= 0 else self.base.stamp
        state = self.checkpoints.get(before, self.base)
        # Retractions can remove an event timestamp entirely. Its old checkpoint
        # must not survive the replay or remain eligible for later publication.
        truncate_idx = before_idx + 1
        if truncate_idx < len(ckpt_times):
            for stale_stamp in ckpt_times[truncate_idx:]:
                del self.checkpoints[stale_stamp]
            del ckpt_times[truncate_idx:]
        m_tail = times[bisect_right(times, before):]
        v_tail = self._vision_times[bisect_right(self._vision_times, before):]
        if not v_tail:
            events = m_tail
        elif not m_tail:
            events = v_tail
        else:
            events = sorted(set(m_tail) | set(v_tail))
        frontier = self.current.stamp
        publish = self.publish_replay if (begin <= frontier == self._output_stamp and
                                         len(self.checkpoints) + len(events) < _MAX_EVENTS) else None
        for stamp in events:
            state = self._advance(state, stamp, times)
            if stamp in self.raw_vision:
                state = self._correct(state, *self.raw_vision[stamp], times)
            self.checkpoints[stamp] = state
            ckpt_times.append(stamp)
            # All raw measurements are staged. A completed forward checkpoint
            # already includes the rewind and needs no separate propagation.
            if publish is not None and frontier < stamp < events[-1] and publish(state):
                publish = None
        self.current = state
        time_index = bisect_right(ckpt_times, state.stamp-_HISTORY_NS)-1
        cut = ckpt_times[time_index] if time_index >= 0 else self.base.stamp
        if cut > self.base.stamp:
            # A partial checkpoint inside an open or completed pose interval
            # can still change when a later in-window endpoint is amended.
            first = self._pose_start(times, bisect_right(times, cut)-1)
            if first is not None and cut-times[first] <= _MAX_INTERVAL_NS:
                cut = times[first]
        if len(ckpt_times) >= _MAX_EVENTS:
            capacity_cut = ckpt_times[-_MAX_EVENTS]
            if capacity_cut > cut:
                # If the event cap forces a completed bracket out, freeze at
                # its closing measurement, never at a synthetic checkpoint.
                bracket = self._pose_bracket(times, capacity_cut, capacity_cut)
                cut = bracket[1] if bracket is not None else capacity_cut
        if cut > self.base.stamp:
            self._pose_profiles = {bounds: profile for bounds, profile in self._pose_profiles.items()
                                   if bounds[1] > cut}
            self.base = self.checkpoints[cut]
            pred_idx = bisect_right(times, cut) - 1
            if pred_idx > 0:
                for old_stamp in times[:pred_idx]:
                    del self.raw_motion[old_stamp]
                del times[:pred_idx]
            v_cut = bisect_right(self._vision_times, cut)
            if v_cut > 0:
                for old_stamp in self._vision_times[:v_cut]:
                    del self.raw_vision[old_stamp]
                del self._vision_times[:v_cut]
            # The closing measurement may be the newest publishable state.
            c_cut = bisect_left(ckpt_times, cut)
            if c_cut > 0:
                for old_stamp in ckpt_times[:c_cut]:
                    del self.checkpoints[old_stamp]
                del ckpt_times[:c_cut]

    def pending_output_states(self, earliest_stamp):
        """Find new measurement checkpoints that can still be published."""
        start = bisect_right(self._checkpoint_times, max(self._output_stamp, earliest_stamp - 1))
        return [self.checkpoints[stamp] for stamp in self._checkpoint_times[start:]
                if self.checkpoints[stamp].last_update is not None]

    def _publication_pose(self, state):
        pose = state.transform
        previous = self.checkpoints.get(self._output_stamp)
        interval = state.stamp - self._output_stamp
        if (state.motion_model is None or previous is None or
                self._output_pose is previous.transform or interval > _MAX_INTERVAL_NS):
            return pose
        dt = interval / 1e9

        # A late observation is allowed to revise internal history. Preserve
        # the interval measured since that revised stamp and release only the
        # resulting correction to the already published pose gradually.
        advanced = self._output_pose @ _se3_rel(previous.transform, pose)
        measured_disp = advanced[:3, 3] - self._output_pose[:3, 3]
        measured_norm = math.sqrt(float(measured_disp @ measured_disp))
        published_disp = pose[:3, 3] - self._output_pose[:3, 3]
        reverses_step = (measured_norm >= _LATE_STEP_MIN_M and
                         float(published_disp @ measured_disp) < 0.)
        change = _world_pose_offset(self._output_pose, pose)
        if (not self._slewing_output and not reverses_step and
                within_measured_motion_bounds(
                    math.sqrt(float(change[:3] @ change[:3])),
                    math.sqrt(float(change[3:] @ change[3:])), dt)):
            return pose
        correction = se3_log(_se3_rel(advanced, pose))
        # Use measurement time so a burst of publications cannot accelerate
        # correction. Cap each step even after a sparse sampling interval, and
        # prevent an opposing historical slew from reversing a fresh step.
        step = min(.05, .5*dt)
        size = max(math.sqrt(float(correction[:3] @ correction[:3])),
                   math.sqrt(float(correction[3:] @ correction[3:])))
        if measured_norm >= _LATE_STEP_MIN_M and size > 0.:
            corr_world = pose[:3, 3] - advanced[:3, 3]
            opposing = -float(corr_world @ measured_disp) / measured_norm
            max_opposing = .5 * measured_norm
            if opposing > max_opposing:
                step = min(step, max_opposing * size / opposing)
        return advanced @ se3_exp(correction * (step/size)) if size > step else pose

    def segment_id(self, state):
        return self.segment if state.chassis_break_ns is None else f'{self.segment}_{state.chassis_break_ns}'

    def _output_gravity(self, state, rotation, angular_covariance):
        # A predicted direction is useful for continuity but is never a new IMU observation.
        motion = self.raw_motion.get(state.stamp)
        if motion is None and state.motion_model == _PLANAR_POSE:
            idx = bisect_right(self._motion_times, state.stamp) - 1
            motion = self.raw_motion.get(self._motion_times[idx]) if idx >= 0 else None
        if state.motion_model != _PLANAR_POSE or motion is None or motion.reset:
            self._tilt_reference = None
            return None
        context = (motion.origin, self.segment_id(state), state.visual[1] if state.visual else None)
        if motion.body_gravity is not None:
            frame, capture, up, bound = motion.body_gravity
            if frame == self.body_frame and abs(state.stamp-capture) <= 50_000_000:
                sigma = np.sqrt(max(0., np.linalg.eigvalsh(angular_covariance)[-1]))
                imu_sigma = np.sqrt(max(bound, max(_DEFAULT_VARIANCE[3:])))
                self._tilt_reference = (state.stamp, context, rotation @ up, sigma + imu_sigma)
                return capture, up, bound
            self._tilt_reference = None
            return None
        if self._tilt_reference is None:
            return None
        start, source, world_up, start_sigma = self._tilt_reference
        if source != context or not 0 < state.stamp-start <= _GRAVITY_BRIDGE_NS:
            self._tilt_reference = None
            return None
        lo = bisect_right(self._motion_times, start)
        hi = bisect_right(self._motion_times, state.stamp)
        if any(m.reset or m.origin != motion.origin or m.model != _PLANAR_POSE
               for m in (self.raw_motion[t] for t in self._motion_times[lo:hi])):
            self._tilt_reference = None
            return None
        # Unknown cross-time correlation: bound the relative error by the sum of endpoint sigmas.
        sigma = np.sqrt(max(0., np.linalg.eigvalsh(angular_covariance)[-1]))
        return None, rotation.T @ world_up, (start_sigma + sigma)**2

    def output(self, state=None):
        if state is None:
            state = self.current
        if state.last_update is None or state.stamp <= self._output_stamp:
            return None
        pose = self._publication_pose(state)
        self._output_stamp, self._output_pose = state.stamp, pose
        self._slewing_output = pose is not state.transform
        frame_rotation = _rot_adjoint(state.transform[:3, :3])
        covariance = frame_rotation @ state.covariance @ frame_rotation.T
        if self._slewing_output:
            unapplied = _world_pose_offset(pose, state.transform)
            covariance += np.outer(unapplied, unapplied)
        rotation = pose[:3, :3]
        gravity = self._output_gravity(state, rotation, covariance[3:, 3:])
        if gravity is not None:
            capture, up, variance_bound = gravity
            # Preserve the projected forward heading, independent of IMU yaw.
            level = np.hypot(up[1], up[2])
            horizontal = np.hypot(*rotation[:2, 0])
            if level > 1e-6 and horizontal > 1e-6:
                forward = rotation[:, 0]
                heading = math.atan2(float(forward[1]), float(forward[0]))
                ly = up[2]/level; lz = -up[1]/level
                lateral = (0., ly, lz)
                fwd_g = (ly * up[2] - lz * up[1], lz * up[0], -ly * up[0])
                rotation = _yaw_rotation(heading) @ np.array((fwd_g, lateral, up), dtype=float)
                # Retain translation and heading uncertainty in fixed-world axes.
                # Retain the prior angular bound when the IMU has no covariance.
                jac = np.eye(6)
                jac[3:, 3:] = 0.
                jac[5, 3:] = [-forward[0]*forward[2]/horizontal**2,
                              -forward[1]*forward[2]/horizontal**2, 1.]
                if variance_bound > 0. and capture == state.stamp:
                    # At fixed heading only roll has a sec(pitch) sensitivity.
                    pitch_var = variance_bound
                    roll_var = variance_bound / level**2
                else:
                    # Without a bound at this exact epoch, retain the prior estimate.
                    prior_var = np.linalg.eigvalsh(covariance[3:, 3:])[-1]
                    roll_var = pitch_var = max(prior_var, max(_DEFAULT_VARIANCE[3:]), variance_bound / level**2)
                covariance = jac @ covariance @ jac.T
                # Roll uncertainty rotates about the body forward axis; pitch
                # about the horizontal lateral axis of the retained heading.
                tilt_axes = np.column_stack((rotation[:, 0], [-np.sin(heading), np.cos(heading), 0.]))
                covariance[3:, 3:] += (tilt_axes * [roll_var, pitch_var]) @ tilt_axes.T
            else:
                gravity = None
                self._tilt_reference = None
        segment = self.segment_id(state)
        fused = dict(position=pose[:3, 3].tolist(), quaternion=quaternion(rotation),
                     frame_id=segment+'_odom', child_frame_id=self.body_frame,
                     covariance=covariance.ravel().tolist())
        twist = ([float(value) if observed else None for value, observed in zip(state.twist, state.mask)]
                 if state.twist is not None and state.last_update == 'external' else [None]*6)
        return dict(schema='motus.odom/1', frame='body', stamp_ms=state.stamp//1_000_000, pose=fused,
                    twist=twist, units=dict(length='m', linear='m/s', angular='rad/s'),
                    vendor=dict(source='rgbd_external_fusion', pose_reference='body', reason=None,
                                motus_slam=dict(status='tracking', stamp_source='measurement', stamp_ns=state.stamp,
                                                segment_id=segment, pose_source='external_fusion',
                                                pose_reference='body'),
                                external_fusion=dict(update=state.last_update, observed=state.mask.tolist(),
                                                     learning=state.learner.info(),
                                                     **({'body_gravity_stamp_ns': gravity[0]}
                                                        if gravity and gravity[0] is not None else {}))))
