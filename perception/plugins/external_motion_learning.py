"""Calibrate body-frame external odometry increments against native visual motion."""
from collections import deque
from copy import copy
import hashlib
import math
import struct
from time import perf_counter_ns

import numpy as np


_PARAMETER_SCALE = np.array([.25] * 6 + [.20] * 3 + [.35] * 3)
_MEASUREMENT_NOISE = np.array([.025] * 3 + [.05] * 3)
_WINDOW_NS, _SOLVE_INTERVAL_NS = 10_000_000_000, 500_000_000
_MAX_INTERVALS, _HUBER = 64, 2.5


def _skew(v):
    result = np.zeros(v.shape[:-1] + (3, 3), dtype=v.dtype)
    result[..., 0, 1], result[..., 1, 0] = -v[..., 2], v[..., 2]
    result[..., 0, 2], result[..., 2, 0] = v[..., 1], -v[..., 1]
    result[..., 1, 2], result[..., 2, 1] = -v[..., 0], v[..., 0]
    return result


def se3_exp(increment):
    """Body displacement from a twist integral in [linear, angular] order."""
    vector = np.asarray(increment, dtype=float)
    if vector.ndim == 1:
        vx = float(vector[0]); vy = float(vector[1]); vz = float(vector[2])
        wx = float(vector[3]); wy = float(vector[4]); wz = float(vector[5])
        squared = wx * wx + wy * wy + wz * wz
        angle = math.sqrt(squared)
        if angle < 1e-3:
            sin_ratio = 1. - squared / 6. + squared * squared / 120.
            cos_ratio = .5 - squared / 24. + squared * squared / 720.
            jacobian_ratio = 1. / 6. - squared / 120.
        else:
            sine = math.sin(angle)
            sin_ratio = sine / angle
            half_sin = math.sin(.5 * angle) / angle
            cos_ratio = 2. * half_sin * half_sin
            jacobian_ratio = (angle - sine) / (angle * squared)
        # w x v and w x (w x v)
        cx = wy * vz - wz * vy
        cy = wz * vx - wx * vz
        cz = wx * vy - wy * vx
        ccx = wy * cz - wz * cy
        ccy = wz * cx - wx * cz
        ccz = wx * cy - wy * cx
        # R = I + sin_ratio * [w]x + cos_ratio * [w]x^2
        xx = wx * wx; yy = wy * wy; zz = wz * wz
        xy = wx * wy; xz = wx * wz; yz = wy * wz
        return np.array((
            (1. - cos_ratio * (yy + zz), cos_ratio * xy - sin_ratio * wz, cos_ratio * xz + sin_ratio * wy,
             vx + cos_ratio * cx + jacobian_ratio * ccx),
            (cos_ratio * xy + sin_ratio * wz, 1. - cos_ratio * (xx + zz), cos_ratio * yz - sin_ratio * wx,
             vy + cos_ratio * cy + jacobian_ratio * ccy),
            (cos_ratio * xz - sin_ratio * wy, cos_ratio * yz + sin_ratio * wx, 1. - cos_ratio * (xx + yy),
             vz + cos_ratio * cz + jacobian_ratio * ccz),
            (0., 0., 0., 1.),
        ), dtype=float)

    v, w = vector[..., :3], vector[..., 3:]
    squared = np.einsum('...i,...i->...', w, w)
    angle = np.sqrt(squared)
    small = angle < 1e-3
    safe = np.where(small, 1., angle)
    safe_sq = safe * safe
    sin_safe = np.sin(safe)
    sin_ratio = np.where(small, 1. - squared / 6. + squared * squared / 120., sin_safe / safe)
    cos_ratio = np.where(small, .5 - squared / 24. + squared * squared / 720., (1. - np.cos(safe)) / safe_sq)
    jacobian_ratio = np.where(small, 1. / 6. - squared / 120., (safe - sin_safe) / (safe * safe_sq))
    skew = _skew(w)
    second = skew @ skew
    result = np.zeros(w.shape[:-1] + (4, 4), dtype=float)
    result[..., 0, 0] = result[..., 1, 1] = result[..., 2, 2] = result[..., 3, 3] = 1.
    result[..., :3, :3] += sin_ratio[..., None, None] * skew + cos_ratio[..., None, None] * second
    first_cross = (skew @ v[..., None])[..., 0]
    result[..., :3, 3] = (v + cos_ratio[..., None] * first_cross +
                          jacobian_ratio[..., None] * (skew @ first_cross[..., None])[..., 0])
    return result


def _so3_exp_and_left_jacobian(w):
    """Batched SO(3) exponential R and SE(3) translation Jacobian V(w)."""
    squared = np.einsum('...i,...i->...', w, w)
    angle = np.sqrt(squared)
    small = angle < 1e-3
    safe = np.where(small, 1., angle)
    safe_sq = safe * safe
    sin_safe = np.sin(safe)
    sin_ratio = np.where(small, 1. - squared / 6. + squared * squared / 120., sin_safe / safe)
    cos_ratio = np.where(small, .5 - squared / 24. + squared * squared / 720., (1. - np.cos(safe)) / safe_sq)
    jacobian_ratio = np.where(small, 1. / 6. - squared / 120., (safe - sin_safe) / (safe * safe_sq))
    skew = _skew(w)
    second = skew @ skew
    rot = sin_ratio[..., None, None] * skew + cos_ratio[..., None, None] * second
    rot[..., 0, 0] += 1.
    rot[..., 1, 1] += 1.
    rot[..., 2, 2] += 1.
    left_jac = cos_ratio[..., None, None] * skew + jacobian_ratio[..., None, None] * second
    left_jac[..., 0, 0] += 1.
    left_jac[..., 1, 1] += 1.
    left_jac[..., 2, 2] += 1.
    return rot, left_jac


def _so3_exp_batch(w):
    squared = np.einsum('...i,...i->...', w, w)
    angle = np.sqrt(squared)
    small = angle < 1e-3
    safe = np.where(small, 1., angle)
    safe_sq = safe * safe
    sin_ratio = np.where(small, 1. - squared / 6. + squared * squared / 120., np.sin(safe) / safe)
    cos_ratio = np.where(small, .5 - squared / 24. + squared * squared / 720., (1. - np.cos(safe)) / safe_sq)
    skew = _skew(w)
    rot = sin_ratio[..., None, None] * skew + cos_ratio[..., None, None] * (skew @ skew)
    rot[..., 0, 0] += 1.
    rot[..., 1, 1] += 1.
    rot[..., 2, 2] += 1.
    return rot


def _so3_log_batch(rotation):
    axis = np.empty(rotation.shape[:-1], dtype=float)
    axis[..., 0] = .5 * (rotation[..., 2, 1] - rotation[..., 1, 2])
    axis[..., 1] = .5 * (rotation[..., 0, 2] - rotation[..., 2, 0])
    axis[..., 2] = .5 * (rotation[..., 1, 0] - rotation[..., 0, 1])
    sine = np.linalg.norm(axis, axis=-1)
    cosine = (rotation[..., 0, 0] + rotation[..., 1, 1] + rotation[..., 2, 2] - 1.) * .5
    angle = np.arctan2(sine, cosine)
    safe_sine = np.where(sine < 1e-9, 1., sine)
    w = axis * np.where(angle < 1e-6, 1. + angle * angle / 6., angle / safe_sine)[..., None]
    near_pi = angle > np.pi - 1e-5
    if np.any(near_pi):
        singular = rotation[near_pi]
        _, vectors = np.linalg.eigh((singular + np.swapaxes(singular, -1, -2)) * .5)
        direction = vectors[..., -1]
        sign = np.where(np.sum(direction * axis[near_pi], axis=-1) < 0., -1., 1.)
        w[near_pi] = direction * (angle[near_pi] * sign)[..., None]
    return w


def _so3_inv_left_jacobian_batch(w):
    squared = np.einsum('...i,...i->...', w, w)
    angle = np.sqrt(squared)
    small = angle < 1e-3
    safe_angle = np.where(small, 1., angle)
    ratio = np.where(small, 1. / 12. + squared / 720.,
                     (1. - .5 * safe_angle / np.tan(.5 * safe_angle)) / (safe_angle * safe_angle))
    skew = _skew(w)
    inv_jac = -.5 * skew + ratio[..., None, None] * (skew @ skew)
    inv_jac[..., 0, 0] += 1.
    inv_jac[..., 1, 1] += 1.
    inv_jac[..., 2, 2] += 1.
    return inv_jac


def se3_right_jacobian(increment):
    """Map additive [linear, angular] perturbations to the local tangent of Exp."""
    inc = np.asarray(increment, dtype=float)
    vx = float(inc[0]); vy = float(inc[1]); vz = float(inc[2])
    wx = float(inc[3]); wy = float(inc[4]); wz = float(inc[5])
    squared = wx * wx + wy * wy + wz * wz
    if squared < 1e-4:
        # b = (1-cos(theta))/theta², c = (theta-sin(theta))/theta³.
        # db and dc are the derivatives with respect to theta, divided by theta.
        b = .5 - squared / 24. + squared * squared / 720.
        c = 1. / 6. - squared / 120. + squared * squared / 5040.
        db = -1. / 12. + squared / 180. - squared * squared / 6720.
        dc = -1. / 60. + squared / 1260. - squared * squared / 60480.
    else:
        angle = math.sqrt(squared)
        sine_ratio = math.sin(angle) / angle
        half_sin = math.sin(.5 * angle) / angle
        b = 2. * half_sin * half_sin
        c = (1. - sine_ratio) / squared
        db = (sine_ratio - 2. * b) / squared
        dc = (b - 3. * c) / squared
    xx = wx * wx; yy = wy * wy; zz = wz * wz
    xy = wx * wy; xz = wx * wz; yz = wy * wz
    # R = I - b * [w]x + c * [w]x^2
    r00 = 1. - c * (yy + zz); r01 = b * wz + c * xy; r02 = -b * wy + c * xz
    r10 = -b * wz + c * xy;   r11 = 1. - c * (xx + zz); r12 = b * wx + c * yz
    r20 = b * wy + c * xz;    r21 = -b * wx + c * yz;   r22 = 1. - c * (xx + yy)
    # ad([v,w]) has repeated diagonal blocks [w]x and upper block [v]x.
    # Applying the Jacobian series to it gives Jr_SO3 on the diagonal
    # and its directional derivative along v in the upper right block.
    # [w]x [v]x + [v]x [w]x = (w v^T + v w^T) - 2 (w.v) I
    wv = wx * vx + wy * vy + wz * vz
    c_diag = -2. * c * wv
    w_db = -wv * db
    w_dc = wv * dc
    k00 = c * (2. * wx * vx) + c_diag - w_dc * (yy + zz)
    k01 = b * vz + c * (wx * vy + wy * vx) - w_db * wz + w_dc * xy
    k02 = -b * vy + c * (wx * vz + wz * vx) + w_db * wy + w_dc * xz
    k10 = -b * vz + c * (wy * vx + wx * vy) + w_db * wz + w_dc * xy
    k11 = c * (2. * wy * vy) + c_diag - w_dc * (xx + zz)
    k12 = b * vx + c * (wy * vz + wz * vy) - w_db * wx + w_dc * yz
    k20 = b * vy + c * (wz * vx + wx * vz) - w_db * wy + w_dc * xz
    k21 = -b * vx + c * (wz * vy + wy * vz) + w_db * wx + w_dc * yz
    k22 = c * (2. * wz * vz) + c_diag - w_dc * (xx + yy)
    return np.array((
        (r00, r01, r02, k00, k01, k02),
        (r10, r11, r12, k10, k11, k12),
        (r20, r21, r22, k20, k21, k22),
        (0.,  0.,  0.,  r00, r01, r02),
        (0.,  0.,  0.,  r10, r11, r12),
        (0.,  0.,  0.,  r20, r21, r22),
    ), dtype=float)


def se3_log(transform):
    """Principal SE(3) logarithm with the inverse rotational translation Jacobian."""
    transform = np.asarray(transform, dtype=float)
    if transform.ndim == 2:
        r00 = float(transform[0, 0]); r01 = float(transform[0, 1]); r02 = float(transform[0, 2]); tx = float(transform[0, 3])
        r10 = float(transform[1, 0]); r11 = float(transform[1, 1]); r12 = float(transform[1, 2]); ty = float(transform[1, 3])
        r20 = float(transform[2, 0]); r21 = float(transform[2, 1]); r22 = float(transform[2, 2]); tz = float(transform[2, 3])
        ax = .5 * (r21 - r12)
        ay = .5 * (r02 - r20)
        az = .5 * (r10 - r01)
        sine = math.sqrt(ax * ax + ay * ay + az * az)
        cosine = (r00 + r11 + r22 - 1.) * .5
        angle = math.atan2(sine, cosine)
        if angle > math.pi - 1e-5:
            rot = transform[:3, :3]
            _, vectors = np.linalg.eigh((rot + rot.T) * .5)
            dx = float(vectors[0, -1]); dy = float(vectors[1, -1]); dz = float(vectors[2, -1])
            sign = -1. if (dx * ax + dy * ay + dz * az) < 0. else 1.
            scale = angle * sign
            wx = dx * scale; wy = dy * scale; wz = dz * scale
        else:
            scale = (1. + angle * angle / 6.) if angle < 1e-6 else (angle / sine)
            wx = ax * scale; wy = ay * scale; wz = az * scale
        if angle < 1e-3:
            ratio = 1. / 12. + angle * angle / 720.
        else:
            ratio = (1. - .5 * angle / math.tan(.5 * angle)) / (angle * angle)
        cx = wy * tz - wz * ty
        cy = wz * tx - wx * tz
        cz = wx * ty - wy * tx
        ccx = wy * cz - wz * cy
        ccy = wz * cx - wx * cz
        ccz = wx * cy - wy * cx
        return np.array((
            tx - .5 * cx + ratio * ccx,
            ty - .5 * cy + ratio * ccy,
            tz - .5 * cz + ratio * ccz,
            wx, wy, wz,
        ), dtype=float)

    rotation, translation = transform[..., :3, :3], transform[..., :3, 3]
    axis = np.empty(translation.shape)
    axis[..., 0] = .5 * (rotation[..., 2, 1] - rotation[..., 1, 2])
    axis[..., 1] = .5 * (rotation[..., 0, 2] - rotation[..., 2, 0])
    axis[..., 2] = .5 * (rotation[..., 1, 0] - rotation[..., 0, 1])
    sine = np.linalg.norm(axis, axis=-1)
    cosine = (np.trace(rotation, axis1=-2, axis2=-1) - 1.) * .5
    angle = np.arctan2(sine, cosine)
    safe_sine = np.where(sine < 1e-9, 1., sine)
    w = axis * np.where(angle < 1e-6, 1. + angle**2 / 6., angle / safe_sine)[..., None]
    near_pi = angle > np.pi - 1e-5
    if np.any(near_pi):
        singular = rotation[near_pi]
        _, vectors = np.linalg.eigh((singular + np.swapaxes(singular, -1, -2)) * .5)
        direction = vectors[..., -1]
        sign = np.where(np.sum(direction * axis[near_pi], axis=-1) < 0., -1., 1.)
        w[near_pi] = direction * (angle[near_pi] * sign)[..., None]
    small = angle < 1e-3
    safe_angle = np.where(small, 1., angle)
    ratio = np.where(small, 1. / 12. + angle**2 / 720.,
                     (1. - .5 * safe_angle / np.tan(.5 * safe_angle)) / safe_angle**2)
    skew = _skew(w)
    first_cross = (skew @ translation[..., None])[..., 0]
    v = translation - .5 * first_cross + ratio[..., None] * (skew @ first_cross[..., None])[..., 0]
    return np.concatenate((v, w), axis=-1)


_ALL_OBSERVED = np.ones(6, dtype=bool)
_ALL_OBSERVED.setflags(write=False)


def _all_finite_6(u):
    return (math.isfinite(u[0]) and math.isfinite(u[1]) and math.isfinite(u[2]) and
            math.isfinite(u[3]) and math.isfinite(u[4]) and math.isfinite(u[5]))


def _all_true_6(mask):
    return bool(mask[0] and mask[1] and mask[2] and mask[3] and mask[4] and mask[5])


def _velocity(velocity, observed):
    if isinstance(velocity, np.ndarray) and velocity.dtype == np.float64 and velocity.shape == (6,):
        u = velocity
    else:
        u = np.asarray(velocity, dtype=float)
        if u.shape != (6,):
            raise ValueError('external body velocity requires six finite observed components')
    if observed is None:
        if not _all_finite_6(u):
            raise ValueError('external body velocity requires six finite observed components')
        return u, _ALL_OBSERVED
    if isinstance(observed, np.ndarray) and observed.dtype == np.bool_ and observed.shape == (6,):
        mask = observed
    else:
        mask = np.asarray(observed, dtype=bool)
        if mask.shape != (6,):
            raise ValueError('external body velocity requires six finite observed components')
    if mask is _ALL_OBSERVED or _all_true_6(mask):
        if not _all_finite_6(u):
            raise ValueError('external body velocity requires six finite observed components')
        return u, mask
    if not np.isfinite(u[mask]).all():
        raise ValueError('external body velocity requires six finite observed components')
    return np.where(mask, u, 0.), mask


class ExternalMotionLearner:
    """A bounded sequential estimator. Deep copies preserve its replay checkpoint."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.parameters = np.zeros(12)
        self.covariance = np.diag(_PARAMETER_SCALE**2)
        self.window = deque(maxlen=40)
        self._window_digests = deque(maxlen=40)
        self.last_solve_ns = self.effective_after_ns = None
        self.rank = 0
        self.observable_directions = np.empty((0, 12))
        self.last_solve_ms = 0.
        self._info_cache = None
        self._exp_cache = None
        self.prior_loaded = False

    def load_prior(self, scale, bias, *, prior_std_scale=0.05, prior_std_bias=0.02):
        """Warm-start external motion scale/bias from an offline-calibrated prior."""
        s = np.asarray(scale, dtype=float)
        b = np.asarray(bias, dtype=float)
        if s.shape != (6,) or b.shape != (6,) or not (np.isfinite(s).all() and np.isfinite(b).all()):
            return False
        s_clamped = np.clip(s, 0.75, 1.30)
        b_clamped = np.clip(b, -0.15, 0.15)
        self.parameters = np.concatenate((np.log(s_clamped), b_clamped))
        std_s = max(1e-3, float(prior_std_scale))
        std_b = max(1e-3, float(prior_std_bias))
        self.covariance = np.diag([std_s ** 2] * 6 + [std_b ** 2] * 6)
        self._info_cache = None
        self._exp_cache = None
        self.prior_loaded = True
        return True

    def _exp_scale(self):
        p = self.parameters
        key = p[:6].tobytes()
        cached = self._exp_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        exp_p = np.exp(p[:6])
        self._exp_cache = (key, exp_p)
        return exp_p

    def checkpoint(self):
        state = copy(self)
        # Observations and parameter arrays are replaced by the estimator.
        state.window = self.window.copy()
        state._window_digests = self._window_digests.copy()
        return state

    @staticmethod
    def _row_digest(row):
        start, end, pieces, axes, target, noise = row
        digest = hashlib.blake2b(digest_size=16)
        digest.update(f'{start}:{end}:{len(pieces)};'.encode())
        for velocity, observed, duration, fixed_attitude in pieces:
            digest.update(velocity.tobytes())
            digest.update(observed.tobytes())
            digest.update(struct.pack('<d?', float(duration), bool(fixed_attitude)))
        digest.update(axes.tobytes())
        digest.update(target.tobytes())
        digest.update(noise.tobytes())
        return digest.digest()

    def window_digest(self):
        if len(self._window_digests) != len(self.window):
            self._window_digests = deque(
                (self._row_digest(row) for row in self.window), maxlen=self.window.maxlen)
        return b''.join(self._window_digests)

    def corrected_velocity(self, velocity, observed=None):
        raw, mask = _velocity(velocity, observed)
        result = raw * self._exp_scale() + self.parameters[6:]
        return result if mask is _ALL_OBSERVED else result * mask

    def correct(self, velocity, dt_seconds, observed=None):
        return se3_exp(self.corrected_velocity(velocity, observed) * dt_seconds)

    def velocity_parameter_jacobian(self, velocity, observed=None):
        raw, mask = _velocity(velocity, observed)
        jac = np.zeros((6, 12), dtype=float)
        scales = raw * self._exp_scale()
        jac[0, 0] = scales[0]; jac[1, 1] = scales[1]; jac[2, 2] = scales[2]
        jac[3, 3] = scales[3]; jac[4, 4] = scales[4]; jac[5, 5] = scales[5]
        if mask is _ALL_OBSERVED:
            jac[0, 6] = jac[1, 7] = jac[2, 8] = jac[3, 9] = jac[4, 10] = jac[5, 11] = 1.
        else:
            jac[0, 6] = 1. if mask[0] else 0.
            jac[1, 7] = 1. if mask[1] else 0.
            jac[2, 8] = 1. if mask[2] else 0.
            jac[3, 9] = 1. if mask[3] else 0.
            jac[4, 10] = 1. if mask[4] else 0.
            jac[5, 11] = 1. if mask[5] else 0.
        return jac

    def add(self, start_ns, end_ns, intervals, visual_delta, noise=None, *, solve=None):
        """Add a closed interval; raw body velocity pieces must cover it exactly."""
        if (not self.enabled or start_ns >= end_ns or end_ns-start_ns > _WINDOW_NS or
                self.window and start_ns < self.window[-1][1]):
            return False
        pieces = []
        total_dur = 0.
        axes = _ALL_OBSERVED
        for velocity, duration, observed, *attitude in intervals:
            if not np.isfinite(duration) or duration <= 0 or len(pieces) >= _MAX_INTERVALS:
                return False
            raw, mask = _velocity(velocity, observed)
            pieces.append((raw, mask, duration, bool(attitude and attitude[0])))
            total_dur += duration
            if mask is not _ALL_OBSERVED:
                axes = mask if axes is _ALL_OBSERVED else (axes & mask)
        if not pieces or abs(total_dur - (end_ns-start_ns)/1e9) > 1e-6:
            return False
        if axes is _ALL_OBSERVED:
            axes = _ALL_OBSERVED.copy()
        target = np.asarray(visual_delta, dtype=float)
        sigma = _MEASUREMENT_NOISE if noise is None else np.asarray(noise, dtype=float)
        if (not axes.any() or target.shape != (4, 4) or not np.isfinite(target).all() or
                sigma.shape != (6,) or not np.isfinite(sigma).all() or np.any(sigma <= 0)):
            return False
        missing_rotation = ~axes[3:]
        if missing_rotation.any():
            # A projected net rotation can acquire an apparent measured-axis
            # component from noncommuting turns on omitted axes. Train only
            # when the visual endpoint is consistent with the reported angular
            # subspace to one noise sigma, capped at nominal angular precision.
            # Endpoints alone cannot detect an omitted excursion that closes.
            rotation = se3_log(target)[3:]
            tolerance = np.minimum(sigma[3:], _MEASUREMENT_NOISE[3:])
            if np.linalg.norm(rotation[missing_rotation] / tolerance[missing_rotation]) > 1.:
                return False
        row = (start_ns, end_ns, tuple(pieces), axes, target.copy(),
               np.maximum(sigma, _MEASUREMENT_NOISE))
        self.window.append(row)
        self._window_digests.append(self._row_digest(row))
        while self.window[0][0] < end_ns-_WINDOW_NS:
            self.window.popleft()
            if self._window_digests:
                self._window_digests.popleft()
        if len(self.window) < 3 or (self.last_solve_ns is not None and
                                    end_ns-self.last_solve_ns < _SOLVE_INTERVAL_NS):
            return False
        self.last_solve_ns = end_ns
        if solve is None:
            return self.fit()
        result = solve(self)
        if result is None:
            return False
        self.parameters, self.covariance = result.parameters, result.covariance
        self.rank, self.observable_directions = result.rank, result.observable_directions
        self.last_solve_ms, self.effective_after_ns = result.last_solve_ms, result.effective_after_ns
        self._info_cache = None
        return self.effective_after_ns == end_ns

    def fit(self):
        start_wall = perf_counter_ns()
        try:
            updated = self._solve()
        except (np.linalg.LinAlgError, FloatingPointError):
            updated = False
        self.last_solve_ms = (perf_counter_ns() - start_wall) / 1e6
        if updated:
            self.effective_after_ns = self.last_solve_ns
            self._info_cache = None
        return updated

    def info(self):
        key = (self.parameters.tobytes(), self.covariance.tobytes(), self.observable_directions.tobytes())
        cached = self._info_cache
        if cached is not None and cached[0] == key:
            scale, bias, obs_dirs, param_sigma = cached[1]
        else:
            scale = np.exp(self.parameters[:6]).tolist()
            bias = self.parameters[6:].tolist()
            obs_dirs = self.observable_directions.tolist()
            param_sigma = np.sqrt(np.diag(self.covariance)).tolist()
            self._info_cache = (key, (scale, bias, obs_dirs, param_sigma))
        return dict(enabled=self.enabled, scale=scale, bias=bias, rank=self.rank,
                    samples=len(self.window),
                    window_begin_ns=self.window[0][0] if self.window else None,
                    effective_after_ns=self.effective_after_ns, solve_ms=self.last_solve_ms,
                    observable_directions=obs_dirs, parameter_sigma=param_sigma)

    def _residual_model(self):
        """Prepare compacted active-step operators for angular and conditional linear fits."""
        window = self.window
        count = len(window)
        step_lens = np.array([len(row[2]) for row in window], dtype=int)
        steps = int(step_lens.max())
        axes = np.stack([row[3] for row in window])
        target = np.stack([row[4] for row in window])
        sigmas = np.stack([row[5] for row in window])
        inv_sigmas = 1. / sigmas
        partial = ~np.all(axes, axis=1)
        has_partial = bool(partial.any())

        # Pack only actual active pieces in step-major order so one long visual gap
        # does not force every other sample through padded zero steps.
        active_samples = []
        offsets = [0]
        total_pieces = int(step_lens.sum())
        raw_flat = np.empty((total_pieces, 6), dtype=float)
        mask_flat = np.empty((total_pieces, 6), dtype=bool)
        dur_flat = np.empty((total_pieces, 1), dtype=float)
        fixed_flat = np.empty((total_pieces, 3), dtype=bool)
        fixed_any = np.zeros((count, 3), dtype=bool)
        cursor = 0
        for k in range(steps):
            if k == 0:
                idx = np.arange(count)
            else:
                idx = np.flatnonzero(step_lens > k)
            active_samples.append(idx)
            for s in idx:
                velocity, observed, duration, fixed = window[s][2][k]
                raw_flat[cursor] = velocity
                mask_flat[cursor] = observed
                dur_flat[cursor, 0] = duration
                fixed_flat[cursor] = fixed
                if fixed:
                    fixed_any[s] = True
                cursor += 1
            offsets.append(cursor)

        # Keep measured angular motion in the SE(3) translation model while
        # withholding rotation fitting across a protected interval.
        residual_axes = axes.copy()
        residual_axes[:, 3:] &= ~fixed_any
        has_angular = bool(np.any(residual_axes[:, 3:]))
        has_mutable_angular = bool(np.any(mask_flat[:, 3:] & ~fixed_flat))
        any_fixed = bool(fixed_any.any())
        partial_target = se3_log(target[partial]) if has_partial else None

        raw_v_flat = raw_flat[:, :3]
        raw_w_flat = raw_flat[:, 3:]
        mask_v_flat = mask_flat[:, :3]
        mask_w_flat = mask_flat[:, 3:]
        target_R = target[:, :3, :3]
        target_t = target[:, :3, 3]
        res_axes_w = residual_axes[:, 3:]
        inv_sigmas_w = inv_sigmas[:, 3:]
        weight_lin = np.where(residual_axes[:, :3], inv_sigmas[:, :3], 0.)

        def evaluate_angular(normalized):
            parameters = normalized * _PARAMETER_SCALE
            w = (np.exp(parameters[:, None, 3:6]) * raw_w_flat +
                 parameters[:, None, 9:12]) * mask_w_flat
            if any_fixed:
                w = np.where(fixed_flat, raw_w_flat, w)
            inc_R = _so3_exp_batch(w * dur_flat)
            rot = inc_R[:, 0:count].copy()
            for k in range(1, steps):
                idx = active_samples[k]
                sl = inc_R[:, offsets[k]:offsets[k + 1]]
                if len(idx) == count:
                    rot = rot @ sl
                else:
                    rot[:, idx] = rot[:, idx] @ sl
            rel_R = np.swapaxes(rot, -1, -2) @ target_R
            res_w = _so3_log_batch(rel_R)
            if has_partial:
                res_w[:, partial] = partial_target[:, 3:] - _so3_log_batch(rot[:, partial])
            return np.where(res_axes_w, res_w * inv_sigmas_w, 0.)

        def build_linear_model(fixed_point):
            p_ang = fixed_point * _PARAMETER_SCALE
            w = (np.exp(p_ang[3:6]) * raw_w_flat + p_ang[9:12]) * mask_w_flat
            if any_fixed:
                w = np.where(fixed_flat, raw_w_flat, w)
            inc_R, inc_V = _so3_exp_and_left_jacobian(w * dur_flat)
            rot = np.empty((count, 3, 3), dtype=float)
            a_scale = np.zeros((count, 3, 3), dtype=float)
            a_bias = np.zeros((count, 3, 3), dtype=float)
            # Step 0 covers every sample with R_cum = I.
            s1 = offsets[1]
            m0 = inc_V[:s1] * dur_flat[:s1, :, None]
            mv0 = mask_v_flat[:s1]
            a_scale += m0 * (raw_v_flat[:s1] * mv0)[:, None, :]
            a_bias += m0 * mv0[:, None, :]
            rot[:] = inc_R[:s1]
            for k in range(1, steps):
                idx = active_samples[k]
                s0, s1 = offsets[k], offsets[k + 1]
                dk = dur_flat[s0:s1, :, None]
                mvk = mask_v_flat[s0:s1]
                rvk = raw_v_flat[s0:s1]
                if len(idx) == count:
                    mk = (rot @ inc_V[s0:s1]) * dk
                    a_scale += mk * (rvk * mvk)[:, None, :]
                    a_bias += mk * mvk[:, None, :]
                    rot = rot @ inc_R[s0:s1]
                else:
                    r_act = rot[idx]
                    mk = (r_act @ inc_V[s0:s1]) * dk
                    a_scale[idx] += mk * (rvk * mvk)[:, None, :]
                    a_bias[idx] += mk * mvk[:, None, :]
                    rot[idx] = r_act @ inc_R[s0:s1]
            rot_T = np.swapaxes(rot, -1, -2)
            rel_R = rot_T @ target_R
            w_rel = _so3_log_batch(rel_R)
            c_mat = _so3_inv_left_jacobian_batch(w_rel) @ rot_T
            lin_const = (c_mat @ target_t[..., None])[..., 0]
            lin_scale = c_mat @ a_scale
            lin_bias = c_mat @ a_bias
            if has_partial:
                w_pose = _so3_log_batch(rot[partial])
                j_pose = _so3_inv_left_jacobian_batch(w_pose)
                lin_const[partial] = partial_target[:, :3]
                lin_scale[partial] = j_pose @ a_scale[partial]
                lin_bias[partial] = j_pose @ a_bias[partial]
            lin_const *= weight_lin
            lin_scale *= weight_lin[:, :, None]
            lin_bias *= weight_lin[:, :, None]

            def evaluate_linear(normalized):
                p = normalized * _PARAMETER_SCALE
                return (lin_const[None, :, :]
                        - np.einsum('sij,pj->psi', lin_scale, np.exp(p[:, :3]))
                        - np.einsum('sij,pj->psi', lin_bias, p[:, 6:9]))

            return evaluate_linear

        def evaluate_linear_se3(normalized):
            """Full SE(3) linear residual over compacted active pieces (for angular cross-sensitivities)."""
            parameters = normalized * _PARAMETER_SCALE
            velocities = (np.exp(parameters[:, None, :6]) * raw_flat +
                          parameters[:, None, 6:]) * mask_flat
            if any_fixed:
                velocities[..., 3:] = np.where(fixed_flat, raw_w_flat, velocities[..., 3:])
            inc = se3_exp(velocities * dur_flat)
            pose = inc[:, 0:count].copy()
            for k in range(1, steps):
                idx = active_samples[k]
                sl = inc[:, offsets[k]:offsets[k + 1]]
                if len(idx) == count:
                    pose = pose @ sl
                else:
                    pose[:, idx] = pose[:, idx] @ sl
            inverse_rotation = np.swapaxes(pose[..., :3, :3], -1, -2)
            relative = np.empty_like(pose)
            relative[..., :3, :3] = inverse_rotation @ target_R
            relative[..., :3, 3] = (inverse_rotation @
                                    (target_t - pose[..., :3, 3])[..., None])[..., 0]
            relative[..., 3, :] = [0., 0., 0., 1.]
            residual = se3_log(relative)[..., :3]
            if has_partial:
                residual[:, partial] = partial_target[:, :3] - se3_log(pose[:, partial])[..., :3]
            return residual * weight_lin

        return evaluate_angular, build_linear_model, evaluate_linear_se3, has_angular, has_mutable_angular

    @staticmethod
    def _fit_stage(evaluate_stage, point, axes, *, evaluate_other=None, other_columns=None):
        """Fit one twist block and linearize its conditional estimating equation."""
        difference = 1e-5
        columns = np.r_[axes, axes + 6]
        stage_perturbations = np.zeros((1 + len(columns), 12))
        stage_perturbations[1 + np.arange(len(columns)), columns] = difference

        def linearize(*, full=False):
            values = evaluate_stage(point + stage_perturbations)
            residual = values[0]
            weights = np.sqrt(np.minimum(1., _HUBER / np.maximum(np.linalg.norm(residual, axis=1), 1e-12)))
            diff = ((values[1:] - residual) / difference) * weights[None, :, None]
            stage_jac = diff.reshape(len(columns), -1).T
            half = len(axes)
            scale, bias = stage_jac[:, :half], stage_jac[:, half:]
            if full:
                jacobian = np.zeros((stage_jac.shape[0], 12), dtype=float)
                jacobian[:, columns] = stage_jac
                if evaluate_other is not None and other_columns is not None:
                    other_perturbations = np.zeros((len(other_columns), 12))
                    other_perturbations[np.arange(len(other_columns)), other_columns] = difference
                    other_values = evaluate_other(point + other_perturbations)
                    other_diff = ((other_values - residual) / difference) * weights[None, :, None]
                    jacobian[:, other_columns] = other_diff.reshape(len(other_columns), -1).T
            else:
                jacobian = None
            # The norm perpendicular to the other column measures the independent
            # effect of a one-prior-sigma change, in window noise sigmas. Keep
            # bias fixed at steady speed; near zero, bias alone can be measured.
            scale_norm = np.linalg.norm(scale, axis=0)
            bias_norm = np.linalg.norm(bias, axis=0)
            product = scale_norm * bias_norm
            cosine = np.sum(scale * bias, axis=0) / np.where(product > 0., product, 1.)
            sine = np.sqrt(np.maximum(0., 1. - cosine**2))
            fit_bias = (scale_norm == 0.) | (bias_norm * sine >= 1.)
            fit_scale = ~fit_bias | (scale_norm * sine >= 1.)
            design = np.column_stack((scale * fit_scale, bias * fit_bias))
            left, singular, right = np.linalg.svd(design, full_matrices=False)
            rank = np.count_nonzero(singular > max(.02, singular[0] * 1e-3))
            basis = np.zeros((12, rank))
            basis[columns] = right[:rank].T
            return residual, weights, jacobian, left[:, :rank], singular[:rank], basis

        for _ in range(5):
            residual, weights, _, left, scales, basis = linearize(full=False)
            rank = len(scales)
            if not rank:
                break
            weighted = (weights[:, None] * residual).ravel()
            step = -basis @ ((left.T @ weighted) / scales)
            step /= max(1., np.linalg.norm(step))
            if np.linalg.norm(step) <= 1e-6:
                break
            objective = weighted @ weighted
            accepted = False
            for fraction in (1., .5, .25):
                trial = point + fraction * step
                if np.any(np.abs(trial[:6] * _PARAMETER_SCALE[:6]) > np.log(4.)):
                    continue
                cost = np.linalg.norm(evaluate_stage(trial[None, :])[0] * weights[:, None])**2
                if cost < objective:
                    point = trial
                    accepted = True
                    break
            if not accepted:
                break
        # Recompute at the accepted point, including sensitivities to held
        # parameters. The update basis alone must not erase their uncertainty.
        _, _, jacobian, left, scales, basis = linearize(full=True)
        gain = (basis / scales) @ left.T
        return point, np.eye(12) - gain @ jacobian, 2. * gain @ gain.T, left.T @ jacobian

    def _solve(self):
        (evaluate_angular, build_linear_model, evaluate_linear_se3,
         has_angular, has_mutable_angular) = self._residual_model()
        point = self.parameters / _PARAMETER_SCALE
        # SO(3) residuals and their robust weights determine angular calibration
        # independently of translation-model mismatch. Then fit linear motion
        # with that angular calibration held fixed, retaining the SE(3) model.
        if has_angular:
            point, angular_null, angular_noise, angular_measured = self._fit_stage(
                evaluate_angular, point, np.arange(3, 6))
        else:
            angular_null = np.eye(12)
            angular_noise = np.zeros((12, 12))
            angular_measured = np.empty((0, 12))
        evaluate_linear = build_linear_model(point)
        point, linear_null, linear_noise, linear_measured = self._fit_stage(
            evaluate_linear, point, np.arange(3),
            evaluate_other=evaluate_linear_se3 if has_mutable_angular else None,
            other_columns=np.array([3, 4, 5, 9, 10, 11]) if has_mutable_angular else None)
        measured = np.vstack((angular_measured, linear_measured))
        self.rank = measured.shape[0]
        if not self.rank:
            self.observable_directions = np.empty((0, 12))
            return False
        # Use only this window's information. Shared visual endpoints and model
        # mismatch make the covariance an engineering estimate.
        # For each stage, dpoint = (I - K J) dprior - K dresidual. Compose these
        # responses in fit order: angular uncertainty therefore enters the
        # conditional linear fit, including its cross covariance. Held scale /
        # bias directions retain their prior uncertainty through both stages.
        factors = _PARAMETER_SCALE[:, None] * _PARAMETER_SCALE
        prior = self.covariance / factors
        angular_covariance = angular_null @ prior @ angular_null.T + angular_noise
        self.covariance = (linear_null @ angular_covariance @ linear_null.T + linear_noise) * factors
        measured_basis, _ = np.linalg.qr(measured.T)
        self.observable_directions = (measured_basis * _PARAMETER_SCALE[:, None]).T
        self.parameters = point * _PARAMETER_SCALE
        return True
