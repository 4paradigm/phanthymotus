"""Offline odometry calibration, DB-backed prior refinement, and replay benchmark.

Zero external dependencies beyond NumPy and Python stdlib. Supports:
1. Static IMU noise/bias calibration (`calibrate_imu_static`).
2. Camera-IMU yaw-rate cross-correlation time-offset estimation
   (`calibrate_cam_imu_time_offset`).
3. Post-mapping offline prior estimation from any finalized RTAB-Map `0.db`
   comparing raw `Node.pose` against loop-closed `Admin.opt_ids/opt_poses`
   (`estimate_odom_prior_from_db`, `update_prior_from_saved_map`).
4. Trajectory ATE/RPE evaluation directly from any RTAB-Map `0.db`
   (`evaluate_db_odometry_benchmark`, CLI: `python3 -m plugins.odometry_offline_calib <db>`).
5. Atomic JSON persistence for learned robot priors (`OdometryPriorStore`).
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import struct
import zlib

import numpy as np

log = logging.getLogger(__name__)

_GRAVITY_M_S2 = 9.80665
_SCALE_BOUNDS = (0.75, 1.30)
_BIAS_BOUNDS = (-0.15, 0.15)
_SIGMA_A_BOUNDS = (0.03, 1.0)
_SIGMA_W_BOUNDS = (0.002, 0.10)
_TIME_OFFSET_BOUNDS = (-0.10, 0.10)
_PRIOR_SCHEMA = 'motus.odom_prior/1'


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _mat_from_blob(blob: bytes | None) -> np.ndarray | None:
    if not blob or len(blob) < 48:
        return None
    arr = np.frombuffer(blob, dtype='<f4')[:12].reshape(3, 4)
    if not np.isfinite(arr).all():
        return None
    m = np.eye(4, dtype=np.float64)
    m[:3, :] = arr
    return m


def _validate_prior(raw: dict) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out: dict = {'schema': _PRIOR_SCHEMA}
    if 'external_scale' in raw and raw['external_scale'] is not None:
        arr = np.asarray(raw['external_scale'], dtype=float)
        if arr.shape != (6,) or not np.isfinite(arr).all():
            return None
        out['external_scale'] = [_clamp(v, *_SCALE_BOUNDS) for v in arr.tolist()]
    if 'external_bias' in raw and raw['external_bias'] is not None:
        arr = np.asarray(raw['external_bias'], dtype=float)
        if arr.shape != (6,) or not np.isfinite(arr).all():
            return None
        out['external_bias'] = [_clamp(v, *_BIAS_BOUNDS) for v in arr.tolist()]
    if 'imu_sigma_a' in raw and raw['imu_sigma_a'] is not None:
        v = float(raw['imu_sigma_a'])
        if not math.isfinite(v):
            return None
        out['imu_sigma_a'] = _clamp(v, *_SIGMA_A_BOUNDS)
    if 'imu_sigma_w' in raw and raw['imu_sigma_w'] is not None:
        v = float(raw['imu_sigma_w'])
        if not math.isfinite(v):
            return None
        out['imu_sigma_w'] = _clamp(v, *_SIGMA_W_BOUNDS)
    if 'imu_bg' in raw and raw['imu_bg'] is not None:
        arr = np.asarray(raw['imu_bg'], dtype=float)
        if arr.shape != (3,) or not np.isfinite(arr).all():
            return None
        out['imu_bg'] = [_clamp(v, -0.25, 0.25) for v in arr.tolist()]
    if 'imu_ba' in raw and raw['imu_ba'] is not None:
        arr = np.asarray(raw['imu_ba'], dtype=float)
        if arr.shape != (3,) or not np.isfinite(arr).all():
            return None
        out['imu_ba'] = [_clamp(v, -1.5, 1.5) for v in arr.tolist()]
    if 'cam_imu_time_offset_s' in raw and raw['cam_imu_time_offset_s'] is not None:
        v = float(raw['cam_imu_time_offset_s'])
        if not math.isfinite(v):
            return None
        out['cam_imu_time_offset_s'] = _clamp(v, *_TIME_OFFSET_BOUNDS)
    if 'updates' in raw and isinstance(raw['updates'], (int, float)) and math.isfinite(raw['updates']):
        out['updates'] = max(0, int(raw['updates']))
    if 'map_ids' in raw and isinstance(raw['map_ids'], list):
        out['map_ids'] = [str(m) for m in raw['map_ids'] if isinstance(m, str)][-16:]
    return out


def merge_prior(existing: dict | None, update: dict, *, alpha: float = 0.40) -> dict:
    """Blend a new validated calibration estimate into an existing prior via EMA."""
    clean_upd = _validate_prior(update)
    if clean_upd is None:
        raise ValueError('invalid odometry prior update')
    clean_old = _validate_prior(existing) if existing is not None else None
    if clean_old is None:
        out = dict(clean_upd)
        out['updates'] = max(1, int(clean_upd.get('updates', 1)))
        return out
    a = _clamp(alpha, 0.05, 1.0)
    merged: dict = {'schema': _PRIOR_SCHEMA}
    for key in ('external_scale', 'external_bias', 'imu_bg', 'imu_ba'):
        if key in clean_old and key in clean_upd:
            old_v = np.asarray(clean_old[key], dtype=float)
            new_v = np.asarray(clean_upd[key], dtype=float)
            merged[key] = ((1.0 - a) * old_v + a * new_v).tolist()
        elif key in clean_upd:
            merged[key] = list(clean_upd[key])
        elif key in clean_old:
            merged[key] = list(clean_old[key])
    for key in ('imu_sigma_a', 'imu_sigma_w', 'cam_imu_time_offset_s'):
        if key in clean_old and key in clean_upd:
            merged[key] = (1.0 - a) * float(clean_old[key]) + a * float(clean_upd[key])
        elif key in clean_upd:
            merged[key] = float(clean_upd[key])
        elif key in clean_old:
            merged[key] = float(clean_old[key])
    merged['updates'] = int(clean_old.get('updates', 0)) + 1
    ids = list(clean_old.get('map_ids', ()))
    for mid in clean_upd.get('map_ids', ()):
        if mid not in ids:
            ids.append(mid)
    if ids:
        merged['map_ids'] = ids[-16:]
    return _validate_prior(merged) or merged


class OdometryPriorStore:
    """Atomic, fail-open JSON store for offline-calibrated odometry priors."""

    def __init__(self, root_dir: str | Path):
        self.root = Path(root_dir)

    def _path(self, key: str) -> Path:
        safe = ''.join(ch if (ch.isalnum() or ch in ('-', '_')) else '_' for ch in str(key or 'default'))
        return self.root / f'{safe or "default"}.json'

    def load(self, key: str = 'default') -> dict | None:
        path = self._path(key)
        try:
            if not path.is_file():
                return None
            return _validate_prior(json.loads(path.read_text(encoding='utf-8')))
        except Exception:
            return None

    def save(self, key: str, prior: dict) -> Path:
        clean = _validate_prior(prior)
        if clean is None:
            raise ValueError('invalid odometry prior payload')
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        tmp = path.with_suffix(f'.tmp.{os.getpid()}')
        tmp.write_text(json.dumps(clean, indent=2, sort_keys=True), encoding='utf-8')
        os.replace(tmp, path)
        return path


DEFAULT_PRIOR_DIR = '/models/pointcloud_slam/odometry_priors'


def default_prior_dir() -> Path:
    return Path(os.environ.get('MOTUS_ODOM_PRIOR_DIR') or DEFAULT_PRIOR_DIR)


def load_offline_prior(calibration: dict | None = None) -> dict | None:
    """Resolve an optional offline prior from calibration dict, explicit path, or prior dir."""
    if isinstance(calibration, dict):
        if 'offline_prior' in calibration:
            return _validate_prior(calibration['offline_prior'])
        explicit = calibration.get('offline_prior_path')
        if isinstance(explicit, (str, Path)) and explicit:
            p = Path(explicit)
            try:
                if p.is_file():
                    return _validate_prior(json.loads(p.read_text(encoding='utf-8')))
            except Exception:
                return None
    return OdometryPriorStore(default_prior_dir()).load('default')


def calibrate_imu_static(gyro_rad_s, accel_m_s2, dt_s: float) -> dict:
    """Estimate static IMU bias, white noise sigma, and simplified Allan instability."""
    gyro = np.asarray(gyro_rad_s, dtype=np.float64)
    accel = np.asarray(accel_m_s2, dtype=np.float64)
    if gyro.ndim != 2 or gyro.shape[1] != 3 or accel.shape != gyro.shape or len(gyro) < 20:
        raise ValueError('static IMU calibration needs >=20 aligned (N, 3) gyro/accel samples')
    if not (np.isfinite(gyro).all() and np.isfinite(accel).all() and math.isfinite(dt_s) and dt_s > 0.0):
        raise ValueError('static IMU samples and dt_s must be finite and positive')

    bg = gyro.mean(axis=0)
    mean_accel = accel.mean(axis=0)
    g_norm = float(np.linalg.norm(mean_accel))
    if g_norm < 1e-3:
        raise ValueError('mean acceleration magnitude is near zero')
    g_aligned = mean_accel / g_norm * _GRAVITY_M_S2
    ba = mean_accel - g_aligned

    # First-difference estimator rejects slow drift to recover white noise sigma.
    dg = np.diff(gyro, axis=0)
    da = np.diff(accel, axis=0)
    sigma_w_axis = np.std(dg, axis=0, ddof=1) / math.sqrt(2.0)
    sigma_a_axis = np.std(da, axis=0, ddof=1) / math.sqrt(2.0)

    # Simplified Allan deviation across 1 s-ish clusters when enough samples exist.
    cluster_n = max(2, int(round(1.0 / dt_s)))
    gyro_instability = None
    if len(gyro) >= cluster_n * 4:
        usable = (len(gyro) // cluster_n) * cluster_n
        means = gyro[:usable].reshape(-1, cluster_n, 3).mean(axis=1)
        adev = np.sqrt(0.5 * np.mean(np.diff(means, axis=0) ** 2, axis=0))
        gyro_instability = adev.tolist()

    return {
        'schema': _PRIOR_SCHEMA,
        'imu_bg': [_clamp(v, -0.25, 0.25) for v in bg.tolist()],
        'imu_ba': [_clamp(v, -1.5, 1.5) for v in ba.tolist()],
        'imu_sigma_w': _clamp(float(np.max(sigma_w_axis)), *_SIGMA_W_BOUNDS),
        'imu_sigma_a': _clamp(float(np.max(sigma_a_axis)), *_SIGMA_A_BOUNDS),
        'gyro_sigma_per_axis': sigma_w_axis.tolist(),
        'accel_sigma_per_axis': sigma_a_axis.tolist(),
        'gyro_bias_instability': gyro_instability,
        'samples': int(len(gyro)),
        'dt_s': float(dt_s),
    }


def calibrate_cam_imu_time_offset(
    cam_stamps_s,
    cam_wz,
    imu_stamps_s,
    imu_wz,
    *,
    max_offset_s: float = 0.10,
    grid_dt_s: float = 0.005,
    min_correlation: float = 0.70,
) -> dict:
    """Estimate fixed time delay `t_cam ≈ t_imu + cam_imu_time_offset_s` via yaw-rate xcorr.

    Shifting IMU timestamps by `+cam_imu_time_offset_s` aligns the IMU timeline
    onto the camera timeline (positive means camera timestamps lag IMU timestamps).
    """
    tc = np.asarray(cam_stamps_s, dtype=np.float64)
    wc = np.asarray(cam_wz, dtype=np.float64)
    ti = np.asarray(imu_stamps_s, dtype=np.float64)
    wi = np.asarray(imu_wz, dtype=np.float64)
    if (tc.ndim != 1 or ti.ndim != 1 or wc.shape != tc.shape or wi.shape != ti.shape
            or len(tc) < 10 or len(ti) < 20):
        raise ValueError('time-offset calibration requires aligned 1D cam/IMU yaw-rate series')
    if not (np.isfinite(tc).all() and np.isfinite(wc).all() and np.isfinite(ti).all() and np.isfinite(wi).all()):
        raise ValueError('time-offset calibration series must be finite')

    t0 = max(float(tc[0]), float(ti[0])) + float(max_offset_s)
    t1 = min(float(tc[-1]), float(ti[-1])) - float(max_offset_s)
    if t1 - t0 < max(0.5, 10.0 * grid_dt_s):
        raise ValueError('overlapping cam/IMU time window is too short')

    grid = np.arange(t0, t1, float(grid_dt_s), dtype=np.float64)
    imu_sig = np.interp(grid, ti, wi)
    imu_sig = imu_sig - float(np.mean(imu_sig))
    imu_norm = float(np.linalg.norm(imu_sig))
    if imu_norm < 1e-6:
        raise ValueError('IMU yaw-rate signal lacks excitation')

    max_lag = max(1, int(round(float(max_offset_s) / float(grid_dt_s))))
    lags = np.arange(-max_lag, max_lag + 1, dtype=int)
    corrs = np.empty(len(lags), dtype=np.float64)
    for idx, lag in enumerate(lags):
        offset_s = float(lag) * float(grid_dt_s)
        cam_sig = np.interp(grid + offset_s, tc, wc)
        cam_sig = cam_sig - float(np.mean(cam_sig))
        c_norm = float(np.linalg.norm(cam_sig))
        corrs[idx] = float(np.dot(cam_sig, imu_sig) / (c_norm * imu_norm)) if c_norm > 1e-6 else 0.0

    best_i = int(np.argmax(corrs))
    refined_lag = float(lags[best_i])
    if 0 < best_i < len(lags) - 1:
        y0, y1, y2 = float(corrs[best_i - 1]), float(corrs[best_i]), float(corrs[best_i + 1])
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            shift = (y0 - y2) / denom
            if abs(shift) <= 1.0:
                refined_lag += shift
    offset_s = _clamp(refined_lag * float(grid_dt_s), -abs(max_offset_s), abs(max_offset_s))
    best_corr = float(corrs[best_i])
    return {
        'schema': _PRIOR_SCHEMA,
        'cam_imu_time_offset_s': _clamp(offset_s, *_TIME_OFFSET_BOUNDS),
        'correlation': best_corr,
        'valid': bool(best_corr >= float(min_correlation)),
    }


def _load_db_poses(database_path: str | Path) -> tuple[dict[int, tuple[float, np.ndarray]], dict[int, np.ndarray]]:
    """Read `(raw_poses_by_id, opt_poses_by_id)` from an RTAB-Map SQLite database."""
    db = Path(database_path).resolve(strict=True)
    raw_poses: dict[int, tuple[float, np.ndarray]] = {}
    opt_poses: dict[int, np.ndarray] = {}
    with sqlite3.connect(f'{db.as_uri()}?mode=ro', uri=True) as conn:
        for nid, stamp, blob in conn.execute(
            'SELECT id, stamp, pose FROM Node WHERE id > 0 AND pose IS NOT NULL ORDER BY id'
        ):
            m = _mat_from_blob(blob)
            if m is not None:
                raw_poses[int(nid)] = (float(stamp or 0.0), m)
        admin_cols = {row[1] for row in conn.execute('PRAGMA table_info(Admin)')}
        if {'opt_ids', 'opt_poses'} <= admin_cols:
            row = conn.execute('SELECT opt_ids, opt_poses FROM Admin').fetchone()
            if row and all(row):
                ids_blob, poses_blob = row
                ids_r, ids_c, ids_t = struct.unpack('<iii', ids_blob[-12:])
                p_r, p_c, p_t = struct.unpack('<iii', poses_blob[-12:])
                if ids_r == 1 and p_r == 1 and ids_t == 4 and p_t == 5 and p_c == ids_c * 12:
                    ids = np.frombuffer(zlib.decompress(ids_blob[:-12]), dtype='<i4')
                    vals = np.frombuffer(zlib.decompress(poses_blob[:-12]), dtype='<f4').reshape(-1, 12)
                    for nid, v in zip(ids, vals):
                        m = _mat_from_blob(v.tobytes())
                        if m is not None:
                            opt_poses[int(nid)] = m
    return raw_poses, opt_poses


def _planar_xyyaw(m: np.ndarray) -> tuple[float, float, float]:
    return (float(m[0, 3]), float(m[1, 3]), math.atan2(float(m[1, 0]), float(m[0, 0])))


def _umeyama_se2(src_xy: np.ndarray, dst_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align 2D point cloud `src_xy` onto `dst_xy` with a rigid SE(2) transform."""
    mu_s = src_xy.mean(axis=0)
    mu_d = dst_xy.mean(axis=0)
    cov = (src_xy - mu_s).T @ (dst_xy - mu_d)
    u, _, vt = np.linalg.svd(cov)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = mu_d - r @ mu_s
    return r, t


def estimate_odom_prior_from_db(database_path: str | Path) -> dict:
    """Estimate systematic linear/angular scale and yaw bias from a saved `0.db`."""
    raw_poses, opt_poses = _load_db_poses(database_path)
    common = sorted(set(raw_poses) & set(opt_poses))
    if len(common) < 6:
        return {'valid': False, 'reason': 'too few optimized nodes', 'common_nodes': len(common)}

    vx_ratios = []
    wz_ratios = []
    wz_biases = []
    for i in range(len(common) - 1):
        id0, id1 = common[i], common[i + 1]
        t0, r0 = raw_poses[id0]
        t1, r1 = raw_poses[id1]
        dt = t1 - t0
        if not (0.05 <= dt <= 2.5):
            continue
        o0, o1 = opt_poses[id0], opt_poses[id1]
        try:
            d_raw = np.linalg.solve(r0, r1)
            d_opt = np.linalg.solve(o0, o1)
        except np.linalg.LinAlgError:
            continue
        raw_dx = float(d_raw[0, 3])
        opt_dx = float(d_opt[0, 3])
        raw_ds = float(np.hypot(d_raw[0, 3], d_raw[1, 3]))
        opt_ds = float(np.hypot(d_opt[0, 3], d_opt[1, 3]))
        if raw_ds >= 0.08 and opt_ds >= 0.05 and abs(raw_dx) >= 0.05 and (raw_dx * opt_dx > 0.0):
            ratio = opt_dx / raw_dx
            if 0.65 <= ratio <= 1.45:
                vx_ratios.append(ratio)

        raw_dyaw = _wrap_angle(math.atan2(float(d_raw[1, 0]), float(d_raw[0, 0])))
        opt_dyaw = _wrap_angle(math.atan2(float(d_opt[1, 0]), float(d_opt[0, 0])))
        if abs(raw_dyaw) >= 0.05 and abs(opt_dyaw) >= 0.03 and (raw_dyaw * opt_dyaw > 0.0):
            ratio_w = opt_dyaw / raw_dyaw
            if 0.65 <= ratio_w <= 1.45:
                wz_ratios.append(ratio_w)
        if abs(raw_dyaw) < 0.02 and abs(opt_dyaw) <= 0.15:
            wz_biases.append((opt_dyaw - raw_dyaw) / dt)

    scale_vx = float(np.median(vx_ratios)) if len(vx_ratios) >= 5 else 1.0
    scale_wz = float(np.median(wz_ratios)) if len(wz_ratios) >= 5 else 1.0
    bias_wz = float(np.median(wz_biases)) if len(wz_biases) >= 5 else 0.0
    # When turning bias exists alongside moving steps, refine wz scale gently via bias-removed residual.
    if len(vx_ratios) >= 5 or len(wz_ratios) >= 5 or len(wz_biases) >= 5:
        valid = True
    else:
        valid = False
    return {
        'schema': _PRIOR_SCHEMA,
        'external_scale': [_clamp(scale_vx, *_SCALE_BOUNDS), 1.0, 1.0, 1.0, 1.0,
                           _clamp(scale_wz, *_SCALE_BOUNDS)],
        'external_bias': [0.0, 0.0, 0.0, 0.0, 0.0, _clamp(bias_wz, *_BIAS_BOUNDS)],
        'moving_steps': len(vx_ratios),
        'turning_steps': len(wz_ratios),
        'straight_bias_steps': len(wz_biases),
        'common_nodes': len(common),
        'valid': valid,
    }


def evaluate_db_odometry_benchmark(database_path: str | Path) -> dict:
    """Compute ATE/RPE metrics comparing raw `Node.pose` against `Admin.opt_poses`."""
    raw_poses, opt_poses = _load_db_poses(database_path)
    common = sorted(set(raw_poses) & set(opt_poses))
    if len(common) < 3:
        return {'valid': False, 'reason': 'too few optimized nodes', 'common_nodes': len(common)}

    raw_xy = np.array([raw_poses[nid][1][:2, 3] for nid in common], dtype=np.float64)
    opt_xy = np.array([opt_poses[nid][:2, 3] for nid in common], dtype=np.float64)
    r, t = _umeyama_se2(raw_xy, opt_xy)
    aligned_xy = (raw_xy @ r.T) + t
    ate_errs = np.linalg.norm(aligned_xy - opt_xy, axis=1)
    ate_rmse = float(np.sqrt(np.mean(ate_errs ** 2)))

    rpe_trans = []
    rpe_yaw_deg = []
    path_len = 0.0
    for i in range(len(common) - 1):
        id0, id1 = common[i], common[i + 1]
        r0, r1 = raw_poses[id0][1], raw_poses[id1][1]
        o0, o1 = opt_poses[id0], opt_poses[id1]
        path_len += float(np.hypot(o1[0, 3] - o0[0, 3], o1[1, 3] - o0[1, 3]))
        try:
            d_err = np.linalg.solve(np.linalg.solve(r0, r1), np.linalg.solve(o0, o1))
        except np.linalg.LinAlgError:
            continue
        rpe_trans.append(float(np.hypot(d_err[0, 3], d_err[1, 3])))
        rpe_yaw_deg.append(abs(math.degrees(_wrap_angle(math.atan2(float(d_err[1, 0]), float(d_err[0, 0]))))))

    prior = estimate_odom_prior_from_db(database_path)
    return {
        'valid': True,
        'common_nodes': len(common),
        'path_length_m': path_len,
        'ate_rmse_m': ate_rmse,
        'ate_max_m': float(np.max(ate_errs)),
        'rpe_trans_rmse_m': float(np.sqrt(np.mean(np.square(rpe_trans)))) if rpe_trans else 0.0,
        'rpe_yaw_rmse_deg': float(np.sqrt(np.mean(np.square(rpe_yaw_deg)))) if rpe_yaw_deg else 0.0,
        'estimated_prior': prior if prior.get('valid') else None,
    }


def update_prior_from_saved_map(
    database_path: str | Path,
    *,
    prior_dir: str | Path,
    key: str = 'default',
    map_id: str | None = None,
) -> dict | None:
    """Refine and persist the robot's offline odometry prior from a finalized map DB."""
    estimate = estimate_odom_prior_from_db(database_path)
    if not estimate.get('valid'):
        return None
    if map_id:
        estimate['map_ids'] = [str(map_id)]
    store = OdometryPriorStore(prior_dir)
    merged = merge_prior(store.load(key), estimate)
    store.save(key, merged)
    log.info(
        '[odom_calib] updated prior %r from map %s: scale_vx=%.3f scale_wz=%.3f bias_wz=%.4f',
        key, map_id or Path(database_path).name,
        merged['external_scale'][0], merged['external_scale'][5], merged['external_bias'][5],
    )
    return merged


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        raise SystemExit('usage: python3 -m plugins.odometry_offline_calib <rtabmap_0.db>')
    print(json.dumps(evaluate_db_odometry_benchmark(sys.argv[1]), indent=2, ensure_ascii=False))
