"""Offline unit tests for odometry offline calibration, degeneracy guard, and prior warm-start."""
from __future__ import annotations

import math
from pathlib import Path
import sqlite3
import struct
import zlib

import numpy as np

from plugins.external_motion_learning import ExternalMotionLearner
from plugins.odometry_offline_calib import (
    OdometryPriorStore,
    calibrate_cam_imu_time_offset,
    calibrate_imu_static,
    estimate_odom_prior_from_db,
    evaluate_db_odometry_benchmark,
    merge_prior,
    update_prior_from_saved_map,
)
from plugins.pointcloud_slam_navigation import _constrain_degenerate_translation
from plugins.rgbd_fusion import InertialFilter, ShortTermFusion


def _pose_blob(x: float, y: float, yaw: float) -> bytes:
    c, s = math.cos(yaw), math.sin(yaw)
    mat = np.array([[c, -s, 0.0, x], [s, c, 0.0, y], [0.0, 0.0, 1.0, 0.0]], dtype='<f4')
    return mat.tobytes()


def _mat_pack(arr: np.ndarray, kind: int) -> bytes:
    raw = np.ascontiguousarray(arr)
    return zlib.compress(raw.tobytes()) + struct.pack('<iii', 1, int(raw.size), int(kind))


def _make_synthetic_db(path: Path, *, scale_vx: float = 1.08, yaw_bias: float = 0.02):
    # Ground-truth path: straight east for 12 steps, then gentle turn + move.
    opt_poses = []
    raw_poses = []
    ox = oy = oyaw = 0.0
    rx = ry = ryaw = 0.0
    dt = 0.5
    for i in range(24):
        opt_poses.append((ox, oy, oyaw))
        raw_poses.append((rx, ry, ryaw))
        vx = 0.40
        wz = 0.0 if i < 12 else 0.25
        # True (optimized) step
        ox += vx * dt * math.cos(oyaw)
        oy += vx * dt * math.sin(oyaw)
        oyaw += wz * dt
        # Biased / mis-scaled raw odometry step (so opt = scale_vx * raw_vx)
        raw_vx = vx / scale_vx
        raw_wz = wz - yaw_bias
        rx += raw_vx * dt * math.cos(ryaw)
        ry += raw_vx * dt * math.sin(ryaw)
        ryaw += raw_wz * dt

    with sqlite3.connect(path) as conn:
        conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY, stamp REAL, pose BLOB)')
        conn.execute('CREATE TABLE Admin(opt_ids BLOB, opt_poses BLOB)')
        for idx, (x, y, yaw) in enumerate(raw_poses, start=1):
            conn.execute('INSERT INTO Node(id, stamp, pose) VALUES (?, ?, ?)',
                         (idx, float(idx) * dt, _pose_blob(x, y, yaw)))
        ids = np.arange(1, len(opt_poses) + 1, dtype='<i4')
        pose_mats = np.concatenate(
            [np.frombuffer(_pose_blob(x, y, yaw), dtype='<f4') for x, y, yaw in opt_poses]
        )
        conn.execute('INSERT INTO Admin(opt_ids, opt_poses) VALUES (?, ?)',
                     (_mat_pack(ids, 4), _mat_pack(pose_mats, 5)))


def test_constrain_degenerate_translation_suppresses_corridor_slip():
    # Straight east-west hallway: normals all point along Y axis.
    hall_normals = np.tile(np.array([[0.0, 1.0]]), (20, 1))
    weights = np.ones(20)
    dp = np.array([0.35, 0.12])
    proj, deg = _constrain_degenerate_translation(hall_normals, weights, dp)
    assert deg is True
    assert math.isclose(proj[0], 0.0, abs_tol=1e-9)
    assert math.isclose(proj[1], 0.12, abs_tol=1e-9)

    # Corner scene: orthogonal normals preserve full 2D correction.
    corner_normals = np.vstack([
        np.tile(np.array([[0.0, 1.0]]), (10, 1)),
        np.tile(np.array([[1.0, 0.0]]), (10, 1)),
    ])
    proj_c, deg_c = _constrain_degenerate_translation(corner_normals, weights, dp)
    assert deg_c is False
    np.testing.assert_allclose(proj_c, dp)


def test_calibrate_imu_static_recovers_bias_and_sigma():
    rng = np.random.default_rng(7)
    n = 400
    dt = 0.01
    true_bg = np.array([0.012, -0.008, 0.005])
    true_ba = np.array([0.08, -0.05, 0.10])
    gyro = true_bg + rng.normal(0.0, 0.006, size=(n, 3))
    accel = np.array([0.0, 0.0, 9.80665]) + true_ba + rng.normal(0.0, 0.05, size=(n, 3))
    res = calibrate_imu_static(gyro, accel, dt)
    np.testing.assert_allclose(res['imu_bg'], true_bg, atol=0.003)
    assert 0.004 <= res['imu_sigma_w'] <= 0.010
    assert 0.035 <= res['imu_sigma_a'] <= 0.075
    assert res['gyro_bias_instability'] is not None


def test_calibrate_cam_imu_time_offset_recovers_37ms_delay():
    dt = 0.005
    t_imu = np.arange(0.0, 10.0, dt)
    # Multi-frequency yaw excitation.
    true_signal = lambda t: 0.8 * np.sin(2.0 * math.pi * 0.45 * t) + 0.5 * np.sin(2.0 * math.pi * 1.1 * t)
    imu_wz = true_signal(t_imu)
    true_delay = 0.037  # camera timestamp lags IMU by +37 ms
    t_cam = np.arange(0.0, 10.0, 0.033)
    cam_wz = true_signal(t_cam - true_delay)
    res = calibrate_cam_imu_time_offset(t_cam, cam_wz, t_imu, imu_wz, max_offset_s=0.10)
    assert res['valid'] is True
    assert res['correlation'] > 0.95
    assert abs(res['cam_imu_time_offset_s'] - true_delay) <= 0.003


def test_estimate_prior_and_benchmark_from_db_and_persist_store(tmp_path):
    db = tmp_path / '0.db'
    _make_synthetic_db(db, scale_vx=1.08, yaw_bias=0.02)

    est = estimate_odom_prior_from_db(db)
    assert est['valid'] is True
    assert math.isclose(est['external_scale'][0], 1.08, abs_tol=0.015)
    assert math.isclose(est['external_bias'][5], 0.02, abs_tol=0.005)

    bench = evaluate_db_odometry_benchmark(db)
    assert bench['valid'] is True
    assert bench['ate_rmse_m'] > 0.05
    assert bench['rpe_trans_rmse_m'] > 0.005
    assert bench['estimated_prior'] is not None

    prior_dir = tmp_path / 'priors'
    merged = update_prior_from_saved_map(db, prior_dir=prior_dir, key='tianyi', map_id='m1')
    assert merged is not None and merged['updates'] == 1
    store = OdometryPriorStore(prior_dir)
    loaded = store.load('tianyi')
    assert loaded is not None
    assert math.isclose(loaded['external_scale'][0], 1.08, abs_tol=0.015)

    # EMA merge + corrupt file resilience.
    m2 = merge_prior(loaded, {'external_scale': [1.0, 1, 1, 1, 1, 1], 'external_bias': [0, 0, 0, 0, 0, 0.0]}, alpha=0.5)
    assert 1.02 <= m2['external_scale'][0] <= 1.06
    (prior_dir / 'bad.json').write_text('{broken json')
    assert store.load('bad') is None


def test_runtime_prior_warm_start_hooks():
    # ExternalMotionLearner warm-start
    learner = ExternalMotionLearner(enabled=True)
    assert learner.load_prior([1.10, 1, 1, 1, 1, 1.05], [0, 0, 0, 0, 0, 0.02]) is True
    assert learner.prior_loaded is True
    corr = learner.corrected_velocity([0.5, 0, 0, 0, 0, 0.2])
    assert math.isclose(corr[0], 0.55, abs_tol=1e-6)
    assert math.isclose(corr[5], 0.23, abs_tol=1e-6)

    # InertialFilter custom noise profile
    pose = {'position': [0.0, 0.0, 0.0], 'quaternion': [0.0, 0.0, 0.0, 1.0]}
    f_low = InertialFilter(0, pose, [0, 0, 0], [0, 0, 9.80665], [0, 0, 0], [0, 0, 0],
                           noise_profile={'sigma_a': 0.05, 'sigma_w': 0.005})
    f_high = InertialFilter(0, pose, [0, 0, 0], [0, 0, 9.80665], [0, 0, 0], [0, 0, 0],
                            noise_profile={'sigma_a': 0.50, 'sigma_w': 0.05})
    f_low.propagate(0.02, [0, 0, 0], [0, 0, 9.80665])
    f_high.propagate(0.02, [0, 0, 0], [0, 0, 9.80665])
    assert f_high.P[3, 3] > f_low.P[3, 3]

    # ShortTermFusion accepts offline_prior cleanly
    fusion = ShortTermFusion(
        'seg', 'cam', 'host', np.eye(3),
        offline_prior={'imu_sigma_a': 0.22, 'imu_sigma_w': 0.015, 'cam_imu_time_offset_s': 0.025},
    )
    assert fusion._noise_profile == {'sigma_a': 0.22, 'sigma_w': 0.015}
    assert fusion._imu_time_offset_ns == 25_000_000


def test_load_offline_prior_default_dir_and_explicit_opt_out(tmp_path, monkeypatch):
    from plugins import odometry_offline_calib as mod

    prior_dir = tmp_path / 'odometry_priors'
    OdometryPriorStore(prior_dir).save('default', {
        'external_scale': [1.05, 1, 1, 1, 1, 1.0],
        'external_bias': [0, 0, 0, 0, 0, 0.01],
    })
    monkeypatch.setattr(mod, 'DEFAULT_PRIOR_DIR', str(prior_dir))
    monkeypatch.delenv('MOTUS_ODOM_PRIOR_DIR', raising=False)

    loaded = mod.load_offline_prior({})
    assert loaded is not None and math.isclose(loaded['external_scale'][0], 1.05, abs_tol=1e-6)
    assert mod.load_offline_prior({'offline_prior': None}) is None
