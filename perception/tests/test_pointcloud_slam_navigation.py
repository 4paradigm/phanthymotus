"""Global relocalization uses only the selected segment's optimized coordinates."""
import math
import sqlite3
import struct
import zlib

import numpy as np
import pytest

from plugins import pointcloud_slam_navigation as navigation


def _blob(data, cols, kind):
    return zlib.compress(data.tobytes()) + struct.pack('<iii', 1, cols, kind)


def _fixture(tmp_path, monkeypatch, repeated=False):
    pytest.importorskip('cv2')
    rng = np.random.RandomState(741)
    points = []
    for x, y, height in [(-2.1, -1.3, .8), (.2, -2.2, 1.7), (2.7, 1.4, 2.5),
                         (-.9, 2.8, 1.3), (1.1, -.3, 2.8), (-2.8, .3, 2.1)]:
        width, z = rng.uniform(-.5, .5, 190), rng.uniform(.25, height, 190)
        points.append(np.column_stack((x + width, y + .15*width, z)))
    body = np.vstack(points)
    saved = navigation._planar(2.4, -3.7, math.radians(40))
    saved[2, 3] = .35
    poses = [saved]
    if repeated:
        other = saved.copy()
        other[0, 3] += 12.
        poses.append(other)
    database = tmp_path / 'map.db'
    with sqlite3.connect(database) as db:
        db.executescript('CREATE TABLE Admin(opt_ids BLOB, opt_poses BLOB);'
                         'CREATE TABLE Data(id INTEGER, scan BLOB, scan_info BLOB);')
        ids = np.arange(1, len(poses) + 1, dtype='<i4')
        matrices = np.asarray([p[:3] for p in poses], dtype='<f4')
        db.execute('INSERT INTO Admin VALUES(?,?)', (_blob(ids, len(ids), 4),
                                                      _blob(matrices, matrices.size, 5)))
        mount = np.eye(4)
        mount[:3, 3] = [.25, -.10, .30]
        raw = (body - mount[:3, 3]).astype('<f4')
        for node in ids.tolist():
            db.execute('INSERT INTO Data VALUES(?,?,?)',
                       (node, _blob(raw, len(raw), 21), bytes(28) + mount[:3].astype('<f4').tobytes()))
    # Native occupancy export is exercised separately. Keep these geometric tests ROS-free.
    monkeypatch.setattr(navigation, '_grid', lambda path: {})
    return navigation.SavedMapNavigation(database), body, saved


def _observe_window(engine, body):
    # The odometry origin is unrelated to the saved map.
    odom = navigation._planar(125., -40., math.radians(71))
    for stamp in range(1, 23):
        # A short approach ending at the reference viewpoint.
        step = navigation._planar((stamp-22) * .025, 0., 0.)
        result = engine.observe(stamp, navigation._transform(body, np.linalg.inv(step)), odom @ step)
        if stamp < 22:
            assert result['pose'] is None
    return result, odom


def test_stationary_views_do_not_independently_confirm_a_cold_start(tmp_path, monkeypatch):
    engine, body, _ = _fixture(tmp_path, monkeypatch)
    for stamp in range(1, 46):
        result = engine.observe(stamp, body, navigation._planar(.0001 * (stamp % 3), 0, 0))
        assert result['status'] == 'searching' and result['pose'] is None


def test_unknown_pose_projects_into_optimized_frame_and_requires_current_geometry(tmp_path, monkeypatch):
    engine, scan, saved = _fixture(tmp_path, monkeypatch)
    result, odom = _observe_window(engine, scan)
    assert result['status'] == 'localized'
    assert result['last_match_stamp_ns'] == 22
    np.testing.assert_allclose(result['pose'], saved, atol=.035)
    assert result['global_inlier_fraction'] - result['alternative_fraction'] >= .12

    delta = navigation._planar(.45, -.17, .14)
    moved_scan = navigation._transform(scan, np.linalg.inv(delta))
    moved = engine.observe(23, moved_scan, odom @ delta)
    np.testing.assert_allclose(moved['pose'], saved @ delta, atol=.04)
    assert engine.observe(23, moved_scan, odom @ delta)['pose'] is None
    # A current cloud that cannot match must suppress the projected pose.
    assert engine.observe(24, scan + [0, 0, 5.], odom)['pose'] is None
    assert engine.observe(25, scan, odom)['status'] == 'localized'
    engine.reset()
    assert engine.observe(26, scan, odom)['pose'] is None


def test_equal_saved_geometry_at_distinct_locations_remains_unlocalized(tmp_path, monkeypatch):
    engine, scan, _ = _fixture(tmp_path, monkeypatch, repeated=True)
    result, _ = _observe_window(engine, scan)
    assert result['global_inlier_fraction'] > .95
    assert result['alternative_fraction'] > .95
    assert result['status'] == 'searching'
    assert result['pose'] is None
    assert result['last_match_stamp_ns'] is None


def test_jump_discards_old_search_frames_before_allocating_correlation(tmp_path, monkeypatch):
    engine, scan, _ = _fixture(tmp_path, monkeypatch)
    for stamp in range(1, 22):
        engine.observe(stamp, scan, np.eye(4))
    distant = navigation._planar(1e9, -1e9, 0.)
    assert engine.observe(22, scan, distant)['pose'] is None


def test_native_grid_reads_only_and_rejects_excessive_cell_count(tmp_path):
    import shutil

    if not shutil.which('motus-saved-grid'):
        pytest.skip('requires the RTAB-Map saved-grid executable')
    database = tmp_path / 'grid.db'
    ground = np.array([[0., 0., 0.], [0., .5, 0.], [.5, .5, 0.]], dtype='<f4')
    obstacles = np.array([[1.2, 1.3, .7], [1.5, 1.5, .8]], dtype='<f4')
    ids = np.array([1, 2], dtype='<i4')
    matrices = np.array([np.eye(4)[:3], np.eye(4)[:3]], dtype='<f4')
    with sqlite3.connect(database) as db:
        db.executescript('CREATE TABLE Admin(opt_ids BLOB, opt_poses BLOB);'
                         'CREATE TABLE Info(parameters TEXT,time_enter TEXT);'
                         'CREATE TABLE Data(id INTEGER,ground_cells BLOB,obstacle_cells BLOB,'
                         'empty_cells BLOB,cell_size REAL,view_point_x REAL,view_point_y REAL,view_point_z REAL);')
        db.execute('INSERT INTO Admin VALUES(?,?)', (_blob(ids, 2, 4), _blob(matrices, matrices.size, 5)))
        for node in ids.tolist():
            db.execute('INSERT INTO Data VALUES(?,?,?,NULL,.05,0.,0.,0.)',
                       (node, _blob(ground, len(ground), 21), _blob(obstacles, len(obstacles), 21)))
    original = database.read_bytes()
    grid = navigation._grid(database)
    assert grid['data'].shape == (grid['height'], grid['width'])
    assert set(np.unique(grid['data'])) == {-1, 0, 100}
    assert database.read_bytes() == original

    matrices[1, :2, 3] = 300.
    with sqlite3.connect(database) as db:
        db.execute('UPDATE Admin SET opt_poses=?', (_blob(matrices, matrices.size, 5),))
    with pytest.raises(ValueError, match='16 million cells'):
        navigation._grid(database)
