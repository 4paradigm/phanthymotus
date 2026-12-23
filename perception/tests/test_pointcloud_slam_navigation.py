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


def test_sparse_new_view_retries_cold_search_without_waiting_for_half_a_window(tmp_path, monkeypatch):
    engine, body, saved = _fixture(tmp_path, monkeypatch)
    for i in range(1, 23):
        stamp = i * 100_000_000
        result = engine.observe(stamp, body, np.eye(4))
    assert result['status'] == 'searching' and result['global_inlier_fraction'] == 0.

    # A fast stream keeps the usual search cadence, and elapsed time alone
    # cannot turn another stationary view into evidence.
    for delay, x in [(900_000_000, 1.), (3_000_000_000, 0.)]:
        pose = navigation._planar(x, 0., 0.)
        result = engine.observe(stamp + delay, navigation._transform(body, np.linalg.inv(pose)), pose)
        assert 'global_inlier_fraction' not in result

    pose = navigation._planar(1., 0., 0.)
    result = engine.observe(stamp + 6_000_000_000, navigation._transform(body, np.linalg.inv(pose)), pose)
    assert result['status'] == 'localized'
    np.testing.assert_allclose(result['pose'], saved @ pose, atol=.04)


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


@pytest.mark.parametrize('already_localized', [False, True])
def test_partial_current_scan_only_supports_continued_tracking(tmp_path, monkeypatch, already_localized):
    engine, body, _ = _fixture(tmp_path, monkeypatch)
    good_scans = 22 if already_localized else 21
    for stamp in range(1, good_scans + 1):
        step = navigation._planar((stamp - 22) * .025, 0., 0.)
        engine.observe(stamp, navigation._transform(body, np.linalg.inv(step)), step)
    # Part of the doorway view no longer agrees with the saved room.
    scan = body.copy()
    scan[-240:, 0] += 1.
    result = engine.observe(good_scans + 1, scan, np.eye(4))
    assert .64 <= result['inlier_fraction'] < .78
    if already_localized:
        assert result['status'] == 'localized' and result['pose'] is not None
        return
    assert result['global_inlier_fraction'] >= .78
    assert result['global_inlier_fraction'] - result['alternative_fraction'] >= .12
    assert result['status'] == 'searching' and result['pose'] is None
    assert result['last_match_stamp_ns'] is None


def test_equal_saved_geometry_at_distinct_locations_remains_unlocalized(tmp_path, monkeypatch):
    engine, scan, _ = _fixture(tmp_path, monkeypatch, repeated=True)
    result, odom = _observe_window(engine, scan)
    assert result['global_inlier_fraction'] > .95
    assert result['alternative_fraction'] > .95
    assert result['status'] == 'searching'
    assert result['pose'] is None
    assert result['last_match_stamp_ns'] is None

    moved = navigation._planar(1., 0., 0.)
    result = engine.observe(3_000_000_022, navigation._transform(scan, np.linalg.inv(moved)), odom @ moved)
    assert result['global_inlier_fraction'] > .95 and result['alternative_fraction'] > .95
    assert result['pose'] is None and result['last_match_stamp_ns'] is None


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


def test_long_gap_needs_continuously_stationary_odometry_and_new_geometry(tmp_path, monkeypatch):
    engine, scan, saved = _fixture(tmp_path, monkeypatch)
    result, odom = _observe_window(engine, scan)
    assert result['status'] == 'localized'
    resumed = 20_000_000_000
    assert engine.observe(resumed, scan + [0, 0, 5], odom, stationary_since_ns=22)['pose'] is None
    result = engine.observe(resumed + 1, scan, odom, stationary_since_ns=22)
    np.testing.assert_allclose(result['pose'], saved, atol=.035)

    # The robot may have left and come back between these identical endpoint poses.
    for stamp in range(resumed + 2, resumed + 30):
        assert engine.observe(stamp + 20_000_000_000, scan, odom,
                              stationary_since_ns=resumed + 2)['pose'] is None


def test_cold_reacquisition_excludes_views_from_before_the_gap(tmp_path, monkeypatch):
    engine, scan, _ = _fixture(tmp_path, monkeypatch)
    _, odom = _observe_window(engine, scan)
    for stamp in range(23, 44):
        step = navigation._planar((stamp - 22) * .035, 0, 0)
        cloud = navigation._transform(scan, np.linalg.inv(step))
        assert engine.observe(stamp, cloud, odom @ step)['status'] == 'localized'
    for stamp in range(20_000_000_000, 20_000_000_030):
        assert engine.observe(stamp, cloud, odom @ step)['pose'] is None


def test_cold_start_does_not_combine_views_across_an_unobserved_gap(tmp_path, monkeypatch):
    engine, scan, _ = _fixture(tmp_path, monkeypatch)
    for stamp in range(1, 22):
        step = navigation._planar((stamp-22) * .025, 0., 0.)
        assert engine.observe(stamp, navigation._transform(scan, np.linalg.inv(step)), step)['pose'] is None
    assert engine.observe(20_000_000_000, scan, np.eye(4))['pose'] is None


@pytest.fixture
def similar_locations(tmp_path, monkeypatch):
    _, first, saved = _fixture(tmp_path, monkeypatch, repeated=True)
    # Both locations have the same three walls. Each also has unique landmarks.
    second = first.copy()
    second[570:, :2] = -second[570:, :2]
    database = tmp_path / 'map.db'
    with sqlite3.connect(database) as db:
        raw = (second - [.25, -.10, .30]).astype('<f4')
        db.execute('UPDATE Data SET scan=? WHERE id=2', (_blob(raw, len(raw), 21),))
    return navigation.SavedMapNavigation(database), first, second, saved


@pytest.mark.parametrize('after_loss', [False, True])
def test_ambiguous_early_retry_preserves_regular_search(similar_locations, after_loss):
    engine, first, second, expected = similar_locations
    start = 100_000_000_000
    body = first
    if after_loss:
        _observe_window(engine, first)
        body = second
        expected = expected.copy()
        expected[0, 3] += 12.
    for i in range(1, 34):
        moved = i >= 23
        step = navigation._planar(1. if moved else 0., 0., 0.)
        stamp = start + (i-1)*100_000_000 + (3_000_000_000 if moved else 0)
        scan = body[:570] if i <= 23 else body
        result = engine.observe(stamp, navigation._transform(scan, np.linalg.inv(step)), step,
                                odom_gap_stamp_ns=start if after_loss else None)
        if i == 23:
            assert result['alternative_fraction'] > .95 and result['pose'] is None
        if i < 33:
            assert result['pose'] is None
    # Eleven real observations after the regular search, the landmarks now distinguish the site.
    np.testing.assert_allclose(result['pose'], expected @ step, atol=.06)


def test_unobserved_relocation_rejects_shared_wall_then_finds_new_location(similar_locations):
    engine, first, second, saved = similar_locations
    result, odom = _observe_window(engine, first)
    np.testing.assert_allclose(result['pose'], saved, atol=.035)
    gap = 12_000_000_000
    assert engine.observe(gap, first[:570], odom, odom_gap_stamp_ns=gap)['pose'] is None
    for frame in range(1, 23):
        step = navigation._planar(frame * .025, 0., 0.)
        scan = navigation._transform(second, np.linalg.inv(step))
        result = engine.observe(gap + frame * 100_000_000, scan, odom @ step, odom_gap_stamp_ns=gap)
        if result['pose'] is not None:
            break
    expected = saved.copy()
    expected[0, 3] += 12.
    np.testing.assert_allclose(result['pose'], expected @ step, atol=.06)


@pytest.mark.parametrize('previously_localized', [False, True])
def test_each_odom_gap_excludes_pre_gap_views_from_global_search(similar_locations, previously_localized):
    engine, first, second, _ = similar_locations
    gap = None
    stamp = 1_000_000_000
    if previously_localized:
        result, _ = _observe_window(engine, first)
        assert result['status'] == 'localized'
        stamp += 12_000_000_000
        gap = stamp
        assert engine.observe(stamp, first[:570], np.eye(4), odom_gap_stamp_ns=gap)['pose'] is None
    count = 20 if previously_localized else 21
    for frame in range(count):
        stamp += 100_000_000
        step = navigation._planar((frame + 1 - count) * .03, 0., 0.)
        scan = navigation._transform(first, np.linalg.inv(step))
        assert engine.observe(stamp, scan, step, odom_gap_stamp_ns=gap)['pose'] is None

    # After the unobserved move, only the common walls of the other
    # location are visible. The 21 old views cannot supply its missing evidence.
    stamp += 12_000_000_000
    assert engine.observe(stamp, second[:570], np.eye(4), odom_gap_stamp_ns=stamp)['pose'] is None


def test_global_relocalization_rejects_occupied_and_unknown_cells():
    engine = object.__new__(navigation.SavedMapNavigation)
    data = np.full((20, 20), -1, dtype=np.int8)
    data[5:15, 5:15] = 0
    data[10, 10] = 100
    engine.grid = dict(width=20, height=20, origin_x=0., origin_y=0., resolution=.1, data=data)
    assert engine._in_free_space(navigation._planar(.75, .75, 0.)) is True
    assert engine._in_free_space(navigation._planar(1.05, 1.05, 0.)) is False  # occupied cell (10, 10)
    assert engine._in_free_space(navigation._planar(.15, .15, 0.)) is False    # unknown cell (1, 1)
    assert engine._in_free_space(navigation._planar(-1.0, .75, 0.)) is False   # out of bounds


def test_rigid_rejects_non_orthogonal_or_reflection_matrices():
    from plugins.pointcloud_slam_transforms import rigid
    assert rigid(np.eye(4)).shape == (4, 4)
    with pytest.raises(ValueError):
        rigid(np.diag([2., 1., 1., 1.]))   # non-orthogonal scale
    with pytest.raises(ValueError):
        rigid(np.diag([-1., 1., 1., 1.]))  # reflection (det = -1)
    bad_bottom = np.eye(4)
    bad_bottom[3, 0] = 1.
    with pytest.raises(ValueError):
        rigid(bad_bottom)


@pytest.mark.parametrize('kwargs,expected', [
    # Tianyi live stationary case with RANSAC-verified visuals: 92.7% inliers, 6.7cm median, 12 visual inliers
    (dict(score=.927, rival=.85, med_err=.067, has_visual_query=True, moved_parallax=False, best_vm=12, rival_vm=2), True),
    # Stationary with weak visuals & small margin (look-alike corridor) stays rejected to prevent false locks
    (dict(score=.88, rival=.84, med_err=.070, has_visual_query=True, moved_parallax=False, best_vm=7, rival_vm=4), False),
    # Stationary with very strong unique geometry (margin >= 0.08) locks even when lighting suppresses ORB matches
    (dict(score=.91, rival=.82, med_err=.065, has_visual_query=True, moved_parallax=False, best_vm=2, rival_vm=1), True),
    # Strong RANSAC visual confirmation locks even with moderate geometry
    (dict(score=.74, rival=.73, med_err=.090, has_visual_query=True, moved_parallax=False, best_vm=16, rival_vm=5), True),
    # Truly ambiguous symmetric corridor (tied geometry + weak/tied visuals) stays rejected
    (dict(score=.92, rival=.92, med_err=.065, has_visual_query=True, moved_parallax=False, best_vm=4, rival_vm=4), False),
    (dict(score=.84, rival=.84, med_err=.075, has_visual_query=True, moved_parallax=False, best_vm=8, rival_vm=8), False),
    # Excessive median error stays rejected
    (dict(score=.93, rival=.70, med_err=.12, has_visual_query=True, moved_parallax=False, best_vm=25, rival_vm=0), False),
    # Scan-only mode preserves strict parallax + 0.12 uniqueness contract
    (dict(score=.95, rival=.50, med_err=.05, has_visual_query=False, moved_parallax=False), False),
    (dict(score=.96, rival=.95, med_err=.05, has_visual_query=False, moved_parallax=True), False),
    (dict(score=.90, rival=.75, med_err=.06, has_visual_query=False, moved_parallax=True), True),
])
def test_accept_global_match_enables_autonomous_stationary_lock_without_symmetric_aliasing(kwargs, expected):
    assert navigation._accept_global_match(**kwargs) is expected


def test_gpu_visual_match_counts_ignores_adjacent_same_place_keyframe_runner_ups():
    from types import SimpleNamespace as NS

    kf_poses = [
        navigation._planar(0.0, 0.0, 0.0),   # kf 0: target pose
        navigation._planar(0.5, 0.1, 0.05),  # kf 1: adjacent overlapping keyframe (<2.5m, <50deg)
        navigation._planar(8.0, 0.0, 0.0),   # kf 2: distant corridor keyframe (>=2.5m)
    ]
    kf_idx = np.array([0, 1, 2], dtype=np.int32)
    pairs = [
        # Overlapping same-place runner-up in kf 1 must NOT suppress kf 0
        [NS(trainIdx=0, distance=20.), NS(trainIdx=1, distance=22.)],
        # Distant runner-up in kf 2 with close distance MUST still fail 0.75 Lowe ratio
        [NS(trainIdx=0, distance=20.), NS(trainIdx=2, distance=22.)],
        # Distant runner-up in kf 2 with much larger distance passes 0.75 Lowe ratio
        [NS(trainIdx=0, distance=20.), NS(trainIdx=1, distance=22.), NS(trainIdx=2, distance=40.)],
        # Match exceeding _GPU_CROSS_KF_MAX_DIST is rejected
        [NS(trainIdx=0, distance=45.), NS(trainIdx=2, distance=90.)],
    ]
    counts = navigation._gpu_visual_match_counts(pairs, kf_idx, kf_poses)
    assert counts.tolist() == [2, 0, 0]


def test_saved_navigation_relaxes_inplace_turn_dyaw_and_keeps_translation_bound():
    import threading
    import time
    from types import SimpleNamespace
    from plugins import pointcloud_slam_navigation_ros as ros

    node = ros.SavedNavigationNode('', dict(map_id='m', revision=1, segment_id='s'), [], threading.Event())
    node._stream = SimpleNamespace(max_age_s=2.)
    try:
        now = time.monotonic()
        eye = np.eye(4)

        def pose_with(x, yaw_deg):
            c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
            m = np.eye(4)
            m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
            m[0, 3] = x
            return m

        # In-place ~112 deg turn (Bumi 12:34:02: dist=0.14 m, age_odom=0.0 s) stays localized.
        node._anchor = (1_000_000_000, eye, eye, now)
        node._latest = (1_200_000_000, pose_with(.14, 112.), 'body', now)
        node._publish_current()
        assert node.status()['state'] == 'localized'

        # Up to 170 deg with fresh odom stays localized.
        node._anchor = (1_000_000_000, eye, eye, now)
        node._latest = (1_200_000_000, pose_with(.10, 170.), 'body', now)
        node._publish_current()
        assert node.status()['state'] == 'localized'

        # Full 180 deg U-turn with fresh odom stays localized.
        node._anchor = (1_000_000_000, eye, eye, now)
        node._latest = (1_200_000_000, pose_with(.10, 178.), 'body', now)
        node._publish_current()
        assert node.status()['state'] == 'localized'

        # With stale odom (>= 0.3 s), stricter 120 deg yaw bound applies.
        node._anchor = (1_000_000_000, eye, eye, now - 0.5)
        node._latest = (1_200_000_000, pose_with(.30, 125.), 'body', now - 0.5)
        node._publish_current()
        assert node.status()['state'] == 'lost'

        # Stale odom (age_odom >= 0.3 s) keeps stricter 120 deg yaw bound even in-place.
        node._anchor = (1_000_000_000, eye, eye, now)
        node._latest = (1_200_000_000, pose_with(.10, 125.), 'body', now - 0.5)
        node._publish_current()
        assert node.status()['state'] == 'lost'
    finally:
        node.close()


def test_dynamic_max_keyframes_scales_with_map_size():
    from plugins.pointcloud_slam_navigation import (
        _MAX_VISUAL_KEYFRAMES, _MIN_VISUAL_KEYFRAMES, _dynamic_max_keyframes, _planar,
    )

    assert _dynamic_max_keyframes([]) == _MIN_VISUAL_KEYFRAMES
    small = [_planar(float(i % 4), float(i // 4), 0.0) for i in range(16)]
    assert _dynamic_max_keyframes(small) == _MIN_VISUAL_KEYFRAMES

    # Large multi-room floor (~20m x 15m, 409 distinct viewpoints): keeps all viewpoints.
    floor_5f = [_planar(float((i % 20) * 1.0), float((i // 20) * 0.75), 0.0) for i in range(409)]
    budget_5f = _dynamic_max_keyframes(floor_5f)
    assert budget_5f >= 409
    assert budget_5f <= _MAX_VISUAL_KEYFRAMES

    # Huge warehouse: bounded by _MAX_VISUAL_KEYFRAMES.
    huge = [_planar(float((i % 50) * 1.0), float((i // 50) * 1.0), 0.0) for i in range(1500)]
    assert _dynamic_max_keyframes(huge) == _MAX_VISUAL_KEYFRAMES


def test_visual_keyframes_disk_cache_roundtrip(tmp_path, monkeypatch):
    import sqlite3
    from types import SimpleNamespace
    from plugins import pointcloud_slam_navigation as nav_mod

    db = tmp_path / 'map.db'
    fake_poses = {}
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE Data(id INTEGER PRIMARY KEY, image BLOB)')
        for nid in (1, 2, 3):
            pose = np.eye(4, dtype=float)
            pose[0, 3] = float(nid * 2.0)
            fake_poses[nid] = pose
            conn.execute('INSERT INTO Data(id, image) VALUES (?, ?)', (nid, f'img{nid}'.encode()))

    monkeypatch.setattr(nav_mod, '_optimized_poses', lambda conn: fake_poses)

    decode_calls = []

    class _FakeOrb:
        def detectAndCompute(self, gray, mask):
            des = np.full((12, 32), int(gray[0, 0]), dtype=np.uint8)
            return [], des

    def _imdecode(buf, flag):
        decode_calls.append(bytes(buf))
        val = int(bytes(buf)[-1])
        return np.full((64, 64), val, dtype=np.uint8)

    fake_cv2 = SimpleNamespace(imdecode=_imdecode, IMREAD_GRAYSCALE=0, COLOR_BGR2GRAY=0)
    orb = _FakeOrb()

    first = nav_mod._visual_keyframes(db, fake_cv2, orb)
    assert len(first) == 3
    assert len(decode_calls) == 3
    assert db.with_suffix('.vkf.npz').is_file()

    # Second load hits .vkf.npz cache without calling imdecode again.
    second = nav_mod._visual_keyframes(db, fake_cv2, orb)
    assert len(second) == 3
    assert len(decode_calls) == 3
    for k1, k2 in zip(first, second):
        assert np.allclose(k1[0], k2[0])
        assert np.array_equal(k1[1], k2[1])
        assert np.allclose(k1[2], k2[2])


def test_reference_levels_each_node_z_independently_of_global_z_drift(tmp_path, monkeypatch):
    import sqlite3
    from plugins import pointcloud_slam_navigation as nav_mod

    db = tmp_path / 'zdrift.db'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE Data(id INTEGER PRIMARY KEY, scan BLOB, scan_info BLOB)')
        for nid in (1, 2, 3):
            conn.execute('INSERT INTO Data(id, scan, scan_info) VALUES (?, ?, ?)',
                         (nid, f's{nid}'.encode(), b'x' * 40))

    # Node 1 at z=0.0, nodes 2 & 3 drifted to z=-1.6 (median height=-1.6).
    p1 = np.eye(4, dtype=float)
    p2 = np.eye(4, dtype=float); p2[:3, 3] = [10.0, 0.0, -1.6]
    p3 = np.eye(4, dtype=float); p3[:3, 3] = [20.0, 0.0, -1.6]
    monkeypatch.setattr(nav_mod, '_optimized_poses', lambda conn: {1: p1, 2: p2, 3: p3})
    monkeypatch.setattr(nav_mod, '_matrix', lambda blob: np.eye(4, dtype=float))
    # Every node observes a wall point at body z=1.0.
    monkeypatch.setattr(nav_mod, '_unpack', lambda blob: np.array([[2.0, 0.0, 1.0]], dtype=np.float32))

    ref, height = nav_mod._reference(db)
    assert height == pytest.approx(-1.6)
    # All three nodes' wall points must stay at local body z=1.0 (not shifted +1.6m to z=2.6!).
    assert len(ref) == 3
    assert np.allclose(ref[:, 2], 1.0, atol=1e-4)
