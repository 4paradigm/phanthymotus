"""Saved-map snapshot rebuild from the finalized native RTAB-Map database."""
import sqlite3
import struct
import zlib

import numpy as np

from plugins import pointcloud_slam_snapshot as module


def _fallback(x=5.0, y=6.0, yaw=0.25, count=0):
    return struct.pack('<fffBI', x, y, yaw, 3, count)


def _cloud_blob(points):
    array = np.asarray(points, dtype='<f4').reshape(-1, 3)
    return zlib.compress(array.tobytes()) + struct.pack('<iii', 1, len(array), 21)


def _pose_blob(tx, ty, tz=0.0):
    matrix = np.eye(4)
    matrix[:3, 3] = [tx, ty, tz]
    return np.asarray(matrix[:3, :], dtype='<f4').tobytes()


def _database(path, nodes, links=()):
    connection = sqlite3.connect(path)
    connection.executescript('''
        CREATE TABLE Node(id INTEGER PRIMARY KEY, pose BLOB);
        CREATE TABLE Data(id INTEGER PRIMARY KEY, obstacle_cells BLOB,
                          ground_cells BLOB, scan BLOB, scan_info BLOB);
        CREATE TABLE Link(from_id INTEGER, to_id INTEGER);
    ''')
    for node_id, pose, obstacle, ground, scan, scan_info in nodes:
        connection.execute('INSERT INTO Node VALUES(?,?)', (node_id, pose))
        connection.execute('INSERT INTO Data VALUES(?,?,?,?,?)',
                           (node_id, obstacle, ground, scan, scan_info))
    connection.executemany('INSERT INTO Link VALUES(?,?)', links)
    connection.commit()
    connection.close()
    return str(path)


def _decode(packet):
    x, y, yaw, flags, count = struct.unpack('<fffBI', packet[:17])
    points = np.frombuffer(packet[17:], dtype='<f4').reshape(-1, 3)
    return x, y, yaw, flags, points


def test_rebuild_uses_linked_graph_nodes_and_keeps_marker(tmp_path):
    database = _database(tmp_path / 'native.db', [
        (1, _pose_blob(1, 0), _cloud_blob([[0, 0, 0], [0, 1, 0]]), None, None, None),
        (2, _pose_blob(2, 0), None, _cloud_blob([[0, 0, 0]]), None, None),
        # No link: this ignored frame was never part of the map and must not appear.
        (3, _pose_blob(3, 0), _cloud_blob([[0, 0, 5]]), None, None, None),
    ], links=[(1, 2)])
    packet = module.rebuild(database, max_points=100, fallback=_fallback())
    x, y, yaw, flags, points = _decode(packet)
    assert (x, y, yaw, flags) == (5.0, 6.0, 0.25, 3)
    assert len(points) == 3
    expected = np.array([[1, 0, 0], [1, 1, 0], [2, 0, 0]], dtype=float)
    for point in expected:
        assert np.min(np.linalg.norm(points - point, axis=1)) < 1e-5
    assert np.max(np.linalg.norm(points - np.array([3, 0, 5]), axis=1)) > 1


def test_saved_snapshot_does_not_flip_display_yaw_again(tmp_path):
    database = _database(tmp_path / 'native.db', [
        (1, _pose_blob(1, 2), _cloud_blob([[0, 0, 0]]), None, None, None),
    ], links=[(1, 1)])
    for display_yaw in (0.25, -0.25, 1.1, -1.1):
        fallback = _fallback(yaw=display_yaw)
        packet = module.rebuild(database, max_points=20, fallback=fallback)
        assert np.isclose(_decode(packet)[2], display_yaw, atol=1e-6)


def test_rebuild_falls_back_for_corrupt_or_empty_database(tmp_path):
    fallback = _fallback()
    missing = module.rebuild(str(tmp_path / 'missing.db'), max_points=100, fallback=fallback)
    assert missing == fallback
    empty = sqlite3.connect(tmp_path / 'empty.db')
    empty.close()
    assert module.rebuild(str(tmp_path / 'empty.db'), max_points=100, fallback=fallback) == fallback


def test_rebuild_respects_point_limit(tmp_path):
    points = [[i * 0.1, 0, 0] for i in range(100)]
    database = _database(tmp_path / 'native.db', [
        (1, _pose_blob(0, 0), _cloud_blob(points), None, None, None)], links=[])
    # A database with no graph link falls back; add a self link so the node is in-graph.
    connection = sqlite3.connect(database)
    connection.execute('INSERT INTO Link VALUES(1,1)')
    connection.commit()
    connection.close()
    packet = module.rebuild(database, max_points=40, fallback=_fallback())
    _, _, _, _, rebuilt = _decode(packet)
    assert len(rebuilt) == 40


def test_rebuild_uses_scan_and_local_transform_when_cells_are_absent(tmp_path):
    local = np.eye(4)
    scan_info = np.asarray([0.0] * 7 + list(local[:3, :].ravel()), dtype='<f4').tobytes()
    database = _database(tmp_path / 'native.db', [
        (1, _pose_blob(2, 0), None, None, _cloud_blob([[0, 1, 0]]), scan_info)],
        links=[(1, 1)])
    packet = module.rebuild(database, max_points=100, fallback=_fallback())
    _, _, _, _, points = _decode(packet)
    assert len(points) == 1
    assert np.allclose(points[0], [2, 1, 0], atol=1e-5)


def test_rebuilt_snapshot_preserves_typed_historical_heading(tmp_path):
    database = _database(tmp_path / 'native.db', [
        (1, _pose_blob(1, 2), _cloud_blob([[0, 0, 0]]), None, None, None),
    ], links=[(1, 1)])
    for flags in (15, 23, 39, 47):
        fallback = struct.pack('<fffBI', 5., 6., -.75, flags, 0)
        packet = module.rebuild(database, max_points=20, fallback=fallback)
        assert packet[:13] == fallback[:13]
        assert len(packet) == 29


def _optimized(database, poses, *, ids_blob=None):
    ids = np.asarray(list(poses), dtype='<i4')
    matrices = b''.join(poses.values())
    with sqlite3.connect(database) as connection:
        connection.execute('CREATE TABLE Admin(opt_ids BLOB, opt_poses BLOB)')
        connection.execute('INSERT INTO Admin VALUES(?,?)', (
            ids_blob if ids_blob is not None else zlib.compress(ids.tobytes()) + struct.pack('<iii', 1, len(ids), 4),
            zlib.compress(matrices) + struct.pack('<iii', 1, len(poses)*12, 5)))


def test_saved_loop_geometry_uses_optimized_poses_instead_of_raw_odometry(tmp_path):
    database = _database(tmp_path/'loop.db', [
        (1, _pose_blob(0, 0), _cloud_blob([[0, 0, 3]]), None, None, None),
        (2, _pose_blob(1, 0), _cloud_blob([[0, 0, 3]]), None, None, None),
    ], links=[(1, 2)])
    _optimized(database, {1: _pose_blob(0, 0), 2: _pose_blob(.02, 0)})
    place = dict(name='入口', node_id=2, node_offset=[.4, .2, 0.], x=1.4, y=.2, z=0.)
    packet = module.rebuild(database, max_points=100, fallback=_fallback(), places=[place])
    assert np.allclose([place['x'], place['y'], place['z']], [.42, .2, 0.])
    points = _decode(packet)[4]
    assert len(points) == 2
    assert np.max(points[:, 0])-np.min(points[:, 0]) < .03
    assert np.allclose(_decode(packet)[:2], [.02, 0.])
    assert _decode(packet)[3] & 32  # No axis convention was supplied.


def test_incomplete_optimized_graph_never_mixes_raw_and_optimized_coordinates(tmp_path):
    database = _database(tmp_path/'local.db', [
        (1, _pose_blob(50, 0), _cloud_blob([[0, 0, 3]]), None, None, None),
        (2, _pose_blob(60, 0), _cloud_blob([[0, 0, 3]]), None, None, None),
    ], links=[(1, 2)])
    _optimized(database, {2: _pose_blob(.1, 0)})
    points = _decode(module.rebuild(database, max_points=100, fallback=_fallback()))[4]
    assert len(points) == 1
    assert np.allclose(points[0], [.1, 0, 3])


def test_corrupt_optimized_graph_keeps_last_optimized_preview(tmp_path):
    database = _database(tmp_path/'bad.db', [
        (1, _pose_blob(50, 0), _cloud_blob([[0, 0, 3]]), None, None, None),
    ], links=[(1, 1)])
    _optimized(database, {1: _pose_blob(0, 0)}, ids_blob=b'corrupt')
    fallback = _fallback()
    assert module.rebuild(database, max_points=100, fallback=fallback) == fallback


def test_scan_fallback_reads_transform_after_seven_scan_metadata_floats(tmp_path):
    local = np.eye(4); local[:3, 3] = [1, 2, 3]
    scan_info = np.asarray([5., 100., 10., 0., 0., 0., 0.] + list(local[:3].ravel()), '<f4').tobytes()
    database = _database(tmp_path/'scan.db', [
        (1, _pose_blob(10, 20), None, None, _cloud_blob([[0, 1, 0]]), scan_info),
    ], links=[(1, 1)])
    points = _decode(module.rebuild(database, max_points=100, fallback=_fallback()))[4]
    assert np.allclose(points, [[11, 23, 3]])


def test_optimized_snapshot_updates_last_mapped_position_and_typed_heading(tmp_path):
    database=_database(tmp_path/'marker.db',[
        (1,_pose_blob(0,0),_cloud_blob([[0,0,3]]),None,None,None),
        (2,_pose_blob(1,0),_cloud_blob([[0,0,3]]),None,None,None)],links=[(1,2)])
    pose=np.eye(4);pose[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];pose[:2,3]=[.02,.03]
    _optimized(database,{1:_pose_blob(0,0),2:np.asarray(pose[:3],'<f4').tobytes()})
    fallback=struct.pack('<fffBI',5.,6.,.25,23,0)  # body heading, last mapped pose
    x,y,yaw,flags,_=_decode(module.rebuild(database,max_points=100,fallback=fallback))
    assert np.allclose([x,y],[.02,.03])
    assert np.isclose(yaw,-np.pi/2)
    assert flags==23


def test_rebuild_falls_back_to_3d_scan_when_reprocessed_cells_are_2d(tmp_path):
    """2D raytraced reprocess writes CV_32FC2 obstacle_cells (type=13) and no
    ground_cells; snapshot rebuild must ignore 2D cells and preserve 3D preview
    from Data.scan, clipping ceiling points above max_height_m only in non-optical frames."""
    cells_2d = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype='<f4')
    blob_2d = zlib.compress(cells_2d.tobytes()) + struct.pack('<iii', 1, len(cells_2d), 13)
    local = np.eye(4)
    scan_info = np.asarray([0.0] * 7 + list(local[:3, :].ravel()), dtype='<f4').tobytes()
    database = _database(tmp_path / 'grid2d.db', [
        (1, _pose_blob(1, 0), blob_2d, None,
         _cloud_blob([[0.5, 0.0, 0.2], [0.5, 0.0, 1.6], [0.5, 0.0, 2.6]]), scan_info),
    ], links=[(1, 1)])
    # Without max_height_m, all 3D scan points are retained.
    unclipped = _decode(module.rebuild(database, max_points=100, fallback=_fallback()))[4]
    assert len(unclipped) == 3
    assert np.allclose(sorted(unclipped[:, 2].tolist()), [0.2, 1.6, 2.6], atol=1e-5)

    # In body frame with max_height_m=2.0, ceiling point (z=2.6) is clipped.
    body_fallback = struct.pack('<fffBI', 5.0, 6.0, 0.25, 19, 0)  # flags & 16 => body
    clipped = _decode(module.rebuild(database, max_points=100, fallback=body_fallback, max_height_m=2.0))[4]
    assert len(clipped) == 2
    assert np.allclose(sorted(clipped[:, 2].tolist()), [0.2, 1.6], atol=1e-5)
    assert np.allclose(clipped[:, 0], [1.5, 1.5], atol=1e-5)

    # In camera_optical frame (flags & 8), Z is forward depth and must not be clipped.
    optical_fallback = struct.pack('<fffBI', 5.0, 6.0, 0.25, 11, 0)  # flags & 8 => camera_optical
    optical = _decode(module.rebuild(database, max_points=100, fallback=optical_fallback, max_height_m=2.0))[4]
    assert len(optical) == 3
    assert np.allclose(sorted(optical[:, 2].tolist()), [0.2, 1.6, 2.6], atol=1e-5)


def _cells_2d_blob(xy_points):
    arr = np.asarray(xy_points, dtype='<f4').reshape(-1, 2)
    return zlib.compress(arr.tobytes()) + struct.pack('<iii', 1, len(arr), 13)


def test_graph_nodes_excludes_gravity_self_links_on_unlinked_stationary_nodes(tmp_path):
    """Unlinked stationary nodes (weight=-1) with only Link.type=9 self-gravity links
    must NOT be treated as graph nodes when rebuilding snapshots."""
    path = tmp_path / 'gravity_links.db'
    with sqlite3.connect(path) as conn:
        conn.executescript('''
            CREATE TABLE Node(id INTEGER PRIMARY KEY, pose BLOB, weight INTEGER);
            CREATE TABLE Data(id INTEGER PRIMARY KEY, obstacle_cells BLOB,
                              ground_cells BLOB, scan BLOB, scan_info BLOB);
            CREATE TABLE Link(from_id INTEGER, to_id INTEGER, type INTEGER);
        ''')
        conn.execute('INSERT INTO Node VALUES(1,?,0)', (_pose_blob(0, 0),))
        conn.execute('INSERT INTO Node VALUES(2,?,0)', (_pose_blob(1, 0),))
        conn.execute('INSERT INTO Node VALUES(3,?,-1)', (_pose_blob(1, 0),))
        conn.execute('INSERT INTO Data VALUES(1,?,NULL,NULL,NULL)', (_cloud_blob([[0, 0, 1]]),))
        conn.execute('INSERT INTO Data VALUES(2,?,NULL,NULL,NULL)', (_cloud_blob([[0, 0, 1]]),))
        conn.execute('INSERT INTO Data VALUES(3,?,NULL,NULL,NULL)', (_cloud_blob([[9, 9, 9]]),))
        conn.executemany('INSERT INTO Link VALUES(?,?,?)', [
            (1, 2, 0),  # real neighbor link
            (1, 1, 9), (2, 2, 9), (3, 3, 9),  # gravity self-links on all nodes
        ])
    packet = module.rebuild(str(path), max_points=100, fallback=_fallback())
    points = _decode(packet)[4]
    assert len(points) == 2
    assert np.all(points[:, 0] < 5.0)


def test_rebuild_prunes_removed_obstacles_in_raytraced_2d_reprocessed_db_while_keeping_floor_and_walls(tmp_path):
    """When a previously seen obstacle at (2.0, 0.0) is removed and revisited with
    raytraced empty_cells (Grid/3D=false, Grid/RayTracing=true), rebuild() must strip
    the ghost 3D box from Data.scan while retaining floor points and static wall points."""
    path = tmp_path / 'revisited_2d.db'
    local = np.eye(4)
    scan_info = np.asarray([0.0] * 7 + list(local[:3, :].ravel()), dtype='<f4').tobytes()
    floor_pts = [[1.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.0, 0.0, 0.0]]
    wall_pts = [[4.0, 0.0, 0.0], [4.0, 0.0, 0.6], [4.0, 0.0, 1.4]]
    box_pts = [[2.0, 0.0, 0.4], [2.0, 0.0, 0.8]]
    scan_with_box = _cloud_blob(floor_pts + box_pts + wall_pts)
    scan_clear = _cloud_blob(floor_pts + wall_pts)
    # Use a pitched pose (15 deg pitch) on revisit nodes to verify 2D cell yaw projection.
    pitch = np.radians(15.0)
    pitched = np.eye(4)
    pitched[:3, :3] = [[np.cos(pitch), 0.0, np.sin(pitch)],
                       [0.0, 1.0, 0.0],
                       [-np.sin(pitch), 0.0, np.cos(pitch)]]
    pitched_blob = np.asarray(pitched[:3, :], dtype='<f4').tobytes()

    with sqlite3.connect(path) as conn:
        conn.executescript('''
            CREATE TABLE Node(id INTEGER PRIMARY KEY, pose BLOB, weight INTEGER);
            CREATE TABLE Data(id INTEGER PRIMARY KEY, obstacle_cells BLOB, ground_cells BLOB,
                              empty_cells BLOB, cell_size REAL, scan BLOB, scan_info BLOB);
            CREATE TABLE Link(from_id INTEGER, to_id INTEGER, type INTEGER);
            CREATE TABLE Info(parameters TEXT, time_enter TEXT);
        ''')
        conn.execute(
            'INSERT INTO Info VALUES(?, ?)',
            ('GridGlobal/ProbHit:0.70;GridGlobal/ProbMiss:0.35;'
             'GridGlobal/ProbClampingMax:0.85;GridGlobal/ProbClampingMin:0.15;'
             'GridGlobal/OccupancyThr:0.5', '2026-12-21'),
        )
        # Nodes 1..5 see the box at (2.0, 0.0) (saturates log-odds to ProbClampingMax=0.85) + wall at (4.0, 0.0).
        for nid in range(1, 6):
            conn.execute('INSERT INTO Node VALUES(?,?,0)', (nid, _pose_blob(0, 0)))
            conn.execute(
                'INSERT INTO Data VALUES(?,?,?,?,?,?,?)',
                (nid, _cells_2d_blob([[2.0, 0.0], [4.0, 0.0]]), _cells_2d_blob([[1.0, 0.0], [1.5, 0.0]]),
                 _cells_2d_blob([[1.5, 0.0]]), 0.08, scan_with_box, scan_info),
            )
        # Nodes 6..8 revisit after box is removed: 3 raytraced empty observations flip (2.0, 0.0) to FREE!
        for nid in range(6, 9):
            conn.execute('INSERT INTO Node VALUES(?,?,0)', (nid, pitched_blob))
            conn.execute(
                'INSERT INTO Data VALUES(?,?,?,?,?,?,?)',
                (nid, _cells_2d_blob([[4.0, 0.0]]), _cells_2d_blob([[1.0, 0.0], [2.0, 0.0]]),
                 _cells_2d_blob([[2.0, 0.0], [2.5, 0.0], [3.0, 0.0]]), 0.08, scan_clear, scan_info),
            )
        conn.executemany('INSERT INTO Link VALUES(?,?,0)', [(i, i + 1) for i in range(1, 8)])

    body_fallback = struct.pack('<fffBI', 0.0, 0.0, 0.0, 19, 0)  # flags & 16 => body
    points = _decode(module.rebuild(str(path), max_points=500, fallback=body_fallback, max_height_m=2.0))[4]
    # Ghost elevated box points at (x≈2.0, z>=0.3) must be gone!
    ghost_box = points[(np.abs(points[:, 0] - 2.0) < 0.08) & (points[:, 2] > 0.25)]
    assert len(ghost_box) == 0
    # Floor at x≈2.0 (z<=0.15) must remain intact!
    floor_at_box = points[(np.abs(points[:, 0] - 2.0) < 0.08) & (points[:, 2] <= 0.15)]
    assert len(floor_at_box) >= 1
    # Static wall at x≈4.0 (including elevated points z>0.5) must remain intact!
    wall = points[(np.abs(points[:, 0] - 4.0) < 0.2) & (points[:, 2] > 0.5)]
    assert len(wall) >= 2

    # Optical reference frames must NEVER prune points using planar Z.
    optical_fallback = struct.pack('<fffBI', 0.0, 0.0, 0.0, 11, 0)  # flags & 8 => camera_optical
    optical_pts = _decode(module.rebuild(str(path), max_points=500, fallback=optical_fallback, max_height_m=2.0))[4]
    assert np.any((np.abs(optical_pts[:, 0] - 2.0) < 0.08) & (optical_pts[:, 2] > 0.3))


def test_rebuild_prunes_removed_obstacles_in_3d_cell_db_and_accepts_explicit_grid(tmp_path):
    """Non-reprocessed Grid/3D=true DBs (CV_32FC3 obstacle_cells + ground_cells) also clear
    revisited obstacles, and explicit occupancy_grid overrides work cleanly."""
    path = tmp_path / 'revisited_3d.db'
    with sqlite3.connect(path) as conn:
        conn.executescript('''
            CREATE TABLE Node(id INTEGER PRIMARY KEY, pose BLOB, weight INTEGER);
            CREATE TABLE Data(id INTEGER PRIMARY KEY, obstacle_cells BLOB, ground_cells BLOB,
                              empty_cells BLOB, cell_size REAL, scan BLOB, scan_info BLOB);
            CREATE TABLE Link(from_id INTEGER, to_id INTEGER, type INTEGER);
        ''')
        # Nodes 1..3 see a box at (1.0, 0.0, 0.5) and static wall at (3.0, 0.0, 1.0).
        for nid in range(1, 4):
            conn.execute('INSERT INTO Node VALUES(?,?,0)', (nid, _pose_blob(0, 0)))
            conn.execute(
                'INSERT INTO Data VALUES(?,?,?,NULL,0.10,NULL,NULL)',
                (nid, _cloud_blob([[1.0, 0.0, 0.5], [3.0, 0.0, 1.0]]), _cloud_blob([[0.5, 0.0, 0.0]])),
            )
        # Nodes 4..6 revisit and observe bare ground at (1.0, 0.0, 0.0) with no box.
        for nid in range(4, 7):
            conn.execute('INSERT INTO Node VALUES(?,?,0)', (nid, _pose_blob(0, 0)))
            conn.execute(
                'INSERT INTO Data VALUES(?,?,?,NULL,0.10,NULL,NULL)',
                (nid, _cloud_blob([[3.0, 0.0, 1.0]]), _cloud_blob([[1.0, 0.0, 0.0], [0.5, 0.0, 0.0]])),
            )
        conn.executemany('INSERT INTO Link VALUES(?,?,0)', [(i, i + 1) for i in range(1, 6)])

    body_fallback = struct.pack('<fffBI', 0.0, 0.0, 0.0, 19, 0)
    points = _decode(module.rebuild(str(path), max_points=100, fallback=body_fallback))[4]
    # Removed box (1.0, 0.0, 0.5) is cleared; ground (1.0, 0.0, 0.0) and wall (3.0, 0.0, 1.0) remain!
    assert not np.any((np.abs(points[:, 0] - 1.0) < 0.05) & (points[:, 2] > 0.2))
    assert np.any((np.abs(points[:, 0] - 1.0) < 0.05) & (points[:, 2] < 0.1))
    assert np.any((np.abs(points[:, 0] - 3.0) < 0.05) & (points[:, 2] > 0.8))

    # Explicit occupancy_grid override marking (3.0, 0.0) FREE prunes (3.0, 0.0, 1.0) too.
    grid = dict(origin_x=0.0, origin_y=-0.5, resolution=0.5, data=np.zeros((3, 8), dtype=np.int8))
    grid['data'][1, 2] = 100  # Keep x in [1.0, 1.5), clear x in [3.0, 3.5).
    override_pts = _decode(module.rebuild(str(path), max_points=100, fallback=body_fallback, occupancy_grid=grid))[4]
    assert np.any((np.abs(override_pts[:, 0] - 1.0) < 0.05) & (override_pts[:, 2] > 0.4))
    assert not np.any((np.abs(override_pts[:, 0] - 3.0) < 0.05) & (override_pts[:, 2] > 0.8))
