"""Offline unit tests for native C++ RTAB-Map localization wrapper."""
import math
from types import SimpleNamespace

import numpy as np

from plugins.pointcloud_slam_rtabmap_loc import (
    RtabmapNativeLocalizer,
    _fill_sparse_depth_holes,
    _planar_matrix,
    _quaternion_from_matrix,
    _scaled_intrinsics,
    localization_parameters,
)


def _stamp(ns):
    sec, nsec = divmod(int(ns), 1_000_000_000)
    return SimpleNamespace(sec=sec, nanosec=nsec)


def _info_msg(stamp_ns, *, loop_id=0, prox_id=0, inliers=0, ref_id=1):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=_stamp(stamp_ns)),
        ref_id=ref_id,
        loop_closure_id=loop_id,
        proximity_detection_id=prox_id,
        stats_keys=['Loop/Visual_inliers/'] if inliers else [],
        stats_values=[float(inliers)] if inliers else [],
    )


def _pose_msg(stamp_ns, x, y, yaw):
    m = _planar_matrix(x, y, yaw)
    qx, qy, qz, qw = _quaternion_from_matrix(m)
    return SimpleNamespace(
        header=SimpleNamespace(stamp=_stamp(stamp_ns)),
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=y, z=0.0),
                orientation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
            )
        ),
    )


def test_localization_parameters_enforce_readonly_global_relocalization(tmp_path):
    db = tmp_path / '0.db'
    params = localization_parameters(db, '/pointcloud_slam_loc_test', has_rgb=True)
    assert params['Mem/IncrementalMemory'] == 'false'
    assert params['Mem/InitWMWithAllNodes'] == 'true'
    assert params['RGBD/SavedLocalizationIgnored'] == 'true'
    assert params['RGBD/LinearUpdate'] == '0'
    assert params['RGBD/AngularUpdate'] == '0'
    assert params['odom_frame_id'] == ''
    assert params['subscribe_odom'] is True
    assert params['Reg/Force3DoF'] == 'true'
    assert params['Reg/Strategy'] == '0'
    assert float(params['Rtabmap/LoopThr']) <= 0.10
    assert params['RGBD/ProximityBySpace'] == 'true'
    assert params['Kp/NNStrategy'] in ('3', '4')
    assert params['Vis/CorNNType'] == params['Kp/NNStrategy']
    assert float(params['Rtabmap/DetectionRate']) >= 1.0
    assert int(params['Vis/MinInliers']) >= 12

    scan_only = localization_parameters(db, '/pointcloud_slam_loc_test', has_rgb=False)
    assert scan_only['Reg/Strategy'] == '1'


def test_native_localizer_gates_on_loop_or_proximity_and_corrects_on_subsequent_hits(tmp_path):
    db = tmp_path / '0.db'
    db.write_bytes(b'')
    emitted = []
    loc = RtabmapNativeLocalizer(
        node=None,
        database=db,
        has_rgb=True,
        on_localized=lambda *args: emitted.append(args),
    )
    t1 = 10_000_000_000
    odom1 = _planar_matrix(0.5, 0.2, 0.1)
    loc._submitted[t1] = (odom1, 10.0)

    # Unconfirmed startup localization_pose (loop_id=0, prox_id=0) MUST NOT emit.
    loc._handle_localization_pose(_pose_msg(t1, 0.0, 0.0, 0.0))
    loc._handle_info(_info_msg(t1, loop_id=0, prox_id=0, inliers=0))
    assert emitted == []

    # Confirmed loop closure (pose arrives before Info) emits exact map_from_body.
    t2 = 10_400_000_000
    odom2 = _planar_matrix(0.8, 0.2, 0.15)
    loc._submitted[t2] = (odom2, 10.4)
    loc._handle_localization_pose(_pose_msg(t2, 3.2, -1.4, math.radians(45)))
    assert emitted == []
    loc._handle_info(_info_msg(t2, loop_id=42, prox_id=0, inliers=28))
    assert len(emitted) == 1
    stamp, map_pose, odom_out, recv, diag = emitted[0]
    assert stamp == t2
    assert math.isclose(map_pose[0, 3], 3.2, abs_tol=1e-6)
    assert math.isclose(map_pose[1, 3], -1.4, abs_tol=1e-6)
    assert math.isclose(math.atan2(map_pose[1, 0], map_pose[0, 0]), math.radians(45), abs_tol=1e-6)
    np.testing.assert_allclose(odom_out, odom2)
    assert diag['loop_closure_id'] == 42
    assert diag['visual_inliers'] == 28

    # Subsequent proximity detection (Info arrives before pose) immediately corrects pose.
    t3 = 10_800_000_000
    odom3 = _planar_matrix(1.1, 0.3, 0.5)
    loc._submitted[t3] = (odom3, 10.8)
    loc._handle_info(_info_msg(t3, loop_id=0, prox_id=55, inliers=22))
    assert len(emitted) == 1
    loc._handle_localization_pose(_pose_msg(t3, 3.6, -1.1, math.radians(65)))
    assert len(emitted) == 2
    assert emitted[1][4]['proximity_detection_id'] == 55
    assert math.isclose(emitted[1][1][0, 3], 3.6, abs_tol=1e-6)


def test_sparse_depth_hole_fill_uses_nearest_foreground_without_background_bleed():
    # Foreground object at 1000 mm next to distant wall at 4000 mm, separated by zero holes.
    depth = np.zeros((20, 20), dtype='<u2')
    depth[10, 8] = 1000  # foreground
    depth[10, 10] = 4000  # background wall
    filled = _fill_sparse_depth_holes(depth, kernel_size=5)
    # Valid foreground pixel MUST stay 1000 mm (never overwritten by 4000 mm background).
    assert int(filled[10, 8]) == 1000
    # Valid background pixel MUST stay 4000 mm.
    assert int(filled[10, 10]) == 4000
    # Zero hole between foreground (1000) and background (4000) takes nearest foreground (1000).
    assert int(filled[10, 9]) == 1000


def test_scaled_intrinsics_rescales_for_mismatched_live_resolution():
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    K_half = _scaled_intrinsics(K, 640, 480, 320, 240)
    np.testing.assert_allclose(K_half, [[250.0, 0.0, 160.0], [0.0, 250.0, 120.0], [0.0, 0.0, 1.0]])
    K_same = _scaled_intrinsics(K, 640, 480, 640, 480)
    np.testing.assert_allclose(K_same, K)


def test_native_localizer_rejects_weak_rgbd_proximity_hits(tmp_path):
    db = tmp_path / '0.db'
    db.write_bytes(b'')
    emitted = []
    loc = RtabmapNativeLocalizer(
        node=None, database=db, has_rgb=True,
        camera_info={'K': [500, 0, 320, 0, 500, 240, 0, 0, 1], 'width': 640, 'height': 480},
        on_localized=lambda *args: emitted.append(args),
    )
    for idx, (loop_id, prox_id, inliers) in enumerate((
        (0, 135, 0),
        (0, 136, 7),
        (0, 55, 22),
        (42, 0, 15),
    ), start=1):
        t = idx * 1_000_000_000
        loc._submitted[t] = (_planar_matrix(0.0, 0.0, 0.0), float(idx))
        loc._handle_localization_pose(_pose_msg(t, float(idx), 0.0, 0.0))
        loc._handle_info(_info_msg(t, loop_id=loop_id, prox_id=prox_id, inliers=inliers))
    assert [e[4]['proximity_detection_id'] or e[4]['loop_closure_id'] for e in emitted] == [55, 42]

    # Scan-only mode (has_rgb=False) keeps accepting proximity detections with 0 visual inliers.
    scan_emitted = []
    scan_loc = RtabmapNativeLocalizer(
        node=None, database=db, has_rgb=False,
        on_localized=lambda *args: scan_emitted.append(args),
    )
    t_s = 5_000_000_000
    scan_loc._submitted[t_s] = (_planar_matrix(0.0, 0.0, 0.0), 5.0)
    scan_loc._handle_localization_pose(_pose_msg(t_s, 1.0, 2.0, 0.0))
    scan_loc._handle_info(_info_msg(t_s, loop_id=0, prox_id=55, inliers=0))
    assert len(scan_emitted) == 1


def test_smooth_planar_pose_clamps_small_jumps_and_snaps_large_relocalization():
    from plugins.pointcloud_slam_navigation_ros import _smooth_planar_pose

    pred = _planar_matrix(0.0, 0.0, 0.0)
    # 0.40 m jump with alpha=0.35 -> 0.14 m, clamped to 0.12 m; 20 deg yaw -> 7 deg.
    meas = _planar_matrix(0.40, 0.0, math.radians(20.0))
    out = _smooth_planar_pose(pred, meas)
    assert math.isclose(out[0, 3], 0.12, abs_tol=1e-6)
    assert math.isclose(out[1, 3], 0.0, abs_tol=1e-6)
    out_yaw = math.atan2(out[1, 0], out[0, 0])
    assert math.isclose(out_yaw, math.radians(7.0), abs_tol=1e-6)

    # Large relocalization (> 1.2 m) snaps immediately.
    far_meas = _planar_matrix(1.5, -0.5, math.radians(10.0))
    out_far = _smooth_planar_pose(pred, far_meas)
    np.testing.assert_allclose(out_far, far_meas)

    # Large heading jump (> 45 deg) snaps immediately.
    rot_meas = _planar_matrix(0.1, 0.0, math.radians(60.0))
    out_rot = _smooth_planar_pose(pred, rot_meas)
    np.testing.assert_allclose(out_rot, rot_meas)


def test_native_localizer_uses_dense_measured_depth_without_hole_fill(tmp_path, monkeypatch):
    import sys
    import cv2

    class _FakeMsg:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)
            if not hasattr(self, 'header'):
                self.header = SimpleNamespace(stamp=_stamp(0), frame_id='')
            if not hasattr(self, 'transform'):
                self.transform = SimpleNamespace(
                    translation=SimpleNamespace(x=0., y=0., z=0.),
                    rotation=SimpleNamespace(x=0., y=0., z=0., w=1.),
                )
            if not hasattr(self, 'pose'):
                self.pose = SimpleNamespace(
                    pose=SimpleNamespace(
                        position=SimpleNamespace(x=0., y=0., z=0.),
                        orientation=SimpleNamespace(x=0., y=0., z=0., w=1.),
                        covariance=[0.] * 36,
                    ),
                    covariance=[0.] * 36,
                )
            if not hasattr(self, 'imu_local_transform'):
                self.imu_local_transform = SimpleNamespace(rotation=SimpleNamespace(w=0.))
            if not hasattr(self, 'laser_scan_local_transform'):
                self.laser_scan_local_transform = SimpleNamespace(rotation=SimpleNamespace(w=1.))

    for mod_name, attrs in (
        ('geometry_msgs.msg', {'TransformStamped': _FakeMsg}),
        ('nav_msgs.msg', {'Odometry': _FakeMsg}),
        ('rtabmap_msgs.msg', {'SensorData': _FakeMsg}),
        ('sensor_msgs.msg', {'CameraInfo': _FakeMsg, 'Image': _FakeMsg, 'PointCloud2': _FakeMsg, 'PointField': _FakeMsg}),
        ('tf2_msgs.msg', {'TFMessage': _FakeMsg}),
    ):
        monkeypatch.setitem(sys.modules, mod_name, SimpleNamespace(**attrs))

    db = tmp_path / '0.db'
    db.write_bytes(b'')
    published = []
    loc = RtabmapNativeLocalizer(
        node=None, database=db, has_rgb=True,
        camera_info={'K': [60.0, 0.0, 32.0, 0.0, 60.0, 32.0, 0.0, 0.0, 1.0], 'width': 64, 'height': 64},
    )
    loc._closed = False
    loc._process = SimpleNamespace(poll=lambda: None)
    loc._tf_pub = SimpleNamespace(publish=lambda m: None)
    loc._odom_pub = SimpleNamespace(publish=lambda m: None)
    loc._sensor_pub = SimpleNamespace(publish=lambda m: published.append(m))

    # Build valid 64x64 JPEG + aligned dense depth map with a 0-hole right next to 1.5 m.
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    depth_m = np.full((64, 64), 1.5, dtype=np.float32)
    depth_m[10, 10] = 0.0  # genuine missing pixel MUST remain 0 (no sparse dilation/hole-fill)
    measured = (depth_m, (60.0, 60.0, 32.0, 32.0), 0.1, 6.0)
    pts = np.array([[0.0, 0.0, 1.5]], dtype=np.float32)
    sent = loc.submit(1_000_000_000, pts, np.eye(4), np.eye(4),
                      received_mono=1.0, rgb_bytes=buf.tobytes(), measured_depth=measured)
    assert sent is True
    assert len(published) == 1
    out_depth = np.frombuffer(bytes(published[0].right.data), dtype='<u2').reshape(64, 64)
    assert int(out_depth[0, 0]) == 1500
    assert int(out_depth[10, 10]) == 0


def test_on_native_localized_rejects_large_prox_and_weak_loop_jumps_while_applying_strong_loop():
    import threading
    from plugins.pointcloud_slam_navigation_ros import SavedNavigationNode

    published = []
    node = SimpleNamespace(
        _condition=threading.Condition(),
        _inactive=lambda: False,
        _latest=(1_000_000_000, np.eye(4), 'base_link', 100.0),
        _status={'state': 'localized'},
        _anchor=(1_000_000_000, _planar_matrix(0.0, 0.0, 0.0), _planar_matrix(0.0, 0.0, 0.0), 100.0),
        _miss_streak=0,
        _last_diag={},
        _has_rgb_sub=True,
        _last_localized_pose=None,
        _last_localized_anchor=None,
        _publish_current=lambda: published.append(node._anchor[1].copy()),
    )
    odom = _planar_matrix(0.0, 0.0, 0.0)

    # 1) Proximity-only 1.71 m outlier (loop=0, prox=43, inliers=24) must be rejected.
    SavedNavigationNode._on_native_localized(
        node, 2_000_000_000, _planar_matrix(1.71, 0.0, 0.0), odom, 101.0,
        {'loop_closure_id': 0, 'proximity_detection_id': 43, 'visual_inliers': 24},
    )
    assert published == []
    assert math.isclose(node._anchor[1][0, 3], 0.0, abs_tol=1e-6)

    # 2) Weak RGB-D loop closure (< 30 inliers) with 1.5 m jump when freshly localized must be rejected.
    SavedNavigationNode._on_native_localized(
        node, 3_000_000_000, _planar_matrix(1.50, 0.0, 0.0), odom, 102.0,
        {'loop_closure_id': 12, 'proximity_detection_id': 0, 'visual_inliers': 20},
    )
    assert published == []
    assert math.isclose(node._anchor[1][0, 3], 0.0, abs_tol=1e-6)

    # 3) Strong loop closure (loop=49, inliers=49) with 0.60 m error applies smoothly with 0.25 m cap.
    SavedNavigationNode._on_native_localized(
        node, 4_000_000_000, _planar_matrix(0.60, 0.0, 0.0), odom, 103.0,
        {'loop_closure_id': 49, 'proximity_detection_id': 0, 'visual_inliers': 49},
    )
    assert len(published) == 1
    assert math.isclose(node._anchor[1][0, 3], 0.25, abs_tol=1e-6)

    # 4) Strong loop closure (loop=49, inliers=49) with 1.5 m error snaps immediately.
    SavedNavigationNode._on_native_localized(
        node, 5_000_000_000, _planar_matrix(1.75, 0.0, 0.0), odom, 104.0,
        {'loop_closure_id': 49, 'proximity_detection_id': 0, 'visual_inliers': 49},
    )
    assert len(published) == 2
    assert math.isclose(node._anchor[1][0, 3], 1.75, abs_tol=1e-6)

    # 5) Tianyi 14:12:37-style 0.85 m proximity outlier (loop=0, prox=265, inliers=17) must be rejected.
    SavedNavigationNode._on_native_localized(
        node, 6_000_000_000, _planar_matrix(2.60, 0.0, 0.0), odom, 105.0,
        {'loop_closure_id': 0, 'proximity_detection_id': 265, 'visual_inliers': 17},
    )
    assert len(published) == 2
    assert math.isclose(node._anchor[1][0, 3], 1.75, abs_tol=1e-6)

    # 6) Weak 0.38 m proximity jump (loop=0, prox=224, inliers=17) must be rejected.
    SavedNavigationNode._on_native_localized(
        node, 7_000_000_000, _planar_matrix(2.13, 0.0, 0.0), odom, 106.0,
        {'loop_closure_id': 0, 'proximity_detection_id': 224, 'visual_inliers': 17},
    )
    assert len(published) == 2
    assert math.isclose(node._anchor[1][0, 3], 1.75, abs_tol=1e-6)

    # 7) Valid 0.25 m proximity match (loop=0, prox=55, inliers=28) blends gently (0.25 * 0.35 = 0.0875 m).
    SavedNavigationNode._on_native_localized(
        node, 8_000_000_000, _planar_matrix(2.00, 0.0, 0.0), odom, 107.0,
        {'loop_closure_id': 0, 'proximity_detection_id': 55, 'visual_inliers': 28},
    )
    assert len(published) == 3
    assert math.isclose(node._anchor[1][0, 3], 1.8375, abs_tol=1e-6)


def test_rgb_timestamp_matching_consensus_and_db_cache(tmp_path):
    from collections import deque
    import threading
    from plugins.pointcloud_slam_navigation_ros import SavedNavigationNode
    from plugins.pointcloud_slam_rtabmap_loc import _prepare_readonly_db

    # 1) Strict RGB-Depth timestamp matching.
    node_match = SimpleNamespace(
        _rgb_frames=deque([
            (1_000_000_000, 10.0, b'old'),
            (1_040_000_000, 10.04, b'good'),
            (1_250_000_000, 10.25, b'far'),
        ]),
    )
    assert SavedNavigationNode._match_rgb_for_stamp(node_match, 1_050_000_000, 10.3) == b'good'
    assert SavedNavigationNode._match_rgb_for_stamp(node_match, 2_000_000_000, 10.3) is None

    # 2) 2-of-3 candidate consensus confirms a genuine large proximity shift on 2nd consistent frame.
    published = []
    node = SimpleNamespace(
        _condition=threading.Condition(),
        _inactive=lambda: False,
        _latest=(1_000_000_000, np.eye(4), 'base_link', 100.0),
        _status={'state': 'localized'},
        _anchor=(1_000_000_000, _planar_matrix(0.0, 0.0, 0.0), _planar_matrix(0.0, 0.0, 0.0), 100.0),
        _candidate_anchor=None,
        _miss_streak=0,
        _last_diag={},
        _has_rgb_sub=True,
        _last_localized_pose=None,
        _last_localized_anchor=None,
        _publish_current=lambda: published.append(node._anchor[1].copy()),
    )
    odom = _planar_matrix(0.0, 0.0, 0.0)
    # First 0.90 m proximity jump with 28 inliers buffers as candidate without jumping.
    SavedNavigationNode._on_native_localized(
        node, 2_000_000_000, _planar_matrix(0.90, 0.0, 0.0), odom, 101.0,
        {'loop_closure_id': 0, 'proximity_detection_id': 70, 'visual_inliers': 28},
    )
    assert published == []
    assert node._candidate_anchor is not None
    # Second consistent jump confirms and updates pose immediately.
    SavedNavigationNode._on_native_localized(
        node, 3_000_000_000, _planar_matrix(0.96, 0.02, 0.0), odom, 102.0,
        {'loop_closure_id': 0, 'proximity_detection_id': 71, 'visual_inliers': 27},
    )
    assert len(published) == 1
    assert math.isclose(node._anchor[1][0, 3], 0.96, abs_tol=1e-6)
    assert node._candidate_anchor is None

    # 3) _prepare_readonly_db caches and reuses unchanged source DB in temp dir (never archive dir).
    src = tmp_path / '0.db'
    src.write_bytes(b'fake-sqlite-bytes')
    d1 = tmp_path / 't1'
    d2 = tmp_path / 't2'
    d1.mkdir()
    d2.mkdir()
    p1 = _prepare_readonly_db(src, d1)
    p2 = _prepare_readonly_db(src, d2)
    assert p1 == p2 and p1.read_bytes() == b'fake-sqlite-bytes'
    assert not (src.parent / '.loc_cache').exists()


def test_matching_anti_degradation_and_localizer_fixes(tmp_path):
    from collections import OrderedDict, deque
    import threading
    from plugins.pointcloud_slam_navigation_ros import SavedNavigationNode
    from plugins.pointcloud_slam_rtabmap_loc import RtabmapNativeLocalizer

    # 1) Cross-clock-domain RGB fallback (e.g. receipt_estimated host stamp vs raw camera header).
    node_clk = SimpleNamespace(
        _rgb_frames=deque([
            (5_000_000_000, 10.00, b'raw_a'),
            (5_050_000_000, 10.05, b'raw_b'),
        ]),
        _rgb_miss_streak=0,
        _last_rgb_fallback_log=0.0,
    )
    assert SavedNavigationNode._match_rgb_for_stamp(
        node_clk, 1_700_000_000_000_000_000, 10.08, scan_received_mono=10.04,
    ) == b'raw_b'

    # 2) Graded anti-starvation fallback: searching accepts 200 ms skew; 3 misses avoid starvation.
    node_fb = SimpleNamespace(
        _rgb_frames=deque([(1_000_000_000, 10.00, b'skewed')]),
        _rgb_miss_streak=0,
        _last_rgb_fallback_log=0.0,
    )
    assert SavedNavigationNode._match_rgb_for_stamp(
        node_fb, 1_200_000_000, 10.10, scan_received_mono=10.05, searching=False,
    ) is None
    assert node_fb._rgb_miss_streak == 1
    assert SavedNavigationNode._match_rgb_for_stamp(
        node_fb, 1_200_000_000, 10.10, scan_received_mono=10.05, searching=True,
    ) == b'skewed'
    node_fb._rgb_miss_streak = 3
    assert SavedNavigationNode._match_rgb_for_stamp(
        node_fb, 1_500_000_000, 10.10, scan_received_mono=10.05, searching=False,
    ) == b'skewed'

    # 3) Depth ring buffer hits exact delayed scan stamp even after newer depth frames arrive.
    node_d = SimpleNamespace(_depth_frames=OrderedDict([
        (1_000_000_000, 'd1'),
        (1_100_000_000, 'd2'),
        (1_200_000_000, 'd3'),
    ]))
    assert SavedNavigationNode._match_depth_for_stamp(node_d, 1_000_000_000) == 'd1'
    assert SavedNavigationNode._match_depth_for_stamp(node_d, 1_120_000_000) == 'd2'
    assert SavedNavigationNode._match_depth_for_stamp(node_d, 1_800_000_000) is None

    # 4) submit() with has_rgb=True and rgb_bytes=None must NOT consume _last_send_mono throttle slot.
    loc = RtabmapNativeLocalizer.__new__(RtabmapNativeLocalizer)
    loc._has_rgb = True
    loc._last_send_mono = 0.0
    loc._lock = threading.Lock()
    loc.is_alive = lambda: True
    assert loc.submit(1_000_000_000, np.zeros((1, 3), dtype=np.float32), np.eye(4), np.eye(4),
                      received_mono=10.0, rgb_bytes=None) is False
    assert loc._last_send_mono == 0.0

    # 5) _handle_info reads Proximity/Visual_inliers/ even when Loop/Visual_inliers/ is 0.0.
    captured = []
    loc._closed = False
    loc._confirmed_stamps = OrderedDict()
    loc._pending_poses = OrderedDict({2_000_000_000: (np.eye(4), 10.0)})
    loc._submitted = OrderedDict({2_000_000_000: (np.eye(4), 10.0)})
    loc._locked = False
    loc._last_hit_mono = 0.0
    loc._on_info = lambda s, d: captured.append(('info', d))
    loc._on_localized = lambda *args: captured.append(('loc', args[4]))
    info_msg = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=2, nanosec=0)),
        loop_closure_id=0,
        proximity_detection_id=12,
        ref_id=5,
        stats_keys=['Loop/Visual_inliers/', 'Proximity/Visual_inliers/'],
        stats_values=[0.0, 24.0],
    )
    loc._handle_info(info_msg)
    assert any(k == 'loc' and d['visual_inliers'] == 24 for k, d in captured)

    # 6) Weak confirming frame (loop=0, inliers=15) must NOT confirm a buffered proximity candidate.
    published = []
    node = SimpleNamespace(
        _condition=threading.Condition(),
        _inactive=lambda: False,
        _latest=(1_000_000_000, np.eye(4), 'base_link', 100.0),
        _status={'state': 'localized'},
        _anchor=(1_000_000_000, _planar_matrix(0.0, 0.0, 0.0), _planar_matrix(0.0, 0.0, 0.0), 100.0),
        _candidate_anchor=None,
        _miss_streak=0,
        _last_diag={},
        _has_rgb_sub=True,
        _last_localized_pose=None,
        _last_localized_anchor=None,
        _publish_current=lambda: published.append(node._anchor[1].copy()),
    )
    odom = _planar_matrix(0.0, 0.0, 0.0)
    SavedNavigationNode._on_native_localized(
        node, 2_000_000_000, _planar_matrix(0.90, 0.0, 0.0), odom, 101.0,
        {'loop_closure_id': 0, 'proximity_detection_id': 70, 'visual_inliers': 28},
    )
    assert node._candidate_anchor is not None
    SavedNavigationNode._on_native_localized(
        node, 3_000_000_000, _planar_matrix(0.92, 0.0, 0.0), odom, 102.0,
        {'loop_closure_id': 0, 'proximity_detection_id': 71, 'visual_inliers': 15},
    )
    assert published == []


def _asymmetric_room_grid():
    """6 m x 5 m L-shaped room with an interior pillar for unambiguous 2D scan matching."""
    res = 0.05
    w, h = 140, 120  # 7.0 m x 6.0 m
    data = np.full((h, w), -1, dtype=np.int8)
    # Free interior: x in [10, 120), y in [10, 100) minus an alcove cutout in top-right.
    data[10:100, 10:120] = 0
    data[65:100, 80:120] = -1
    # Occupied walls around perimeter + alcove corner + asymmetric pillar.
    data[10, 10:120] = 100
    data[99, 10:80] = 100
    data[10:100, 10] = 100
    data[10:66, 119] = 100
    data[65, 80:120] = 100
    data[65:100, 80] = 100
    # Asymmetric pillar inside room at x in [38..46], y in [32..40].
    data[32:41, 38:47] = 100
    return {
        'width': w, 'height': h, 'resolution': res,
        'origin_x': 0.0, 'origin_y': 0.0, 'data': data,
    }


def _simulate_body_scan(grid: dict, rx: float, ry: float, ryaw: float) -> np.ndarray:
    """Extract map obstacle points within 4.5 m of (rx, ry, ryaw) in body frame."""
    data = grid['data']
    res = grid['resolution']
    ys, xs = np.nonzero(data >= 50)
    wx = grid['origin_x'] + (xs + 0.5) * res
    wy = grid['origin_y'] + (ys + 0.5) * res
    dx, dy = wx - rx, wy - ry
    c, s = math.cos(-ryaw), math.sin(-ryaw)
    bx = c * dx - s * dy
    by = s * dx + c * dy
    r = np.hypot(bx, by)
    keep = (r >= 0.4) & (r <= 4.5)
    bz = np.full(int(keep.sum()), 0.7, dtype=np.float64)
    return np.column_stack((bx[keep], by[keep], bz))


def test_grid_scan_relocalizer_cold_localizes_asymmetric_room():
    from plugins.pointcloud_slam_navigation import GridScanRelocalizer

    grid = _asymmetric_room_grid()
    reloc = GridScanRelocalizer(grid)
    true_x, true_y, true_yaw = 3.1, 2.2, math.radians(38.0)
    scan = _simulate_body_scan(grid, true_x, true_y, true_yaw)
    hit = reloc.match(scan)
    assert hit is not None
    est = hit['pose']
    err_xy = math.hypot(float(est[0, 3]) - true_x, float(est[1, 3]) - true_y)
    est_yaw = math.atan2(float(est[1, 0]), float(est[0, 0]))
    err_yaw = abs(math.remainder(est_yaw - true_yaw, 2.0 * math.pi))
    assert err_xy <= 0.15, f"err_xy={err_xy:.3f}"
    assert err_yaw <= math.radians(8.0), f"err_yaw_deg={math.degrees(err_yaw):.2f}"
    assert hit['inlier_fraction'] >= 0.85


def test_grid_scan_relocalizer_rejects_flat_single_wall():
    from plugins.pointcloud_slam_navigation import GridScanRelocalizer

    grid = _asymmetric_room_grid()
    reloc = GridScanRelocalizer(grid)
    # Single flat wall at x = 1.5 m, y in [-1.5, 1.5]: collinear -> must be rejected.
    ys = np.linspace(-1.5, 1.5, 40)
    flat_wall = np.column_stack((np.full_like(ys, 1.5), ys, np.full_like(ys, 0.7)))
    assert reloc.match(flat_wall) is None


def test_grid_scan_relocalizer_rejects_symmetric_square_room():
    from plugins.pointcloud_slam_navigation import GridScanRelocalizer

    res = 0.05
    n = 100  # 5 m x 5 m perfectly symmetric square room (4-fold rotational symmetry).
    data = np.full((n, n), -1, dtype=np.int8)
    data[10:90, 10:90] = 0
    data[10, 10:90] = 100
    data[89, 10:90] = 100
    data[10:90, 10] = 100
    data[10:90, 89] = 100
    grid = {'width': n, 'height': n, 'resolution': res, 'origin_x': 0.0, 'origin_y': 0.0, 'data': data}
    reloc = GridScanRelocalizer(grid)
    scan = _simulate_body_scan(grid, 2.5, 2.5, 0.0)
    # 4 identical 90-degree rotations have zero uniqueness margin -> must fail closed.
    assert reloc.match(scan) is None


def test_grid_scan_relocalizer_requires_two_frame_odom_consensus():
    from plugins.pointcloud_slam_navigation import GridScanRelocalizer

    grid = _asymmetric_room_grid()
    reloc = GridScanRelocalizer(grid)
    scan1 = _simulate_body_scan(grid, 3.1, 2.2, math.radians(38.0))
    odom1 = _planar_matrix(0.0, 0.0, 0.0)
    # Frame 1 buffers candidate, does not lock yet.
    assert reloc.observe(scan1, odom1, now_mono=10.0) is None
    # Frame 2 moved +0.30 m forward in body frame (matching odom delta).
    yaw = math.radians(38.0)
    scan2 = _simulate_body_scan(grid, 3.1 + 0.30 * math.cos(yaw), 2.2 + 0.30 * math.sin(yaw), yaw)
    odom2 = _planar_matrix(0.30, 0.0, 0.0)
    confirmed = reloc.observe(scan2, odom2, now_mono=11.5)
    assert confirmed is not None
    assert math.hypot(float(confirmed['pose'][0, 3]) - (3.1 + 0.30 * math.cos(yaw)),
                      float(confirmed['pose'][1, 3]) - (2.2 + 0.30 * math.sin(yaw))) <= 0.18
