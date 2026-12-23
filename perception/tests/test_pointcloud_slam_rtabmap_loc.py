"""Offline unit tests for native C++ RTAB-Map localization wrapper."""
import math
from types import SimpleNamespace

import numpy as np

from plugins.pointcloud_slam_rtabmap_loc import (
    RtabmapNativeLocalizer,
    _planar_matrix,
    _quaternion_from_matrix,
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
    assert params['Kp/NNStrategy'] == '1'
    assert float(params['Rtabmap/DetectionRate']) >= 1.0
    assert int(params['Vis/MinInliers']) >= 15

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
