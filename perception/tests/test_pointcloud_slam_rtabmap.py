"""Native process supervision uses actual subprocesses and real SQLite files."""
import json
import sqlite3
import time

import pytest


def backend():
    from plugins import pointcloud_slam_rtabmap
    return pointcloud_slam_rtabmap


def native_script(tmp_path, *, exit_code=0, invalid_db=False, ignore_interrupt=False, ignore_terminate=False, terminate_success=False):
    path = tmp_path / 'native_rtabmap'
    path.write_text('''#!/usr/bin/env python3
import json, signal, sqlite3, sys, time
from pathlib import Path
params = json.loads(Path(sys.argv[sys.argv.index('--params-file') + 1]).read_text())['/**']['ros__parameters']
p = Path(params['database_path'])
''' + ("p.write_text('not sqlite')\n" if invalid_db else
        "db = sqlite3.connect(p)\ndb.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')\ndb.execute('INSERT INTO Node VALUES(1)')\ndb.commit()\n") +
        ("signal.signal(signal.SIGINT, signal.SIG_IGN)\n" if ignore_interrupt else
         f"signal.signal(signal.SIGINT, lambda *args: sys.exit({exit_code}))\n") +
        ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if ignore_terminate else
         "signal.signal(signal.SIGTERM, lambda *args: sys.exit(0))\n" if terminate_success else "") +
        "p.with_suffix('.ready').write_text('ready')\nwhile True: time.sleep(.02)\n")
    path.chmod(0o755)
    return path


def running(tmp_path, **kw):
    module = backend()
    script = native_script(tmp_path, **kw)
    process = module.RtabmapProcess(tmp_path / 'segment' / 'rtabmap.db', '/private/s1',
        {'voxel_size_m': .08, 'max_working_nodes': 300, 'max_update_ms': 100,
         'max_pending': 2}, executable=script)
    process.start()
    deadline = time.monotonic() + 10
    while not process.database_path.with_suffix('.ready').exists():
        if time.monotonic() >= deadline:
            process._process.kill(); process._process.wait(timeout=3)
            raise AssertionError('native process did not create its ready marker')
        time.sleep(.01)
    return process


def test_native_process_finalizes_database_on_one_graceful_signal(tmp_path):
    process = running(tmp_path)
    path = process.close(timeout_s=3)
    assert path == process.database_path and process.poll() == 0
    assert process.close(timeout_s=3) == path
    with sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True) as db:
        assert db.execute('SELECT COUNT(*) FROM Node').fetchone() == (1,)


def test_runtime_parameters_use_external_odom_exact_sync_and_scan_only(tmp_path):
    process = running(tmp_path)
    try:
        params = json.loads(process.parameter_path.read_text())['/**']['ros__parameters']
        assert params['subscribe_scan_cloud'] is True and params['subscribe_odom'] is True
        assert params['odom_frame_id'] == '' and params['approx_sync'] is False
        assert all(params[key] is False for key in ['subscribe_depth', 'subscribe_rgb',
            'subscribe_rgbd', 'subscribe_stereo', 'publish_tf'])
        expected_optimizer = '1' if backend()._g2o_available() else '0'
        assert params['Reg/Strategy'] == '1' and params['Optimizer/Strategy'] == expected_optimizer
        assert 'Optimizer/Robust' not in params
        assert params['Rtabmap/MemoryThr'] == '300' and params['Rtabmap/TimeThr'] == '100'
        assert params['Grid/Sensor'] == '0' and params['Icp/VoxelSize'] == '0.08'
        assert params['Icp/RangeMax'] == '4.5'
        assert params['Grid/3D'] == 'true'
        assert params['Grid/NoiseFilteringRadius'] == '0.20'
        assert params['Grid/NoiseFilteringMinNeighbors'] == '4'
        assert params['Grid/RayTracing'] == 'false'
        assert params['Grid/RangeMax'] == '4.0'
        assert params['RGBD/ProximityBySpace'] == 'true'
        assert params['RGBD/ProximityMergedScanCovFactor'] == '10'
    finally:
        process.close(timeout_s=3)


def test_optional_rgb_uses_one_sensor_data_process_for_image_and_scan_fallback(tmp_path):
    params = backend().mapping_parameters(tmp_path / 'map.db', '/private/rgb', {
        'max_pending': 10, 'voxel_size_m': .08, 'max_working_nodes': 300,
        'max_update_ms': 100, 'rgb_input': {'topic': '/rgb', 'camera_info': {}}})
    assert params['subscribe_sensor_data'] is True
    assert params['subscribe_scan_cloud'] is False
    assert params['subscribe_odom'] is True and params['approx_sync'] is False
    assert all(params[k] is False for k in ('subscribe_rgb', 'subscribe_rgbd', 'subscribe_depth'))
    assert params['Reg/Strategy'] == '2'
    assert params['Vis/MinInliers'] == '20'
    assert params['RGBD/OptimizeMaxError'] == '3.0'
    assert params['RGBD/ProximityOdomGuess'] == 'true'
    assert params['RGBD/ProximityAngle'] == '60'
    assert params['RGBD/ProximityBySpace'] == 'true'
    assert params['RGBD/ProximityMaxGraphDepth'] == '0'
    assert params['RGBD/ProximityPathMaxNeighbors'] == '2'
    assert params['RGBD/ProximityMergedScanCovFactor'] == '10'
    assert params['RGBD/NeighborLinkRefining'] == 'false'
    assert params['RGBD/LocalRadius'] == '3.5'
    assert 'RGBD/LinearUpdate' not in params
    assert 'RGBD/AngularUpdate' not in params
    assert 'Mem/STMSize' not in params
    assert params['Icp/MaxCorrespondenceDistance'] == '0.3'
    assert params['Icp/CorrespondenceRatio'] == '0.2'
    assert params['Icp/MaxTranslation'] == '0.5'
    assert params['Icp/MaxRotation'] == '0.5'
    assert params['Icp/OutlierRatio'] == '0.7'
    assert params['Icp/RangeMax'] == '4.5'
    assert params['RGBD/LoopCovLimited'] == 'true'
    assert params['Grid/RangeMax'] == '4.0'
    assert params['Grid/NoiseFilteringRadius'] == '0.20'
    assert params['Grid/NoiseFilteringMinNeighbors'] == '4'
    assert params['Mem/BadSignaturesIgnored'] == 'false'
    assert params['Rtabmap/DetectionRate'] == '0'
    assert params['topic_queue_size'] == 2
    assert params['sync_queue_size'] == 4


def test_resumed_rgb_mapping_uses_visual_pnp_and_full_wm_for_fast_relocalization(tmp_path):
    params = backend().mapping_parameters(tmp_path / 'restored.db', '/private/rgb', {
        'max_pending': 10, 'voxel_size_m': .08, 'max_working_nodes': 300,
        'max_update_ms': 100, 'rgb_input': {'topic': '/rgb', 'camera_info': {}}},
        restored=True)
    assert params['Reg/Strategy'] == '0'
    assert params['Vis/MinInliers'] == '15'
    assert params['Kp/MaxFeatures'] == '800'
    assert params['Rtabmap/LoopThr'] == '0.08'
    assert params['Mem/InitWMWithAllNodes'] == 'true'


def test_pointcloud_only_fused_mount_pairs_scan_and_odometry_at_gateway_rate(tmp_path):
    params = backend().mapping_parameters(tmp_path / 'map.db', '/private/fused', {
        'max_pending': 10, 'voxel_size_m': .08, 'max_working_nodes': 300,
        'max_update_ms': 100, 'scan_origin_recovery': True,
        'capture_mount': {'interpolate': True}})
    assert params['subscribe_sensor_data'] is True
    assert params['subscribe_odom'] is False
    assert params['motus_paired_sensor_odom'] is True
    assert params['motus_paired_scan'] is True
    assert params['Rtabmap/DetectionRate'] == '0'
    assert params['RGBD/NeighborLinkRefining'] == 'false'
    assert params['RGBD/ProximityBySpace'] == 'false'


def test_live_preview_uses_existing_interval_and_bounds_native_cloud_size(tmp_path):
    params = backend().mapping_parameters(tmp_path / 'map.db', '/private/rgb', {
        'max_pending': 10, 'voxel_size_m': .08, 'max_working_nodes': 300, 'max_update_ms': 100,
        'preview_interval_s': .75, 'preview_max_points': 12000, 'rgb_input': {'topic': '/rgb'}})
    assert params['latch'] is True
    assert params['motus_preview_max_points'] == 12000
    assert params['motus_preview_interval'] == .75


@pytest.mark.parametrize('options,match', [({'exit_code': 7}, 'exit'),
    ({'invalid_db': True}, 'database'), ({'ignore_interrupt': True}, 'timed out')])
def test_failed_or_incomplete_stop_never_reports_saved_and_retains_data(tmp_path, options, match):
    process = running(tmp_path, **options)
    try:
        with pytest.raises(RuntimeError, match=match):
            process.close(timeout_s=.1 if options.get('ignore_interrupt') else 3)
        assert process.database_path.exists()
        assert process.parameter_path.exists()
    finally:
        if process.poll() is None:
            process._process.kill()
            process._process.wait(timeout=3)


def test_unavailable_runtime_fails_without_starting_a_process(monkeypatch):
    module = backend()
    def missing():
        raise RuntimeError('rtabmap_slam executable unavailable')
    monkeypatch.setattr(module, 'resolve_executable', missing)
    with pytest.raises(RuntimeError, match='rtabmap_slam'):
        module.require_runtime()


def test_gracefully_closed_engine_with_no_nodes_is_valid_but_reports_empty_capture(tmp_path):
    script = native_script(tmp_path)
    script.write_text(script.read_text().replace("db.execute('INSERT INTO Node VALUES(1)')", 'pass'))
    module = backend()
    process = module.RtabmapProcess(tmp_path/'empty'/'rtabmap.db', '/private/empty',
        {'voxel_size_m': .08, 'max_working_nodes': 300, 'max_update_ms': 100,
         'max_pending': 2}, executable=script)
    process.start()
    deadline = time.monotonic()+10
    while not process.database_path.with_suffix('.ready').exists():
        assert time.monotonic() < deadline
        time.sleep(.01)
    process.close(timeout_s=3)
    assert process.mapped_nodes == 0


@pytest.mark.parametrize('options', [{'ignore_terminate': True}, {'terminate_success': True}])
def test_timeout_reaps_native_child_and_never_converts_forced_exit_into_saved(tmp_path, options):
    process = running(tmp_path, ignore_interrupt=True, **options)
    try:
        with pytest.raises(RuntimeError, match='timed out|still stopping'):
            process.close(timeout_s=.05)
        assert process.poll() is not None, 'timed-out native child must not outlive its owner'
        assert process.database_path.is_file()
        with pytest.raises(RuntimeError, match='forced|timed out|finalize'):
            process.close(timeout_s=.05)
    finally:
        if process.poll() is None:
            process._process.kill(); process._process.wait(timeout=3)


def test_mapping_parameters_are_available_without_creating_runtime_or_files(tmp_path):
    value = backend().mapping_parameters(tmp_path/'unused'/'map.db', '/isolated/s0',
        {'voxel_size_m': .12, 'max_working_nodes': 50, 'max_update_ms': 80, 'max_pending': 3})
    assert value['database_path'] == str(tmp_path/'unused'/'map.db')
    assert value['frame_id'] == 'isolated/s0/base' and value['map_frame_id'] == 'isolated/s0/map'
    assert value['Grid/3D'] == 'true' and value['Rtabmap/MemoryThr'] == '50'
    assert not (tmp_path/'unused').exists()


def test_native_defaults_preserved_and_whitelist_rejects_unknown(tmp_path):
    from plugins.pointcloud_slam_rtabmap import mapping_parameters
    settings=dict(max_pending=2,voxel_size_m=.08,max_working_nodes=300,max_update_ms=100)
    before=mapping_parameters(tmp_path/'map.db','/scope',settings)
    assert 'RGBD/LinearUpdate' not in before and 'RGBD/AngularUpdate' not in before
    changed=mapping_parameters(tmp_path/'map.db','/scope',dict(settings,native_parameters={'RGBD/LinearUpdate':.2}))
    assert changed['RGBD/LinearUpdate']=='0.2'
    assert {k:v for k,v in changed.items() if k!='RGBD/LinearUpdate'}==before
    scheduled=mapping_parameters(tmp_path/'map.db','/scope',dict(settings,native_parameters={'Rtabmap/DetectionRate':0.}))
    assert scheduled['Rtabmap/DetectionRate']=='0.0'
    assert {k:v for k,v in scheduled.items() if k!='Rtabmap/DetectionRate'}==before
    with pytest.raises(ValueError):mapping_parameters(tmp_path/'map.db','/scope',dict(settings,native_parameters={'Optimizer/Strategy':2}))


def test_mapping_child_receives_own_buffered_dds_profile(monkeypatch, tmp_path):
    import os
    from pathlib import Path
    import xml.etree.ElementTree as ET
    module = backend()
    profile = tmp_path/'source.xml'
    profile.write_text('<profiles><transport_descriptors><transport_descriptor>'
        '<transport_id>local</transport_id><type>UDPv4</type>'
        '<interfaceWhiteList><address>127.0.0.1</address></interfaceWhiteList>'
        '</transport_descriptor></transport_descriptors></profiles>')
    monkeypatch.setenv('FASTRTPS_DEFAULT_PROFILES_FILE', str(profile))
    popen = module.subprocess.Popen
    environments = []
    def launch(*args, **kwargs):
        env = kwargs.get('env')
        assert env is not None
        private = Path(env['FASTRTPS_DEFAULT_PROFILES_FILE'])
        assert private != profile and private.is_file()
        tree = ET.parse(private)
        assert tree.find('.//receiveBufferSize').text == '1048576'
        assert tree.find('.//interfaceWhiteList/address').text == '127.0.0.1'
        assert os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] == str(profile)
        environments.append(private)
        return popen(*args, **kwargs)
    monkeypatch.setattr(module.subprocess, 'Popen', launch)
    process = running(tmp_path)
    process.close(timeout_s=3)
    assert len(environments) == 1


def test_scan_only_proximity_has_an_odometry_guess(tmp_path):
    value = backend().mapping_parameters(tmp_path/'map.db', '/isolated/s0',
        dict(max_pending=2, voxel_size_m=.08, max_working_nodes=100, max_update_ms=100))
    assert value['RGBD/ProximityOdomGuess'] == 'true'
    assert value['RGBD/ProximityPathMaxNeighbors'] == '1'
    assert value['Reg/Strategy'] == '1'
    assert value['approx_sync'] is False


def test_rgb_recovery_fails_before_launch_with_an_unpatched_native_runtime(tmp_path, monkeypatch):
    module = backend()
    executable = tmp_path/'runtime/lib/rtabmap_slam/rtabmap'
    executable.parent.mkdir(parents=True)
    executable.write_text('#!/bin/sh\nexit 0\n'); executable.chmod(0o755)
    monkeypatch.setattr(module, 'resolve_executable', lambda: executable)
    process = module.RtabmapProcess(tmp_path/'session/map.db', '/scope', dict(
        rgb_input={}, max_pending=2, voxel_size_m=.08, max_working_nodes=100, max_update_ms=100))
    with pytest.raises(RuntimeError, match='visual recovery'):
        process.start()
    assert process._process is None


def test_restored_process_preserves_existing_database_nodes(tmp_path):
    script = native_script(tmp_path)
    script.write_text(script.read_text().replace('CREATE TABLE Node', 'CREATE TABLE IF NOT EXISTS Node'))
    path = tmp_path/'restored.db'
    with sqlite3.connect(path) as db:
        db.executescript('CREATE TABLE Node(id INTEGER PRIMARY KEY); INSERT INTO Node VALUES(42);')
    process = backend().RtabmapProcess(path, '/private/resumed', dict(max_pending=2,
        voxel_size_m=.08,max_working_nodes=300,max_update_ms=100), executable=script, restored=True)
    process.start()
    try:
        deadline = time.monotonic()+5
        while not path.with_suffix('.ready').exists():
            assert time.monotonic()<deadline
            time.sleep(.01)
    finally:
        process.close(timeout_s=3)
    with sqlite3.connect(path) as db:
        assert db.execute('SELECT id FROM Node ORDER BY id').fetchall() == [(1,), (42,)]


def test_external_capture_mount_sends_pose_and_scan_on_one_native_input(tmp_path):
    params = backend().mapping_parameters(tmp_path / 'map.db', '/private/rgb', {
        'max_pending': 10, 'voxel_size_m': .08, 'max_working_nodes': 300,
        'max_update_ms': 100, 'rgb_input': {'topic': '/rgb'},
        'capture_mount': {'interpolate': True}})
    assert params['subscribe_sensor_data'] is True
    assert params['subscribe_odom'] is False
    assert params['motus_paired_sensor_odom'] is True
    assert params['Rtabmap/DetectionRate'] == '0'


def test_native_overrides_support_gravity_constraints_and_reject_bad_types(tmp_path):
    mod = backend()
    params = mod.mapping_parameters(tmp_path / 'grav.db', '/private/grav', {
        'max_pending': 10, 'voxel_size_m': .08, 'max_working_nodes': 300,
        'max_update_ms': 100,
        'native_parameters': {'Optimizer/GravitySigma': 0.15, 'Mem/UseOdomGravity': True},
    })
    assert params['Optimizer/GravitySigma'] == '0.15'
    assert params['Mem/UseOdomGravity'] == 'true'
    assert 'Reg/Force3DoF' not in params
    planar = mod.mapping_parameters(tmp_path / 'grav.db', '/private/grav', {
        'max_pending': 10, 'voxel_size_m': .08, 'max_working_nodes': 300,
        'max_update_ms': 100, 'force_3dof': True,
    })
    assert planar['Reg/Force3DoF'] == 'true'
    assert mod.native_overrides({'Mem/UseOdomGravity': False}) == {'Mem/UseOdomGravity': 'false'}
    assert mod.native_overrides({'Reg/Force3DoF': False}) == {'Reg/Force3DoF': 'false'}
    for bad in (
        {'Optimizer/GravitySigma': -0.1},
        {'Optimizer/GravitySigma': True},
        {'Optimizer/GravitySigma': float('nan')},
        {'Mem/UseOdomGravity': 'true'},
        {'Mem/UseOdomGravity': 1},
    ):
        with pytest.raises(ValueError, match='unsupported native parameter/value'):
            mod.native_overrides(bad)


def test_g2o_runtime_detection_enables_robust_optimizer(tmp_path, monkeypatch):
    mod = backend()
    cfg = {'max_pending': 10, 'voxel_size_m': .08, 'max_working_nodes': 300, 'max_update_ms': 100}
    monkeypatch.setattr(mod, '_g2o_available', lambda: True)
    params = mod.mapping_parameters(tmp_path / 'g2o.db', '/private/g2o', cfg)
    assert params['Optimizer/Strategy'] == '1'
    assert 'Optimizer/Robust' not in params
    assert params['Optimizer/GravitySigma'] == '0.3'
    assert params['Mem/UseOdomGravity'] == 'true'
    planar = mod.mapping_parameters(tmp_path / 'g2o_3dof.db', '/private/g2o', dict(cfg, force_3dof=True))
    assert planar['Reg/Force3DoF'] == 'true'
    assert 'Optimizer/GravitySigma' not in planar
    assert 'Mem/UseOdomGravity' not in planar
    monkeypatch.setattr(mod, '_g2o_available', lambda: False)
    toro = mod.mapping_parameters(tmp_path / 'toro.db', '/private/toro', cfg)
    assert toro['Optimizer/Strategy'] == '0'
    assert 'Optimizer/Robust' not in toro
    assert 'Optimizer/GravitySigma' not in toro
    assert 'Mem/UseOdomGravity' not in toro


def test_reprocess_database_skips_when_unavailable_and_atomically_replaces_on_success(tmp_path, monkeypatch):
    from pathlib import Path
    import sqlite3
    import subprocess
    mod = backend()
    db = tmp_path / 'seg.db'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
        conn.executemany('INSERT INTO Node(id) VALUES (?)', [(1,), (2,), (3,)])

    monkeypatch.setattr(mod.shutil, 'which', lambda name: None)
    assert mod.reprocess_database(db) is False

    seen_cmd = []
    def _fake_run(cmd, **kw):
        seen_cmd.extend(cmd)
        out_path = Path(cmd[-1])
        with sqlite3.connect(out_path) as conn:
            conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
            conn.executemany('INSERT INTO Node(id) VALUES (?)', [(1,), (2,), (3,), (4,)])
        return subprocess.CompletedProcess(cmd, 0, b'', b'')

    monkeypatch.setattr(mod.shutil, 'which', lambda name: '/usr/local/bin/rtabmap-reprocess')
    monkeypatch.setattr(mod.subprocess, 'run', _fake_run)
    assert mod.reprocess_database(db, use_g2o=True, force_3dof=True, voxel_size_m=0.06, max_obstacle_height_m=2.0) is True
    assert '--Optimizer/Strategy' in seen_cmd and '1' in seen_cmd
    assert '--Optimizer/Robust' not in seen_cmd
    assert '--Reg/Force3DoF' in seen_cmd
    assert '--RGBD/ProximityOdomGuess' in seen_cmd and '--RGBD/ProximityAngle' in seen_cmd and '60' in seen_cmd
    assert '--Icp/MaxCorrespondenceDistance' in seen_cmd and '0.3' in seen_cmd
    assert '--Icp/VoxelSize' in seen_cmd and '0.06' in seen_cmd
    assert '--Grid/MaxObstacleHeight' in seen_cmd and '2.0' in seen_cmd
    assert '--Optimizer/GravitySigma' not in seen_cmd
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT COUNT(*) FROM Node').fetchone()[0] == 4


def test_reprocess_database_auto_detects_rgb_images_for_hybrid_loop_closure(tmp_path, monkeypatch):
    from pathlib import Path
    import subprocess
    mod = backend()
    monkeypatch.setattr(mod.shutil, 'which', lambda name: '/usr/local/bin/rtabmap-reprocess')

    def _run_with_capture(db_path):
        seen = []
        def _fake_run(cmd, **kw):
            seen.extend(cmd)
            out_path = Path(cmd[-1])
            with sqlite3.connect(out_path) as conn:
                conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
                conn.executemany('INSERT INTO Node(id) VALUES (?)', [(1,), (2,), (3,)])
            return subprocess.CompletedProcess(cmd, 0, b'', b'')
        monkeypatch.setattr(mod.subprocess, 'run', _fake_run)
        assert mod.reprocess_database(db_path, use_g2o=True, voxel_size_m=0.08) is True
        return seen

    def _flag(cmd, name):
        idx = cmd.index(name)
        return cmd[idx + 1]

    # DB with RGB keyframes in Data.image -> Reg/Strategy=2 + visual/ICP/grid precision params
    rgb_db = tmp_path / 'rgb.db'
    with sqlite3.connect(rgb_db) as conn:
        conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
        conn.execute('CREATE TABLE Data(id INTEGER PRIMARY KEY, image BLOB)')
        conn.executemany('INSERT INTO Node(id) VALUES (?)', [(1,), (2,), (3,)])
        conn.execute('INSERT INTO Data(id, image) VALUES (1, ?)', (b'\xff\xd8\xff\xe0fakejpeg',))
    rgb_cmd = _run_with_capture(rgb_db)
    assert _flag(rgb_cmd, '--Reg/Strategy') == '0'
    assert _flag(rgb_cmd, '--Vis/MinInliers') == '15'
    assert _flag(rgb_cmd, '--Kp/MaxFeatures') == '800'
    assert _flag(rgb_cmd, '--Vis/MinDepth') == '0.2'
    assert _flag(rgb_cmd, '--Vis/MaxDepth') == '4.5'
    assert _flag(rgb_cmd, '--GFTT/MinDistance') == '10'
    assert _flag(rgb_cmd, '--RGBD/NeighborLinkRefining') == 'false'
    assert _flag(rgb_cmd, '--Icp/PointToPlane') == 'true'
    assert _flag(rgb_cmd, '--Icp/CorrespondenceRatio') == '0.2'
    assert _flag(rgb_cmd, '--Icp/MaxTranslation') == '0.5'
    assert _flag(rgb_cmd, '--Icp/MaxRotation') == '0.5'
    assert _flag(rgb_cmd, '--Icp/OutlierRatio') == '0.7'
    assert _flag(rgb_cmd, '--Icp/RangeMax') == '4.5'
    assert _flag(rgb_cmd, '--Mem/UseOdomGravity') == 'true'
    assert _flag(rgb_cmd, '--Rtabmap/DetectionRate') == '0'
    assert _flag(rgb_cmd, '--RGBD/CreateOccupancyGrid') == 'true'
    assert _flag(rgb_cmd, '--RGBD/OptimizeMaxError') == '3.0'
    assert _flag(rgb_cmd, '--RGBD/ProximityMergedScanCovFactor') == '10'
    assert _flag(rgb_cmd, '--Grid/3D') == 'false'
    assert _flag(rgb_cmd, '--Grid/NoiseFilteringRadius') == '0.20'
    assert _flag(rgb_cmd, '--Grid/NoiseFilteringMinNeighbors') == '4'
    assert _flag(rgb_cmd, '--Grid/RayTracing') == 'false'
    assert _flag(rgb_cmd, '--Grid/RangeMax') == '4.0'

    # DB with empty/NULL Data.image -> stays ICP-only (Reg/Strategy=1)
    scan_db = tmp_path / 'scan_only.db'
    with sqlite3.connect(scan_db) as conn:
        conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
        conn.execute('CREATE TABLE Data(id INTEGER PRIMARY KEY, image BLOB)')
        conn.executemany('INSERT INTO Node(id) VALUES (?)', [(1,), (2,), (3,)])
        conn.execute('INSERT INTO Data(id, image) VALUES (1, NULL)')
        conn.execute('INSERT INTO Data(id, image) VALUES (2, ?)', (b'',))
    scan_cmd = _run_with_capture(scan_db)
    assert _flag(scan_cmd, '--Reg/Strategy') == '1'
    assert '--Vis/MinInliers' not in scan_cmd
    assert _flag(scan_cmd, '--Icp/PointToPlane') == 'true'
    assert _flag(scan_cmd, '--Icp/RangeMax') == '4.5'
    assert _flag(scan_cmd, '--Rtabmap/DetectionRate') == '0'
    assert _flag(scan_cmd, '--RGBD/CreateOccupancyGrid') == 'true'
    assert _flag(scan_cmd, '--RGBD/OptimizeMaxError') == '3.0'
    assert _flag(scan_cmd, '--RGBD/ProximityMergedScanCovFactor') == '10'
    assert _flag(scan_cmd, '--Grid/3D') == 'false'
    assert _flag(scan_cmd, '--Grid/NoiseFilteringRadius') == '0.20'
    assert _flag(scan_cmd, '--Grid/NoiseFilteringMinNeighbors') == '4'
    assert _flag(scan_cmd, '--Grid/RayTracing') == 'true'
    assert _flag(scan_cmd, '--Grid/RangeMax') == '4.0'


def test_mapping_parameters_enable_point_to_plane_icp_and_rgb_depth_bounds(tmp_path):
    mod = backend()
    base = {'max_pending': 10, 'voxel_size_m': .08, 'max_working_nodes': 300, 'max_update_ms': 100}
    scan = mod.mapping_parameters(tmp_path / 'scan.db', '/private/s', base)
    assert scan['Icp/PointToPlane'] == 'true'
    assert scan['Icp/PointToPlaneK'] == '10'
    assert scan['Icp/PointToPlaneMinComplexity'] == '0.02'
    assert 'Vis/MaxDepth' not in scan
    rgb = mod.mapping_parameters(tmp_path / 'rgb.db', '/private/r', dict(base, rgb_input={'topic': '/rgb'}))
    assert rgb['Icp/PointToPlane'] == 'true'
    assert rgb['Vis/MinDepth'] == '0.2'
    assert rgb['Vis/MaxDepth'] == '4.5'
    assert rgb['GFTT/MinDistance'] == '10'


def test_reprocess_database_scales_default_timeout_with_node_count_and_honors_explicit_timeout(tmp_path, monkeypatch):
    from pathlib import Path
    import subprocess
    mod = backend()
    monkeypatch.setattr(mod.shutil, 'which', lambda name: '/usr/local/bin/rtabmap-reprocess')

    def _run_for(node_count, *, timeout_s=None):
        db = tmp_path / f'nodes_{node_count}_{timeout_s}.db'
        with sqlite3.connect(db) as conn:
            conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
            conn.executemany('INSERT INTO Node(id) VALUES (?)', [(i,) for i in range(1, node_count + 1)])
        seen_timeout = []

        def _fake_run(cmd, **kw):
            seen_timeout.append(kw.get('timeout'))
            out_path = Path(cmd[-1])
            with sqlite3.connect(out_path) as conn:
                conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
                conn.executemany('INSERT INTO Node(id) VALUES (?)', [(i,) for i in range(1, node_count + 1)])
            return subprocess.CompletedProcess(cmd, 0, b'', b'')

        monkeypatch.setattr(mod.subprocess, 'run', _fake_run)
        kw = {} if timeout_s is None else {'timeout_s': timeout_s}
        assert mod.reprocess_database(db, use_g2o=True, **kw) is True
        return seen_timeout[0]

    assert _run_for(10) == pytest.approx(120.0)
    assert _run_for(700) == pytest.approx(385.0)
    assert _run_for(1072) == pytest.approx(589.6)
    assert _run_for(2000) == pytest.approx(900.0)
    assert _run_for(700, timeout_s=45.0) == pytest.approx(45.0)


def test_mapping_and_reprocess_disable_unlinked_node_bloat_and_tune_dynamic_clearing_logodds(tmp_path, monkeypatch):
    import math
    from pathlib import Path
    import subprocess

    mod = backend()
    base = {'max_pending': 10, 'voxel_size_m': .08, 'max_working_nodes': 300, 'max_update_ms': 100}
    params = mod.mapping_parameters(tmp_path / 'live.db', '/private/dyn', dict(base, rgb_input={'topic': '/rgb'}))
    assert params['Mem/NotLinkedNodesKept'] == 'false'
    assert params['Grid/3D'] == 'true'
    assert params['Grid/RayTracing'] == 'false'
    for key, expected in mod.DYNAMIC_GRID_PARAMETERS.items():
        assert params[key] == expected

    # Verify log-odds clearing behavior directly from DYNAMIC_GRID_PARAMETERS:
    def _lo(key):
        p = float(mod.DYNAMIC_GRID_PARAMETERS[key])
        return math.log(p / (1.0 - p))

    l_hit = _lo('GridGlobal/ProbHit')
    l_miss = _lo('GridGlobal/ProbMiss')
    l_max = _lo('GridGlobal/ProbClampingMax')
    l_min = _lo('GridGlobal/ProbClampingMin')
    l_thr = _lo('GridGlobal/OccupancyThr')
    assert l_hit + l_miss > 0.0  # Overhanging obstacle over visible floor never cancels out.
    assert l_max + 2 * l_miss > l_thr  # Static wall resists 2 stray misses.
    assert l_max + 3 * l_miss < l_thr  # Saturated removed obstacle clears in 3 revisit misses.
    assert l_min + 2 * l_hit < l_thr   # Empty floor resists 2 stray hits.
    assert l_min + 3 * l_hit > l_thr   # Newly placed obstacle registers in 3 hits.

    # Mem/NotLinkedNodesKept stays explicitly overridable via native_overrides.
    overridden = mod.mapping_parameters(
        tmp_path / 'ov.db', '/private/ov',
        dict(base, native_parameters={'Mem/NotLinkedNodesKept': True}),
    )
    assert overridden['Mem/NotLinkedNodesKept'] == 'true'

    # Reprocess passes --Mem/NotLinkedNodesKept false and all --GridGlobal/* clearing flags.
    monkeypatch.setattr(mod.shutil, 'which', lambda name: '/usr/local/bin/rtabmap-reprocess')
    db = tmp_path / 'reprocess_dyn.db'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
        conn.executemany('INSERT INTO Node(id) VALUES (?)', [(1,), (2,), (3,)])
    seen = []

    def _fake_run(cmd, **kw):
        seen.extend(cmd)
        out_path = Path(cmd[-1])
        with sqlite3.connect(out_path) as conn:
            conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
            conn.executemany('INSERT INTO Node(id) VALUES (?)', [(1,), (2,), (3,)])
        return subprocess.CompletedProcess(cmd, 0, b'', b'')

    monkeypatch.setattr(mod.subprocess, 'run', _fake_run)
    assert mod.reprocess_database(db, use_g2o=True) is True

    def _flag(name):
        return seen[seen.index(name) + 1]

    assert _flag('--Mem/NotLinkedNodesKept') == 'false'
    assert _flag('--Grid/3D') == 'false'
    assert _flag('--Grid/RayTracing') == 'true'
    for key, expected in mod.DYNAMIC_GRID_PARAMETERS.items():
        assert _flag('--' + key) == expected


def test_reprocess_database_accepts_pruned_unlinked_stationary_nodes_and_logs_failures(tmp_path, monkeypatch, caplog):
    import logging
    from pathlib import Path
    import subprocess

    mod = backend()
    monkeypatch.setattr(mod.shutil, 'which', lambda name: '/usr/local/bin/rtabmap-reprocess')

    def _make_bloated_db(path):
        # 20 total nodes: 8 linked pose-graph nodes (1..8) + 12 unlinked stationary nodes (9..20)
        # that carry only Link.type=9 self-gravity links, matching Bumi's 0.db structure.
        with sqlite3.connect(path) as conn:
            conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY, weight INTEGER)')
            conn.execute('CREATE TABLE Link(from_id INTEGER, to_id INTEGER, type INTEGER)')
            conn.executemany('INSERT INTO Node VALUES(?,?)',
                             [(i, 0 if i <= 8 else -1) for i in range(1, 21)])
            conn.executemany('INSERT INTO Link VALUES(?,?,?)',
                             [(i, i + 1, 0) for i in range(1, 8)] +
                             [(i, i, 9) for i in range(1, 21)])

    # Case 1: Reprocess drops the 12 unlinked stationary rows (20 -> 8 linked nodes) -> succeeds!
    db_ok = tmp_path / 'bloated_ok.db'
    _make_bloated_db(db_ok)

    def _run_pruned(cmd, **kw):
        out_path = Path(cmd[-1])
        with sqlite3.connect(out_path) as conn:
            conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
            conn.executemany('INSERT INTO Node VALUES(?)', [(i,) for i in range(1, 9)])
        return subprocess.CompletedProcess(cmd, 0, b'', b'')

    monkeypatch.setattr(mod.subprocess, 'run', _run_pruned)
    assert mod.reprocess_database(db_ok, use_g2o=True) is True
    with sqlite3.connect(db_ok) as conn:
        assert conn.execute('SELECT COUNT(*) FROM Node').fetchone()[0] == 8

    # Case 2: Truncated output drops real linked nodes (8 linked -> only 3) -> rejected with warning!
    db_trunc = tmp_path / 'bloated_trunc.db'
    _make_bloated_db(db_trunc)

    def _run_truncated(cmd, **kw):
        out_path = Path(cmd[-1])
        with sqlite3.connect(out_path) as conn:
            conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)')
            conn.executemany('INSERT INTO Node VALUES(?)', [(1,), (2,), (3,)])
        return subprocess.CompletedProcess(cmd, 0, b'', b'')

    monkeypatch.setattr(mod.subprocess, 'run', _run_truncated)
    with caplog.at_level(logging.WARNING, logger='plugins.pointcloud_slam_rtabmap'):
        assert mod.reprocess_database(db_trunc, use_g2o=True) is False
    assert any('node count too low' in rec.getMessage() for rec in caplog.records)
    with sqlite3.connect(db_trunc) as conn:
        assert conn.execute('SELECT COUNT(*) FROM Node').fetchone()[0] == 20

    # Case 3: Non-zero exit logs stderr detail instead of failing silently.
    db_err = tmp_path / 'bloated_err.db'
    _make_bloated_db(db_err)
    monkeypatch.setattr(mod.subprocess, 'run',
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 2, b'', b'rtabmap-reprocess boom'))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='plugins.pointcloud_slam_rtabmap'):
        assert mod.reprocess_database(db_err, use_g2o=True) is False
    assert any('rc=2' in rec.getMessage() and 'rtabmap-reprocess boom' in rec.getMessage()
               for rec in caplog.records)


def test_read_node_stamps_and_remap_places_by_stamp(tmp_path):
    mod = backend()

    missing = tmp_path / 'missing.db'
    assert mod.read_node_stamps(missing) == {}

    corrupt = tmp_path / 'corrupt.db'
    corrupt.write_text('not sqlite')
    assert mod.read_node_stamps(corrupt) == {}

    old_db = tmp_path / 'pre_reprocess.db'
    with sqlite3.connect(old_db) as conn:
        conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY, stamp REAL)')
        conn.executemany('INSERT INTO Node(id, stamp) VALUES (?, ?)', [
            (16, 100.0),
            (110, 200.5),
            (141, 300.25),
            (654, 400.75),
            (700, 999.0),
            (800, None),
        ])

    new_db = tmp_path / 'post_reprocess.db'
    with sqlite3.connect(new_db) as conn:
        conn.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY, stamp REAL)')
        conn.executemany('INSERT INTO Node(id, stamp) VALUES (?, ?)', [
            (1, 100.05),
            (2, 200.50),
            (3, 300.10),
            (4, 401.25),
            (16, 550.0),  # Unrelated renumbered node reusing pre-reprocess id 16.
        ])

    old_stamps = mod.read_node_stamps(old_db)
    new_stamps = mod.read_node_stamps(new_db)
    assert old_stamps == {16: 100.0, 110: 200.5, 141: 300.25, 654: 400.75, 700: 999.0}
    assert new_stamps == {1: 100.05, 2: 200.5, 3: 300.1, 4: 401.25, 16: 550.0}

    places = [
        {'name': 'p16', 'node_id': 16, 'position': [1.0, 0.0, 0.0]},
        {'name': 'p110', 'node_id': 110},
        {'name': 'p141', 'node_id': 141},
        {'name': 'p654', 'node_id': 654},
        {'name': 'too_far', 'node_id': 700},
        {'name': 'missing_in_old', 'node_id': 999},
        {'name': 'no_node_id', 'position': [0.0, 0.0, 0.0]},
    ]
    mod.remap_places_by_stamp(places, old_stamps, new_stamps)
    by_name = {p['name']: p for p in places}
    assert by_name['p16']['node_id'] == 1
    assert by_name['p110']['node_id'] == 2
    assert by_name['p141']['node_id'] == 3
    assert by_name['p654']['node_id'] == 4
    assert 'node_id' not in by_name['too_far']
    assert 'node_id' not in by_name['missing_in_old']
    assert 'node_id' not in by_name['no_node_id']

    # Empty new_stamps also drops stale node_id rather than leaving it to collide.
    stale = [{'name': 'p16', 'node_id': 16}]
    mod.remap_places_by_stamp(stale, old_stamps, {})
    assert 'node_id' not in stale[0]
