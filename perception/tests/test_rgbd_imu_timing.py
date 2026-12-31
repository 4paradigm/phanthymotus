"""Regression cases from the deployed main-process IMU timing trace."""
import threading

import numpy as np
import pytest

from test_rgbd_imu import aid, packet, session
from test_rgbd_fusion import warmed, source


@pytest.mark.parametrize('gap_ns', [100_096_000, 110_105_856, 150_000_000])
def test_bounded_imu_gap_keeps_capture_time_and_integrates_attitude(gap_ns):
    imu = aid()
    imu.observe(packet(), 1_001_000_000)
    stamp = 1_000_000_000 + gap_ns
    result = imu.observe(packet(stamp, angular_velocity=[0, 0, 1]), stamp+200_000_000)
    assert result['stamp_ns'] == stamp
    np.testing.assert_allclose(result['quaternion'],
                              [0, 0, np.sin(gap_ns/2e9), np.cos(gap_ns/2e9)], atol=1e-9)


def test_larger_numeric_imu_gap_is_consumed():
    imu=aid();imu.observe(packet(),1_001_000_000)
    out=imu.observe(packet(1_150_000_001),1_350_000_001)
    assert out['stamp_ns']==1_150_000_001 and imu.state=='active'


def test_fusion_propagates_bounded_gap_with_original_stamp_and_growing_uncertainty():
    fusion, stamp = warmed()
    before = fusion.filter.P.trace()
    end = stamp + 150_000_000
    fusion.observe_imu(source(end), end+200_000_000)
    fusion._propagate(end)
    assert fusion.filter.stamp == end
    assert fusion.filter.P.trace() > before
    np.testing.assert_allclose(fusion.filter.camera_pose()['position'], [0, 0, 0], atol=1e-8)
    assert np.linalg.eigvalsh(fusion.filter.P).min() >= -1e-12


@pytest.mark.parametrize('arrival', ['late', 'missing', 'stop'])
@pytest.mark.parametrize('prepared_s', [0., .04, .16])
def test_image_waits_boundedly_for_actual_imu_coverage(monkeypatch, arrival, prepared_s):
    obj, _, runtime, NS, _ = session(monkeypatch)
    elapsed = [prepared_s]
    monkeypatch.setattr(runtime.time, 'monotonic', lambda: elapsed[0])
    monkeypatch.setattr(runtime.time, 'time_ns', lambda: 1_020_000_000+round(elapsed[0]*1e9))
    obj.imu.observe(packet(), 1_001_000_000)
    stopped = [False]
    def wait(seconds):
        # Waiting must release the estimator lock so ingress/status can progress.
        result = []
        def check_lock():
            acquired = obj.lock.acquire(blocking=False)
            result.append(acquired)
            if acquired: obj.lock.release()
        t = threading.Thread(target=check_lock); t.start(); t.join()
        assert result == [True]
        elapsed[0] += seconds
        if arrival == 'stop': stopped[0] = True
        return stopped[0]
    obj.stop_event = NS(is_set=lambda: stopped[0], wait=wait)
    def drain():
        if arrival == 'late' and elapsed[0] >= .04 and obj.imu.last_stamp < 1_020_000_000:
            obj.imu.observe(packet(1_020_000_000), runtime.time.time_ns())
    obj._drain_imu = drain
    ready = obj._wait_for_imu(1_010_000_000, deadline=.15)
    assert ready is (arrival == 'late')
    assert elapsed[0] <= max(.151, prepared_s)
    if arrival == 'missing':
        assert elapsed[0] >= .15
        assert obj.imu.last_stamp == 1_000_000_000


def test_imu_ingress_stays_fresh_when_main_callbacks_contend_on_session_lock(monkeypatch):
    """Regression for Bumi 6.5 s IMU lag: IMU ingress runs on its own callback
    group without blocking on self.lock, keeping inertial_association brackets
    and 15.7 Hz warm_fusion coverage fresh."""
    import json
    import sys
    import time
    from types import SimpleNamespace as NS
    from plugins import rgbd_odometry_runtime as runtime
    from test_rgbd_odometry_contract import declarations as make_declarations
    from test_rgbd_odometry_recovery import assisted_runtime
    from test_rgbd_odometry_status import sessions  # noqa: F401
    from vision_stubs import _FakeExecutor

    assisted_runtime(monkeypatch)
    now = [20_000_000_000]
    seconds = [20.0]
    monkeypatch.setattr(runtime.time, 'time_ns', lambda: now[0])
    monkeypatch.setattr(time, 'monotonic', lambda: seconds[0])
    monkeypatch.setattr(runtime, 'require_runtime', lambda: '/offline/estimator')
    monkeypatch.setattr(runtime, 'require_rotation_hint_runtime', lambda path: None)
    monkeypatch.setattr(runtime.subprocess, 'Popen', lambda *a, **kw: NS(poll=lambda: None, wait=lambda **kw: 0, pid=1))
    monkeypatch.setattr(runtime.os, 'killpg', lambda pid, sig: None)
    real_thread = threading.Thread
    monkeypatch.setattr(runtime.threading, 'Thread', lambda **kw: NS(start=lambda: None, join=lambda **kw: None, is_alive=lambda: False))
    monkeypatch.setitem(sys.modules, 'geometry_msgs.msg', NS(
        QuaternionStamped=lambda: NS(
            header=NS(frame_id='', stamp=NS(sec=0, nanosec=0)),
            quaternion=NS(x=0., y=0., z=0., w=1.))))
    monkeypatch.setattr(sys.modules['std_msgs.msg'], 'String', lambda **kw: NS(**kw), raising=False)
    monkeypatch.setitem(sys.modules, 'rtabmap_msgs.msg', NS(RGBDImage=object, OdomInfo=object))
    monkeypatch.setitem(sys.modules, 'nav_msgs.msg', NS(Odometry=object))
    monkeypatch.setattr(sys.modules['rclpy.qos'], 'qos_profile_sensor_data', object(), raising=False)

    from plugins.rgbd_odometry_contract import validate_start_inputs
    calibration = validate_start_inputs(make_declarations(), ['/rgb', '/depth', '/imu'], True)
    calibration.update(imu_assisted=True, short_term_compensation=True, depth_geometry=False,
                       inertial_association=True, _start_with_rotation_only=True)
    obj = runtime.RgbdSession(calibration, _FakeExecutor(), '/rgbd_odometry/i_one/state/odom')
    monkeypatch.setattr(runtime.threading, 'Thread', real_thread)
    offered_hints = []
    obj.rotation_hints.publisher.publish = offered_hints.append
    try:
        # Simulate slow visual/watchdog work holding self.lock while IMU
        # packets arrive at ~15.7 Hz (63.7 ms period) on the dedicated callback group.
        imu_period_ns = 63_700_000
        start = 20_000_000_000
        imu_t = start
        relocked = False
        for k in range(25):
            visual_stamp = start + k * 200_000_000  # 5 Hz visual
            # Visual result arrives 250 ms after capture (typical native latency).
            wall = visual_stamp + 250_000_000
            seconds[0] = wall / 1e9
            now[0] = wall
            # Enqueue fresh IMU packets up to wall - 10 ms WHILE self.lock is held.
            with obj.lock:
                received = []
                def feed_imu():
                    nonlocal imu_t
                    while imu_t <= wall - 10_000_000:
                        p = packet(
                            imu_t,
                            stamp_source='read_completion',
                            camera_frame_id='camera_optical',
                            clock_id='camera-global',
                            translation_source='sdk_factory_extrinsics',
                            camera_from_gyro_translation=[0., 0., 0.],
                            camera_from_accel_translation=[0., 0., 0.],
                        )
                        obj._enqueue_imu(NS(data=json.dumps(p)))
                        received.append(imu_t)
                        imu_t += imu_period_ns
                t = threading.Thread(target=feed_imu)
                t.start()
                t.join(timeout=1.0)
                assert not t.is_alive(), 'IMU enqueue must not block on self.lock'
                assert received
            # Drain and offer a rotation hint for a fresh capture (wall - 40 ms).
            with obj.lock:
                obj._drain_imu()
                assert wall - obj.imu.last_stamp <= imu_period_ns + 20_000_000
                if k >= 2:
                    assert obj.rotation_hints.offer(obj.imu, wall - 40_000_000, wall)
            obj.gate.input(visual_stamp, now_ns=wall)
            header = NS(stamp=NS(sec=visual_stamp // 10**9, nanosec=visual_stamp % 10**9),
                        frame_id=obj.segment + '_odom')
            pose_msg = NS(header=header, child_frame_id='camera_optical',
                          pose=NS(pose=NS(position=NS(x=0., y=0., z=0.),
                                          orientation=NS(x=0., y=0., z=0., w=1.)),
                                  covariance=[.001 if i % 7 == 0 else 0. for i in range(36)]))
            info_msg = NS(header=header, lost=False, inliers=50)
            obj._result('pose', pose_msg)
            obj._result('info', info_msg)
            if obj._fusing():
                relocked = True
                break
        assert relocked, f'warm_fusion failed to relock: {obj._warm_fusion_info()}'
        assert obj._warm_relocks == 1
        assert obj.rotation_hints.offered >= 3
        assert obj.rotation_hints.skipped == 0
    finally:
        obj.close()


def test_mount_callback_parses_json_outside_session_lock(monkeypatch):
    from types import SimpleNamespace as NS
    from plugins import rgbd_odometry_runtime as runtime

    obj, _, _, _, _ = session(monkeypatch)
    observed = []
    faulted = []
    obj.mounts = NS(observe=lambda pkt, now: observed.append(pkt), fault=faulted.append)
    # Malformed JSON must not block before parsing, and still faults mounts once lock is released.
    parse_called = threading.Event()
    orig_loads = runtime.json.loads
    def tracked_loads(text):
        parse_called.set()
        return orig_loads(text)
    monkeypatch.setattr(runtime.json, 'loads', tracked_loads)
    with obj.lock:
        t = threading.Thread(target=lambda: obj._mount(NS(data='{"stamp_ns": 123}')))
        t.start()
        assert parse_called.wait(timeout=1.0), '_mount should parse JSON without waiting for self.lock'
    t.join(timeout=1.0)
    assert not t.is_alive()
    assert observed == [{'stamp_ns': 123}]
    obj._mount(NS(data='{invalid json'))
    assert len(faulted) == 1
