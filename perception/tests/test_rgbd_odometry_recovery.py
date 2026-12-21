"""Automatic recovery exercises real plugin/session lifecycle, without ROS processes."""
import sys
import time
from types import SimpleNamespace as NS

import pytest

from plugins import rgbd_odometry as module
from plugins import rgbd_odometry_runtime as runtime
from test_rgbd_odometry_contract import declarations
from test_rgbd_odometry_status import sessions, tracking, status
from vision_stubs import _FakeExecutor, _FakeNode


@pytest.fixture
def recovery(sessions, monkeypatch):
    _, now, _ = sessions
    seconds = [10.]
    monkeypatch.setattr(time, 'monotonic', lambda: seconds[0])
    card = module.RgbdOdometryPlugin({}, _FakeExecutor())
    args = dict(action='start', instance_id='one', input_topics=['/rgb', '/depth'],
                camera_info=declarations())
    assert card.dispatch('rgbd_odometry', args)['state'] == 'running'
    try:
        yield card, args, now, seconds
    finally:
        for session, *_ in card.instances.values(): session.process.returncode = 0
        card.shutdown()


def images(session, now):
    for kind in ('color', 'depth'):
        session._image(kind, NS(header=NS(frame_id='camera_optical',
            stamp=NS(sec=now//10**9, nanosec=now%10**9))))


def lose(card, now):
    old = card.instances['one'][0]
    old.process.returncode = 0
    old.gate.fault('visual covariance exceeds tracking bounds')
    if old.fusion is not None: old.fusion.fault(old.gate.reason)
    images(old, now)
    card._recover()
    return old


def test_lost_recovers_into_new_segment_with_fresh_origin_and_unchanged_ports(recovery):
    card, args, now, seconds = recovery
    old = card.instances['one'][0]
    tracking(old, [4., 6., 3.])
    ports = card.dispatch('rgbd_odometry', dict(action='info', instance_id='one'))['topic_out']
    lose(card, now[0])
    seconds[0] += .79
    card._recover()
    assert card.instances['one'][0] is old
    seconds[0] += .02
    card._recover()
    new = card.instances['one'][0]
    new.process.returncode = 0
    assert new is not old and new.segment != old.segment
    assert old.node.destroyed and old.log.closed
    assert new.gate.state == 'initializing' and new.gate.good == 0
    assert old.status_publisher.messages == [] or status(old)['status'] != 'idle'
    tracking(new, [9., 8., 7.])
    assert status(new)['displacement_m'] == 0.
    info = card.dispatch('rgbd_odometry', dict(action='info', instance_id='one'))
    assert info['topic_out'] == ports
    assert info['recovery']['restarts'] == 1
    assert info['recovery']['previous_segment'] == old.segment
    assert new.calibration == old.calibration


def test_missing_or_wrong_frame_input_cannot_restart_lost_instance(recovery):
    card, _, now, seconds = recovery
    old = lose(card, now[0])
    seconds[0] += 2.
    now[0] += 2_000_000_000
    card._recover()
    assert card.instances['one'][0] is old
    old._image('color', NS(header=NS(frame_id='wrong', stamp=NS(sec=3, nanosec=10_000_000))))
    card._recover()
    assert card.instances['one'][0] is old
    images(old, now[0])
    card._recover()
    assert card.instances['one'][0] is not old


def test_failed_candidate_is_retried_with_backoff_without_disposing_original(recovery, monkeypatch):
    card, _, now, seconds = recovery
    old = lose(card, now[0]); real = module.RgbdSession; attempts = []
    def unavailable(*args, **kwargs):
        attempts.append(seconds[0])
        raise RuntimeError('temporary estimator launch failure')
    monkeypatch.setattr(module, 'RgbdSession', unavailable)
    seconds[0] += 1.
    card._recover()
    card._recover()
    assert len(attempts) == 1 and not old.node.destroyed
    info = card.dispatch('rgbd_odometry', dict(action='info', instance_id='one'))
    assert info['status'] == 'lost'
    assert 'temporary estimator' in info['recovery']['error']
    seconds[0] += 1.49
    card._recover()
    assert len(attempts) == 1
    monkeypatch.setattr(module, 'RgbdSession', real)
    seconds[0] += .02
    card._recover()
    new = card.instances['one'][0]; new.process.returncode = 0
    assert new is not old and old.node.destroyed


def test_stop_and_shutdown_cancel_recovery_and_supervisor(recovery):
    card, _, now, seconds = recovery
    old = lose(card, now[0]); timer = card.recovery_timer
    assert card.dispatch('rgbd_odometry', dict(action='stop', instance_id='one'))['state'] == 'idle'
    seconds[0] += 10.
    timer.callback()
    assert not card.instances and old.node.destroyed
    node = card.recovery_node
    card.shutdown()
    assert node.destroyed
    timer.callback()
    assert not card.instances


def test_cleanup_failure_closes_candidate_and_keeps_original_for_explicit_stop(recovery, monkeypatch):
    card, _, now, seconds = recovery
    old = lose(card, now[0]); close = old.close; created = []; real = module.RgbdSession
    def candidate(*args, **kwargs):
        s = real(*args, **kwargs); s.process.returncode = 0; created.append(s); return s
    monkeypatch.setattr(module, 'RgbdSession', candidate)
    def fail(**kwargs):
        tracking(created[0], [99., 99., 99.])  # candidate's private callback runs during old join
        raise RuntimeError('old worker did not stop')
    monkeypatch.setattr(old, 'close', fail)
    seconds[0] += 1.
    card._recover()
    assert card.instances['one'][0] is old and not old.node.destroyed
    assert len(created) == 1 and created[0].node.destroyed
    assert not created[0].status_publisher.messages  # a rejected candidate must not report idle
    assert not created[0].publisher.messages
    assert 'old worker' in card.recovery['one']['error']
    monkeypatch.setattr(old, 'close', close)


def test_failed_candidate_constructor_cannot_publish_idle_over_live_lost_session(recovery, monkeypatch):
    card, _, now, seconds = recovery
    old = lose(card, now[0]); seconds[0] += 1.
    def unavailable(*args, **kwargs): raise RuntimeError('native spawn failed')
    monkeypatch.setattr(runtime.subprocess, 'Popen', unavailable)
    card._recover()
    candidate_node = _FakeNode.instances[-1]
    assert candidate_node.destroyed and not old.node.destroyed
    assert card.instances['one'][0] is old
    assert all(not p.messages for p in candidate_node.publishers if p.topic.endswith('/status'))


def test_failed_candidate_cleanup_remains_owned_until_explicit_stop(recovery, monkeypatch):
    card, args, now, seconds = recovery
    old = lose(card, now[0]); old_close = old.close; created = []; real = module.RgbdSession
    def fail_old(**kw): raise RuntimeError('old worker stuck')
    def candidate(*args, **kwargs):
        s = real(*args, **kwargs); s.process.returncode = 0; created.append((s, s.close))
        def fail(**kw): raise RuntimeError('candidate worker stuck')
        s.close = fail
        return s
    monkeypatch.setattr(old, 'close', fail_old)
    monkeypatch.setattr(module, 'RgbdSession', candidate)
    seconds[0] += 1.
    card._recover()
    staged, close = created[0]
    assert card.retiring['one'] is staged
    assert 'old worker stuck' in card.recovery['one']['error']
    assert 'candidate worker stuck' in card.recovery['one']['error']
    seconds[0] += 10.
    card._recover()
    assert len(created) == 1  # no further candidates while cleanup is unresolved
    monkeypatch.setattr(old, 'close', old_close)
    assert card.dispatch('rgbd_odometry', dict(action='stop', instance_id='one'))['state'] == 'error'
    assert old.node.destroyed and 'one' not in card.instances
    monkeypatch.setattr(module, 'RgbdSession', real)
    try:
        assert card.dispatch('rgbd_odometry', args)['state'] == 'error'
    finally:
        staged.close = close
    assert card.dispatch('rgbd_odometry', dict(action='stop', instance_id='one'))['state'] == 'idle'
    assert old.node.destroyed and staged.node.destroyed and not card.retiring


def test_recovery_does_not_replace_healthy_other_instance(recovery):
    card, args, now, seconds = recovery
    card.dispatch('rgbd_odometry', dict(args, instance_id='two'))
    other = card.instances['two'][0]; other.process.returncode = 0
    old = lose(card, now[0]); seconds[0] += 1.
    card._recover()
    assert card.instances['one'][0] is not old
    assert card.instances['two'][0] is other and not other.node.destroyed


def test_lost_image_ingress_updates_freshness_without_feeding_retired_estimator(recovery):
    card, _, now, _ = recovery
    old = lose(card, now[0]); pending = old.pending.qsize()
    now[0] += 100_000_000
    images(old, now[0])
    assert old.has_fresh_inputs(now[0])
    assert not old.has_fresh_inputs(now[0]+1_500_000_001)
    assert old.pending.qsize() == pending and old.gate.state == 'lost'


def test_assisted_recovery_retains_policy_and_reinitializes_imu_history(recovery, monkeypatch):
    from test_rgbd_imu import packet
    card, args, now, seconds = recovery
    card.instances['one'][0].process.returncode = 0
    card.dispatch('rgbd_odometry', dict(action='stop', instance_id='one'))
    assisted_runtime(monkeypatch)
    result = card.dispatch('rgbd_odometry', dict(args, input_topics=['/rgb', '/depth', '/imu']))
    assert result['state'] == 'running'
    old = card.instances['one'][0]
    old.imu.observe(packet(camera_frame_id='camera_optical', clock_id='camera-global'), now[0])
    assert old.imu.history
    lose(card, now[0]); seconds[0] += 1.
    card._recover()
    new = card.instances['one'][0]; new.process.returncode = 0
    assert new is not old and new.owns_executor
    assert not new.imu.history and new.imu.state == 'initializing'
    assert new.fusion is not None and new.fusion.filter is None
    assert new.calibration == old.calibration
    assert card.dispatch('rgbd_odometry', dict(action='info', instance_id='one'))['config'] == result['config']


def assisted_runtime(monkeypatch):
    monkeypatch.setattr(_FakeNode, 'context', object(), raising=False)
    def executor(*args, **kw):
        value = _FakeExecutor()
        value.shutdown = lambda **kw: None
        return value
    monkeypatch.setattr(sys.modules['rclpy.executors'], 'SingleThreadedExecutor', executor)
    monkeypatch.setattr(sys.modules['rclpy.executors'], 'MultiThreadedExecutor', executor)
    monkeypatch.setitem(sys.modules, 'rclpy.callback_groups', NS(MutuallyExclusiveCallbackGroup=object))
    subscribe = _FakeNode.create_subscription
    monkeypatch.setattr(_FakeNode, 'create_subscription',
        lambda node, kind, topic, cb, qos, **kw: subscribe(node, kind, topic, cb, qos))
    monkeypatch.setattr(sys.modules['sensor_msgs.msg'], 'Imu', object, raising=False)


@pytest.mark.parametrize('failing_start', [1, 2, 3])
def test_worker_start_failure_cleans_native_process_and_node_before_retry(recovery, monkeypatch, failing_start):
    card, args, now, seconds = recovery
    card.instances['one'][0].process.returncode = 0
    card.dispatch('rgbd_odometry', dict(action='stop', instance_id='one'))
    assisted_runtime(monkeypatch)
    assert card.dispatch('rgbd_odometry', dict(args, imu_assisted=True,
        input_topics=['/rgb', '/depth', '/imu']))['state'] == 'running'
    old = lose(card, now[0]); starts = []
    class Thread:
        def __init__(self, **kw): self.started = False
        def start(self):
            starts.append(self)
            if len(starts) == failing_start: raise RuntimeError('cannot start native callback worker')
            self.started = True
        def join(self, **kw):
            if not self.started: raise RuntimeError('cannot join thread before it is started')
        def is_alive(self): return False
    processes = []
    def process(*args, **kw):
        p = NS(pid=12345, running=True)
        p.poll = lambda: None if p.running else 0
        p.wait = lambda **kw: 0
        processes.append(p)
        return p
    monkeypatch.setattr(runtime.threading, 'Thread', Thread)
    monkeypatch.setattr(runtime.subprocess, 'Popen', process)
    monkeypatch.setattr(runtime.os, 'killpg', lambda pid, sig: setattr(processes[-1], 'running', False))
    seconds[0] += 1.
    card._recover()
    assert card.instances['one'][0] is old and not old.node.destroyed
    assert _FakeNode.instances[-1].destroyed
    if failing_start == 1:  # Geometry worker starts before the native child.
        assert not processes
    else:
        assert len(processes) == 1 and not processes[0].running
    assert 'cannot start native callback worker' in card.recovery['one']['error']


@pytest.mark.parametrize('published,kind,replace', [
    (True, 'input', True), (False, 'input', False), (True, 'visual', True),
    (True, 'relocalization', True), (True, 'output', True)])
def test_fresh_input_after_a_published_run_does_not_inherit_failed_start_backoff(
        recovery, published, kind, replace):
    card, _, now, seconds = recovery
    session = card.instances['one'][0]
    session.process.returncode = 0
    session.first_tracking_at = seconds[0]-1 if published else None
    state = card.recovery['one']
    state.update(failure_streak=5, next_attempt=seconds[0]+30, backoff_s=30.)
    session.gate.fault('test outage', kind)
    card._recover()
    seconds[0] += 1.
    card._recover()
    assert card.instances['one'][0] is session
    images(session, now[0])
    card._recover()
    assert (card.instances['one'][0] is not session) == replace


@pytest.mark.parametrize('report_age,exit_at,replace', [
    (None, None, False), (.1, None, True), (2., None, False),
    (.1, 0., False), (.1, .9, False)])
def test_only_a_responsive_failed_start_can_shorten_an_existing_retry_deadline(
        recovery, monkeypatch, report_age, exit_at, replace):
    card, _, now, seconds = recovery
    session = card.instances['one'][0]
    close = session.close

    def finish(**kwargs):
        session.process.returncode = 0
        return close(**kwargs)

    monkeypatch.setattr(session, 'close', finish)
    if report_age is not None:
        seconds[0] -= report_age
        session._remember_native(NS(header=NS(stamp=NS(sec=1, nanosec=0)), inliers=3, lost=True))
        seconds[0] += report_age
    state = card.recovery['one']
    state.update(failure_streak=5, last_attempt=seconds[0]-5,
                 next_attempt=seconds[0]+25, backoff_s=30.)
    session.gate.fault('startup failed', 'visual')
    if exit_at == 0.:
        session.process.returncode = 1
    images(session, now[0])
    card._recover()
    seconds[0] += .9
    if exit_at == .9:
        session.process.returncode = 1
    card._recover()
    assert card.instances['one'][0] is session
    seconds[0] += .2
    card._recover()
    assert (card.instances['one'][0] is not session) == replace


@pytest.mark.parametrize('reason,loss_kind,expected', [
    ('ESKF awaits low-motion initialization; measured visual tracking available', 'fusion', True),
    ('fusion recovery exceeded the 1 s mapping pause; re-initializing ESKF', 'fusion', True),
    ('visual correction absent beyond the inertial bridge', 'fusion', True),
    ('camera IMU unavailable during startup; using visual tracking', 'fusion', True),
    ('any transient pause', 'fusion_transient', True),
    ('IMU translations must contain two finite three-vectors', 'fusion', False),
    ('modeled uncertainty test fault', 'fusion', False),
    ('visual frame or segment changed', 'frame', False),
    ('fusion frame time is stale, repeated or reset', 'clock', False),
])
def test_fusion_fallback_recoverable_classifies_transient_vs_hard_faults(reason, loss_kind, expected):
    from plugins.rgbd_recovery import fusion_fallback_recoverable
    assert fusion_fallback_recoverable(reason, loss_kind) is expected


@pytest.mark.parametrize('frontend', ['f2m_feature', 'f2f_optical_flow'])
def test_estimator_parameters_set_indoor_visual_resilience_defaults(frontend):
    params = runtime.estimator_parameters({'frame_id': 'camera_optical', 'visual_frontend': frontend}, 'run')
    assert params['Vis/MinInliers'] == '15'
    assert params['Vis/MinDepth'] == '0.2'
    assert params['Vis/MaxDepth'] == '4.5'
    assert params['GFTT/MinDistance'] == '10'
    assert params['GFTT/QualityLevel'] == '0.0005'
    assert params['Odom/KeyFrameThr'] == '0.35'
    if frontend == 'f2m_feature':
        assert params['OdomF2M/MaxSize'] == '1000'
        assert params['OdomF2M/MaxNewFeatures'] == '400'


def test_rotation_only_restart_warm_relocks_eskf_after_visual_recovery(sessions, monkeypatch):
    import json
    from test_rgbd_imu import packet
    from test_rgbd_odometry_contract import declarations as make_declarations

    _, now, _ = sessions
    seconds = [20.]
    monkeypatch.setattr(time, 'monotonic', lambda: seconds[0])
    assisted_runtime(monkeypatch)
    monkeypatch.setattr(runtime, 'require_rotation_hint_runtime', lambda path: None)
    monkeypatch.setitem(sys.modules, 'geometry_msgs.msg', NS(QuaternionStamped=object))

    from plugins.rgbd_odometry_contract import validate_start_inputs
    calibration = validate_start_inputs(make_declarations(), ['/rgb', '/depth', '/imu'], True)
    calibration.update(imu_assisted=True, short_term_compensation=True, depth_geometry=False,
                       inertial_association=True, _start_with_rotation_only=True)
    session = runtime.RgbdSession(calibration, _FakeExecutor(), '/rgbd_odometry/i_one/state/odom')
    session.process.returncode = 0
    try:
        assert session.fallback is not None
        assert session.fallback['recoverable'] is True
        assert 'recovering visual tracking before retrying ESKF' in session.fallback['reason']
        segment = session.segment

        ms = 1_000_000
        start = 2_000 * ms
        relocked = False
        for k in range(18):
            stamp = start + k * 100 * ms
            seconds[0] += 0.1
            for offset in range(95, -1, -5):
                imu_stamp = stamp - offset * ms
                now[0] = imu_stamp + 1 * ms
                p = packet(imu_stamp, camera_frame_id='camera_optical', clock_id='camera-global',
                           translation_source='sdk_factory_extrinsics',
                           camera_from_gyro_translation=[0., 0., 0.],
                           camera_from_accel_translation=[0., 0., 0.])
                session._imu(NS(data=json.dumps(p)))
            now[0] = stamp + 10 * ms
            session.gate.input(stamp, now_ns=now[0])
            header = NS(stamp=NS(sec=stamp // 10**9, nanosec=stamp % 10**9), frame_id=segment + '_odom')
            pose_msg = NS(header=header, child_frame_id='camera_optical',
                          pose=NS(pose=NS(position=NS(x=0., y=0., z=0.),
                                          orientation=NS(x=0., y=0., z=0., w=1.)),
                                  covariance=[.001 if i % 7 == 0 else 0. for i in range(36)]))
            info_msg = NS(header=header, lost=False, inliers=50)
            session._result('pose', pose_msg)
            session._result('info', info_msg)
            if session._fusing():
                relocked = True
                break
        assert relocked
        assert session.segment == segment
        assert session.fallback is None
        assert session.fusion.state == 'tracking' and session.fusion.filter is not None
        assert session._warm_relocks == 1
        wf = session.info()['warm_fusion']
        assert wf is not None and wf['relocks'] == 1 and wf['active'] is False and wf['last_reject'] is None
    finally:
        session.close()


def test_warm_fusion_seeds_active_imu_and_recovers_from_lost_in_single_cooldown(sessions, monkeypatch):
    import json
    from test_rgbd_imu import packet
    from test_rgbd_odometry_contract import declarations as make_declarations

    _, now, _ = sessions
    seconds = [50.]
    monkeypatch.setattr(time, 'monotonic', lambda: seconds[0])
    assisted_runtime(monkeypatch)
    from plugins.rgbd_odometry_contract import validate_start_inputs
    calibration = validate_start_inputs(make_declarations(), ['/rgb', '/depth', '/imu'], True)
    calibration.update(imu_assisted=True, short_term_compensation=True, depth_geometry=False,
                       inertial_association=False)
    session = runtime.RgbdSession(calibration, _FakeExecutor(), '/rgbd_odometry/i_one/state/odom')
    session.process.returncode = 0
    try:
        ms = 1_000_000
        start = 5_000 * ms
        for i in range(30):
            t = start + i * 5 * ms
            now[0] = t + ms
            p = packet(t, camera_frame_id='camera_optical', clock_id='camera-global',
                       translation_source='sdk_factory_extrinsics',
                       camera_from_gyro_translation=[0., 0., 0.],
                       camera_from_accel_translation=[0., 0., 0.])
            session._imu(NS(data=json.dumps(p)))
        session.fusion.input_period_ns = 125 * ms
        session.fusion.processing_p95_ns = 90 * ms
        session.fusion.fault('visual correction absent beyond the inertial bridge')
        session._check_fusion(now[0])
        assert session.fallback is not None and session.fallback['recoverable'] is True
        warm = session._warm_fusion
        assert warm is not None
        assert warm.imu.state == 'active'
        assert len(warm.samples) == len(session.fusion.samples)
        assert warm.input_period_ns == 125 * ms and warm.processing_p95_ns == 90 * ms

        # If warm enters lost, a single cooldown replaces it directly (no 2x cooldown).
        warm.fault('transient warm timeout')
        seconds[0] += 1.05
        stamp = start + 29 * 5 * ms
        now[0] = stamp + 5 * ms
        header = NS(stamp=NS(sec=stamp // 10**9, nanosec=stamp % 10**9), frame_id=session.segment + '_odom')
        pose_msg = NS(header=header, child_frame_id='camera_optical',
                      pose=NS(pose=NS(position=NS(x=0., y=0., z=0.),
                                      orientation=NS(x=0., y=0., z=0., w=1.)),
                              covariance=[.001 if i % 7 == 0 else 0. for i in range(36)]))
        info_msg = NS(header=header, lost=False, inliers=50)
        session._step_warm_fusion(stamp, pose_msg, info_msg, now[0])
        assert session._warm_fusion is not None and session._warm_fusion is not warm
        assert session._warm_fusion.state == 'initializing'
        assert len(session._warm_fusion.warmup) == 1
    finally:
        session.close()


def test_warm_relock_completes_while_robot_is_moving(sessions, monkeypatch):
    import json
    from test_rgbd_imu import packet
    from test_rgbd_odometry_contract import declarations as make_declarations

    _, now, _ = sessions
    seconds = [80.]
    monkeypatch.setattr(time, 'monotonic', lambda: seconds[0])
    assisted_runtime(monkeypatch)
    monkeypatch.setattr(runtime, 'require_rotation_hint_runtime', lambda path: None)
    monkeypatch.setitem(sys.modules, 'geometry_msgs.msg', NS(QuaternionStamped=object))

    from plugins.rgbd_odometry_contract import validate_start_inputs
    calibration = validate_start_inputs(make_declarations(), ['/rgb', '/depth', '/imu'], True)
    calibration.update(imu_assisted=True, short_term_compensation=True, depth_geometry=False,
                       inertial_association=True, _start_with_rotation_only=True)
    session = runtime.RgbdSession(calibration, _FakeExecutor(), '/rgbd_odometry/i_one/state/odom')
    session.process.returncode = 0
    try:
        segment = session.segment
        ms = 1_000_000
        start = 8_000 * ms
        relocked = False
        # Simulate continuous forward motion at 0.30 m/s (well above the 0.05 m/s stationary limit).
        for k in range(20):
            stamp = start + k * 100 * ms
            seconds[0] += 0.1
            for offset in range(95, -1, -5):
                imu_stamp = stamp - offset * ms
                now[0] = imu_stamp + 1 * ms
                p = packet(imu_stamp, camera_frame_id='camera_optical', clock_id='camera-global',
                           translation_source='sdk_factory_extrinsics',
                           camera_from_gyro_translation=[0., 0., 0.],
                           camera_from_accel_translation=[0., 0., 0.])
                session._imu(NS(data=json.dumps(p)))
            now[0] = stamp + 10 * ms
            session.gate.input(stamp, now_ns=now[0])
            header = NS(stamp=NS(sec=stamp // 10**9, nanosec=stamp % 10**9), frame_id=segment + '_odom')
            pose_msg = NS(header=header, child_frame_id='camera_optical',
                          pose=NS(pose=NS(position=NS(x=0.03 * k, y=0., z=0.),
                                          orientation=NS(x=0., y=0., z=0., w=1.)),
                                  covariance=[.001 if i % 7 == 0 else 0. for i in range(36)]))
            info_msg = NS(header=header, lost=False, inliers=50)
            session._result('pose', pose_msg)
            session._result('info', info_msg)
            if session._fusing():
                relocked = True
                break
        assert relocked
        assert session.segment == segment
        assert session.fallback is None
        assert session.fusion.state == 'tracking' and session.fusion.filter is not None
        assert session._warm_relocks == 1
        wf = session.info()['warm_fusion']
        assert wf is not None and wf['relocks'] == 1 and wf['active'] is False and wf['last_reject'] is None
    finally:
        session.close()


def test_warm_relock_preregisters_inflight_captures_and_reports_diagnostics(sessions, monkeypatch):
    import json
    from test_rgbd_imu import packet
    from test_rgbd_odometry_contract import declarations as make_declarations

    _, now, _ = sessions
    seconds = [120.]
    monkeypatch.setattr(time, 'monotonic', lambda: seconds[0])
    assisted_runtime(monkeypatch)
    monkeypatch.setattr(runtime, 'require_rotation_hint_runtime', lambda path: None)
    monkeypatch.setitem(sys.modules, 'geometry_msgs.msg', NS(QuaternionStamped=object))

    from plugins.rgbd_odometry_contract import validate_start_inputs
    calibration = validate_start_inputs(make_declarations(), ['/rgb', '/depth', '/imu'], True)
    calibration.update(imu_assisted=True, short_term_compensation=True, depth_geometry=False,
                       inertial_association=True, _start_with_rotation_only=True)
    session = runtime.RgbdSession(calibration, _FakeExecutor(), '/rgbd_odometry/i_one/state/odom')
    session.process.returncode = 0
    try:
        segment = session.segment
        ms = 1_000_000
        start = 12_000 * ms
        inflight_stamp = None
        for k in range(22):
            stamp = start + k * 100 * ms
            seconds[0] += 0.1
            for offset in range(95, -1, -5):
                imu_stamp = stamp - offset * ms
                now[0] = imu_stamp + 1 * ms
                p = packet(imu_stamp, camera_frame_id='camera_optical', clock_id='camera-global',
                           translation_source='sdk_factory_extrinsics',
                           camera_from_gyro_translation=[0., 0., 0.],
                           camera_from_accel_translation=[0., 0., 0.])
                session._imu(NS(data=json.dumps(p)))
            now[0] = stamp + 80 * ms
            # Simulate an already-sent capture waiting inside RTAB-Map (50 ms ahead of current result, 30 ms old).
            inflight_stamp = stamp + 50 * ms
            session.contexts_by_stamp[inflight_stamp] = (None, None)
            session.gate.input(stamp, now_ns=now[0])
            header = NS(stamp=NS(sec=stamp // 10**9, nanosec=stamp % 10**9), frame_id=segment + '_odom')
            pose_msg = NS(header=header, child_frame_id='camera_optical',
                          pose=NS(pose=NS(position=NS(x=0.02 * k, y=0., z=0.),
                                          orientation=NS(x=0., y=0., z=0., w=1.)),
                                  covariance=[.001 if i % 7 == 0 else 0. for i in range(36)]))
            info_msg = NS(header=header, lost=False, inliers=50)
            session._result('pose', pose_msg)
            session._result('info', info_msg)
            if session._fusing():
                break
        assert session._fusing()
        assert inflight_stamp in session.observations.frames
    finally:
        session.close()


def test_warm_relock_disarms_visual_gate_and_survives_past_five_seconds(sessions, monkeypatch):
    import json
    from test_rgbd_fusion import images as fusion_images
    from test_rgbd_imu import packet
    from test_rgbd_odometry_contract import declarations as make_declarations

    _, now, ticks = sessions
    seconds = [20.]
    monkeypatch.setattr(time, 'monotonic', lambda: seconds[0])
    assisted_runtime(monkeypatch)
    monkeypatch.setattr(runtime, 'require_rotation_hint_runtime', lambda path: None)
    monkeypatch.setitem(sys.modules, 'geometry_msgs.msg', NS(QuaternionStamped=object))

    from plugins.rgbd_odometry_contract import validate_start_inputs
    calibration = validate_start_inputs(make_declarations(), ['/rgb', '/depth', '/imu'], True)
    calibration.update(imu_assisted=True, short_term_compensation=True, depth_geometry=False,
                       inertial_association=True, _start_with_rotation_only=True)
    session = runtime.RgbdSession(calibration, _FakeExecutor(), '/rgbd_odometry/i_one/state/odom')
    color, depth = fusion_images()
    try:
        segment = session.segment
        ms = 1_000_000
        start = 2_000 * ms

        def make_f2m(stamp, x=0.):
            header = NS(stamp=NS(sec=stamp // 10**9, nanosec=stamp % 10**9), frame_id=segment + '_odom')
            pose_msg = NS(header=header, child_frame_id='camera_optical',
                          pose=NS(pose=NS(position=NS(x=x, y=0., z=0.),
                                          orientation=NS(x=0., y=0., z=0., w=1.)),
                                  covariance=[.001 if i % 7 == 0 else 0. for i in range(36)]))
            ids = list(range(30))
            info_msg = NS(header=header, lost=False, inliers=len(ids), type=0,
                          local_map_keys=ids, word_inliers=ids,
                          local_map_values=[NS(x=float(i % 5), y=float(i // 5), z=1.) for i in ids])
            return pose_msg, info_msg

        def push_imu(stamp):
            for offset in range(95, -1, -5):
                imu_stamp = stamp - offset * ms
                now[0] = imu_stamp + 1 * ms
                ticks[0] = imu_stamp + 1 * ms
                p = packet(imu_stamp, camera_frame_id='camera_optical', clock_id='camera-global',
                           translation_source='sdk_factory_extrinsics',
                           camera_from_gyro_translation=[0., 0., 0.],
                           camera_from_accel_translation=[0., 0., 0.])
                session._imu(NS(data=json.dumps(p)))

        relocked_at = None
        for k in range(20):
            stamp = start + k * 100 * ms
            seconds[0] += 0.1
            push_imu(stamp)
            now[0] = ticks[0] = stamp + 10 * ms
            images(session, stamp)
            pose_msg, info_msg = make_f2m(stamp)
            session._result('pose', pose_msg)
            session._result('info', info_msg)
            if session._fusing():
                relocked_at = stamp
                break
        assert relocked_at is not None
        assert session.fallback is None
        # Visual gate must be completely disarmed while retaining input liveness.
        gate = session.gate
        assert gate.state == 'initializing'
        assert gate.reason is None
        assert gate.last_pose is None
        assert gate.last_tracking_received == 0
        assert gate.last_result_received == 0
        assert gate.anchor_info is None
        assert gate.relocalization_points is None
        assert gate.relocalization_deadline is None
        assert gate.relocalization_deadline_mono is None
        assert gate.recover_by is None
        assert gate.pause_context is None
        assert gate.relocalization_failure is None
        assert gate.last_input > 0 and getattr(gate, 'last_input_received', 0) > 0

        # Run 8 full seconds after warm re-lock (well past the 4.3 s time bomb and 10 s startup timer).
        for step in range(1, 81):
            stamp = relocked_at + step * 100 * ms
            seconds[0] += 0.1
            push_imu(stamp)
            now[0] = ticks[0] = stamp + 10 * ms
            images(session, stamp)
            for out in session.observations.add_frame(stamp, color, depth, now[0]):
                session._publish(out)
            now[0] = ticks[0] = stamp + 20 * ms
            pose_msg, info_msg = make_f2m(stamp)
            session._result('pose', pose_msg)
            session._result('info', info_msg)
            session._watchdog()
            assert session._fusing(), f'lost ESKF at +{(stamp - relocked_at) / 1e9:.2f}s: {session.gate.reason}'
            assert session.gate.state != 'lost', session.gate.reason
            assert session.gate.relocalization_points is None
            assert session.fusion.state == 'tracking'
            assert session.info()['status'] == 'tracking'

        # Verify hard process faults still terminate ESKF cleanly via _watchdog().
        session.process.returncode = 1
        session._watchdog()
        assert session.gate.state == 'lost' and session.gate.loss_kind == 'process'
        assert session.fusion.state == 'lost'
    finally:
        session.process.returncode = 0
        session.close()


def test_first_fallback_seeds_tracking_receipt_and_verifies_old_landmarks(sessions, monkeypatch):
    import json
    from plugins.spatial_recovery import RecoveryPolicy
    from test_rgbd_fusion import images as fusion_images
    from test_rgbd_imu import packet
    from test_rgbd_odometry_contract import declarations as make_declarations

    _, now, ticks = sessions
    seconds = [30.]
    monkeypatch.setattr(time, 'monotonic', lambda: seconds[0])
    assisted_runtime(monkeypatch)
    from plugins.rgbd_odometry_contract import validate_start_inputs
    calibration = validate_start_inputs(make_declarations(), ['/rgb', '/depth', '/imu'], True)
    calibration.update(imu_assisted=True, short_term_compensation=True, depth_geometry=False,
                       inertial_association=False)
    session = runtime.RgbdSession(calibration, _FakeExecutor(), '/rgbd_odometry/i_one/state/odom')
    session.process.returncode = 0
    session.gate.recovery_policy = session.fusion.recovery_policy = RecoveryPolicy()
    color, depth = fusion_images()
    try:
        segment = session.segment
        ms = 1_000_000

        def make_f2m(stamp, *, lost=False):
            header = NS(stamp=NS(sec=stamp // 10**9, nanosec=stamp % 10**9), frame_id=segment + '_odom')
            pose_msg = NS(header=header, child_frame_id='camera_optical',
                          pose=NS(pose=NS(position=NS(x=0., y=0., z=0.),
                                          orientation=NS(x=0., y=0., z=0., w=1.)),
                                  covariance=[.001 if i % 7 == 0 else 0. for i in range(36)]))
            ids = list(range(30))
            info_msg = NS(header=header, lost=lost, inliers=0 if lost else len(ids), type=0,
                          local_map_keys=ids, word_inliers=ids,
                          local_map_values=[NS(x=float(i % 5), y=float(i // 5), z=1.) for i in ids])
            return pose_msg, info_msg

        # Warm up ESKF directly; self.gate has never tracked yet (first fallback of segment).
        anchor = 1_000 * ms
        for k in range(8):
            stamp = 1_000 * ms + k * 100 * ms
            seconds[0] += 0.1
            for offset in range(95, -1, -5):
                imu_stamp = stamp - offset * ms
                now[0] = ticks[0] = imu_stamp + 1 * ms
                p = packet(imu_stamp, camera_frame_id='camera_optical', clock_id='camera-global',
                           translation_source='sdk_factory_extrinsics',
                           camera_from_gyro_translation=[0., 0., 0.],
                           camera_from_accel_translation=[0., 0., 0.])
                session._imu(NS(data=json.dumps(p)))
            now[0] = ticks[0] = stamp + 10 * ms
            images(session, stamp)
            session.observations.add_frame(stamp, color, depth, now[0])
            now[0] = ticks[0] = stamp + 20 * ms
            pose_msg, info_msg = make_f2m(stamp)
            session._result('pose', pose_msg)
            session._result('info', info_msg)
            anchor = stamp
        assert session.fusion.state == 'tracking'
        assert session.gate.last_tracking_received == 0
        last_visual_wall = session.fusion.last_visual_wall
        assert last_visual_wall > 0

        # Simulate an already-expired fusion pause_context at fallback entry.
        expired_pause = session.fusion.recovery_policy.begin(100 * ms, 50 * ms, ticks[0])
        session.fusion.pause_context = expired_pause
        now[0] = ticks[0] = anchor + 1_300 * ms
        seconds[0] += 1.3
        assert expired_pause.expired(ticks[0])
        session.fusion.fault('visual correction absent beyond the inertial bridge')
        session._check_fusion(now[0])

        assert session.fallback is not None
        assert session.gate.last_tracking_received == last_visual_wall
        assert session.gate.last_result_received >= last_visual_wall
        assert session.gate.pause_context is not expired_pause
        assert session.gate.pause_context is not None and not session.gate.pause_context.expired(ticks[0])
        assert session.gate.anchor_info is not None

        # Native keeps returning lost past the initial relocalization deadline;
        # _extend_landmark_verification must succeed because last_tracking_received is populated.
        for offset_ms in (1_500, 1_800, 2_100, 2_400, 2_700, 3_000):
            stamp = anchor + offset_ms * ms
            now[0] = ticks[0] = stamp + 20 * ms
            seconds[0] += 0.3
            images(session, stamp)
            pose_msg, info_msg = make_f2m(stamp, lost=True)
            session._result('pose', pose_msg)
            session._result('info', info_msg)
        assert session.gate.state == 'recovering'
        assert session.gate.relocalization_points is not None
        assert session.gate.relocalization_extended is True

        # Native re-matches the old F2M landmarks within 4.5 s and resumes in-segment.
        for offset_ms in (3_300, 3_600, 3_900):
            stamp = anchor + offset_ms * ms
            now[0] = ticks[0] = stamp + 20 * ms
            seconds[0] += 0.3
            images(session, stamp)
            pose_msg, info_msg = make_f2m(stamp, lost=False)
            session._result('pose', pose_msg)
            session._result('info', info_msg)
        assert session.gate.state == 'tracking'
        assert session.segment == segment
    finally:
        session.close()


def test_external_gate_inherits_measured_cadence_and_p95_for_adaptive_pause():
    from plugins.rgbd_fusion import ShortTermFusion
    from plugins.spatial_recovery import RecoveryPolicy
    from test_rgbd_fusion import K, images as fusion_images
    from test_rgbd_native_external_evidence import landmark_messages

    fusion = ShortTermFusion('run', 'camera_optical', 'clock', K)
    fusion.recovery_policy = RecoveryPolicy()
    captures = runtime.CaptureObservations(fusion)
    forwarded = []
    captures.visual_sink = lambda stamp, segment, pose: forwarded.append(stamp)
    color, depth = fusion_images()
    ms = 1_000_000
    period = 500 * ms
    delay = 350 * ms

    # Deliver 5 frames at 2 Hz with 350 ms native latency so cadence and p95 are measured.
    for index in range(5):
        stamp = 1_000 * ms + index * period
        captures.add_frame(stamp, color, depth, stamp + 10 * ms)
        pose, info = landmark_messages(stamp, fusion.frame, .001)
        captures.result('pose', pose, stamp + 10 * ms + delay - 1 * ms)
        captures.result('info', info, stamp + 10 * ms + delay)
    gate = captures.external_gate
    assert gate is not None and gate.state == 'tracking'
    assert gate.result_period_ns == period
    assert gate.native_processing_p95_ns == delay
    assert gate.last_result_received == 1_000 * ms + 4 * period + 10 * ms + delay

    # A single lost frame opens an adaptive recovery window (4*500ms + 350ms = 2.35s),
    # not the hardcoded 1.0s / 0.8s fallback bound.
    anchor = 1_000 * ms + 4 * period
    lost_stamp = anchor + period
    captures.add_frame(lost_stamp, color, depth, lost_stamp + 10 * ms)
    pose, info = landmark_messages(lost_stamp, fusion.frame, .001)
    info.lost = True
    captures.result('info', info, lost_stamp + 10 * ms + delay)
    assert gate.state == 'recovering'
    assert gate.pause_context is not None
    assert gate.pause_context.budget_ns == 4 * period + delay == 2_350 * ms

    # Three recovery frames at 2 Hz (+1.0 s, +1.5 s, +2.0 s after anchor) all exceed 0.8 s,
    # yet fit inside the adaptive 2.15 s pause bound and resume tracking seamlessly.
    for step in (2, 3, 4):
        stamp = anchor + step * period
        captures.add_frame(stamp, color, depth, stamp + 10 * ms)
        pose, info = landmark_messages(stamp, fusion.frame, .001)
        captures.result('pose', pose, stamp + 10 * ms + delay - 1 * ms)
        captures.result('info', info, stamp + 10 * ms + delay)
    assert gate.state == 'tracking'
    assert forwarded[-1] == anchor + 4 * period

    # Verify processing_p95_ns from fusion (populated by RgbdSession._publish) also propagates.
    fusion.processing_p95_ns = 700 * ms
    captures._sync_external_gate()
    assert gate.processing_p95_ns == 700 * ms
    window = gate._recovery_window(0)
    assert window.budget_ns == 4 * period + 700 * ms == 2_700 * ms


def test_rgbd_session_acquires_latest_only_readonly_camera_leases(sessions):
    from plugins.spatial_input import InputAdapterRegistry
    from plugins.rgbd_odometry_contract import validate_start_inputs
    from test_rgbd_odometry_contract import declarations as make_declarations

    _, _, _ = sessions
    acquired = []

    class RecordingBackend:
        def subscribe(self, topic, kind, callback):
            acquired.append(topic)
            return lambda: None

    registry = InputAdapterRegistry(subscribe=RecordingBackend().subscribe, max_pending=5)
    decls = make_declarations()
    calibration = validate_start_inputs(decls, ['/rgb', '/depth'])
    calibration['input_declarations'] = decls
    session = runtime.RgbdSession(
        calibration, _FakeExecutor(), '/rgbd_odometry/i_one/state/odom',
        input_registry=registry)
    session.process.returncode = 0
    try:
        assert len(session.input_leases) == 2
        assert acquired == ['/rgb', '/depth']
        for lease in session.input_leases:
            assert lease._max_pending == 1
            assert lease._readonly_payload is True
    finally:
        session.close()
        registry.close()


def test_fusion_adapts_frame_silence_to_one_point_five_hz_measured_cadence():
    from plugins.rgbd_fusion import ShortTermFusion
    from test_rgbd_fusion import K, images as fusion_images, pose, source

    fusion = ShortTermFusion('run', 'optical', 'capture-clock', K)
    color, depth = fusion_images()
    ms = 1_000_000
    step_ms = 650  # ~1.54 Hz real-world visual cadence without explicit input_period_ns
    tracking = []
    for frame_idx in range(7):
        stamp = 1_000 * ms + frame_idx * step_ms * ms
        start_imu = stamp if frame_idx == 0 else stamp - (step_ms - 5) * ms
        for imu_stamp in range(start_imu, stamp + 1, 5 * ms):
            fusion.observe_imu(source(imu_stamp), imu_stamp)
        sample = fusion.observe_frame(stamp, color, depth, pose(), stamp + 10 * ms)
        if sample['pose'] is not None:
            tracking.append(stamp)
    assert fusion.state == 'tracking'
    assert len(tracking) >= 3
    assert fusion._frame_silence_ns() >= 1_000 * ms
