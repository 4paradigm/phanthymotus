"""Mount amendments revise retained camera observations through the public wire."""
import json
from threading import Event, Thread
from types import SimpleNamespace as NS

import numpy as np
import numpy.testing
import pytest

from plugins import external_odometry_fusion, rgbd_external_input
from plugins.external_motion_learning import ExternalMotionLearner
from plugins.external_odometry_fusion import ExternalOdometry
from plugins.pointcloud_slam_odom import decode_slam_odom
from plugins.rgbd_body_mount import CaptureMounts
from plugins.rgbd_fusion import quaternion
from test_external_odometry_fusion import packet
from test_rgbd_odometry_status import sessions  # noqa: F401


START = 1_000_000_000
CAPTURE = 1_100_000_000


def rotation(degrees):
    angle = np.deg2rad(degrees)
    matrix = np.eye(4)
    matrix[:2, :2] = [[np.cos(angle), -np.sin(angle)],
                       [np.sin(angle), np.cos(angle)]]
    return matrix


def native_pose(degrees, covariance=None):
    pose = dict(position=[0., 0., 0.], quaternion=quaternion(rotation(degrees)[:3, :3]))
    if covariance is not None:
        pose['covariance'] = np.asarray(covariance).ravel().tolist()
    return pose


def mount(stream, stamp, degrees, **metadata):
    value = dict(stamp_ns=stamp, matrix=None if degrees is None else rotation(degrees).tolist(), **metadata)
    stream._receive_mount(NS(data=json.dumps(value)))


def awaiting(stream, stamp, epoch=None):
    metadata = {} if epoch is None else dict(epoch=epoch)
    mount(stream, stamp, None, status='unavailable',
          reason='Lookup would require extrapolation into the future.', **metadata)


def motion(stream, stamp, source='/external'):
    stream._receive(source, NS(data=json.dumps(packet((stamp-START)/1e9, 100.))))


def flush(stream):
    stream._apply_ready(stream._take_ready())


def samples(stream):
    return [decode_slam_odom(json.loads(message)) for message in stream.publisher.messages]


def finish_learning(stream, limit=12):
    for _ in range(limit):
        if stream.learning_work is None:
            return
        stream.learning_work[2].result(timeout=5.)
        stream._complete_learning()
    pytest.fail('bounded training sequence did not finish its asynchronous solves')


def age_live_mount_cache(stream, now, *, start=2_000_000_000, count=140, stride=10, epoch=None):
    now[0] = start + 210_000_000
    metadata = {} if epoch is None else dict(epoch=epoch)
    for index in range(count):
        mount(stream, start+index*1_000_000, 0., **metadata)
        if index % stride == stride - 1:
            flush(stream)


def take_ready_while_paused(stream, monkeypatch, produce):
    took_head, release = Event(), Event()
    original_get = stream.events.get

    def pause_after_head(*args, **kwargs):
        item = original_get(*args, **kwargs)
        if kwargs.get('timeout') is not None:
            took_head.set()
            assert release.wait(2.)
        return item

    monkeypatch.setattr(stream.events, 'get', pause_after_head)
    ready, errors = [], []

    def consume():
        try:
            ready.extend(stream._take_ready())
        except BaseException as error:
            errors.append(error)

    consumer = Thread(target=consume)
    consumer.start()
    try:
        assert took_head.wait(2.)
        produce()
    finally:
        release.set()
        consumer.join(2.)
    assert not consumer.is_alive()
    assert not errors
    return ready


def bad_matrix(kind):
    matrix = np.eye(4)
    if kind == 'singular':
        return np.zeros((4, 4))
    if kind == 'reflection':
        matrix[2, 2] = -1.
    elif kind == 'scale':
        matrix[0, 0] = 2.
    elif kind == 'projective':
        matrix[3, 0] = .01
    return matrix


@pytest.fixture
def streams(sessions, monkeypatch):
    _, now, _ = sessions
    tick = [0.]
    monkeypatch.setattr(rgbd_external_input.time, 'monotonic', lambda: tick[0])
    opened = []

    def create(*, learning=False):
        stream = rgbd_external_input.ExternalOdometryInput('/fused/state/odom', dict(
            frame_id='camera', body_mount=dict(topic='/mount'), external_topic='/external',
            external_candidates=['/external', '/other']), learning=learning)
        opened.append(stream)
        return stream

    yield create, now, tick
    for stream in opened:
        stream.close()


def test_repeated_static_mounts_do_not_displace_leg_odometry(streams):
    create, now, _ = streams
    stream = create()
    # Bumi's recording has about 40 static mount messages and 20 leg poses per
    # second. Reproduce a slow consumer without relying on wall-clock sleeps.
    for index in range(60):
        stamp = START + index*24_000_000
        now[0] = stamp + 10_000_000
        mount(stream, stamp, 0., mode='static', status='available', epoch='one')
        if index % 2 == 0:
            motion(stream, stamp)
    stream.visual(START+20*24_000_000, 'native', native_pose(0.))
    flush(stream)

    assert stream.dropped == 0
    assert len(stream.fuser.raw_motion) == 30
    assert stream.mounts.last_stamp == START + 59*24_000_000
    assert START+20*24_000_000 in stream.fuser.raw_vision


def test_static_mount_batch_preserves_amendments_and_source_boundaries(streams):
    create, now, _ = streams
    stream = create()
    now[0] = START + 130_000_000
    valid = dict(mode='static', status='available', epoch='one')
    mount(stream, START, 0., **valid)
    mount(stream, START+24_000_000, 0., **valid)
    mount(stream, START+48_000_000, None, mode='static', status='unavailable', epoch='one')
    mount(stream, START+72_000_000, 0., **valid)
    mount(stream, START+96_000_000, 25., **valid)
    mount(stream, START+120_000_000, 25., mode='static', status='available', epoch='two')
    flush(stream)

    np.testing.assert_allclose(stream.mounts.matrix_at(START+12_000_000), rotation(0.))
    assert stream.mounts.matrix_at(START+48_000_000) is None
    np.testing.assert_allclose(stream.mounts.matrix_at(START+72_000_000), rotation(0.))
    np.testing.assert_allclose(stream.mounts.matrix_at(START+96_000_000), rotation(25.))
    assert stream.mounts.matrix_at(START+108_000_000) is None


@pytest.mark.parametrize('amendment', ['exact', 'unavailable', 'malformed'])
@pytest.mark.parametrize('queue_delay', [0., .35])
def test_mount_amendment_after_publication_matches_before_acceptance(streams, amendment, queue_delay):
    """Without retained camera evidence, an accepted 30 degree body error survives."""
    create, now, tick = streams

    def amend(stream):
        if amendment == 'malformed':
            stream._receive_mount(NS(data=json.dumps(dict(stamp_ns=CAPTURE, matrix=[[1.]]))))
        else:
            mount(stream, CAPTURE, 30. if amendment == 'exact' else None)

    def run(late):
        stream = create()
        now[0] = START+10_000_000
        mount(stream, START, 0.)
        motion(stream, START)
        stream.visual(START, 'native', native_pose(0.))
        flush(stream)
        now[0] = CAPTURE+110_000_000
        mount(stream, CAPTURE+100_000_000, 0.)
        if not late:
            amend(stream)
        motion(stream, CAPTURE)
        stream.visual(CAPTURE, 'native', native_pose(30.))
        tick[0] += queue_delay
        now[0] += round(queue_delay*1e9)
        flush(stream)
        emitted = list(stream.publisher.messages)
        if late:
            assert samples(stream)[-1].stamp_ns == CAPTURE
            amend(stream)
            flush(stream)
            assert stream.publisher.messages == emitted  # Never republish the amended capture.
        return stream

    ordered, late = run(False), run(True)
    if amendment == 'exact':
        np.testing.assert_allclose(late.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)
    else:
        assert CAPTURE not in late.fuser.raw_vision
    np.testing.assert_allclose(late.fuser.current.transform, ordered.fuser.current.transform, atol=1e-14)
    np.testing.assert_allclose(late.fuser.current.covariance, ordered.fuser.current.covariance, atol=1e-14)
    if amendment == 'malformed':
        assert late.last_error is not None
        assert late.fuser.current.visual is None
    # The next fresh measurement publishes the accepted replayed estimate.
    now[0] += 50_000_000
    for stream in (ordered, late):
        motion(stream, now[0]-10_000_000)
        flush(stream)
    np.testing.assert_allclose(samples(late)[-1].quaternion, samples(ordered)[-1].quaternion, atol=1e-12)
    assert len({sample.segment_id for sample in samples(late)}) == 1
    assert all(a.stamp_ns < b.stamp_ns for a, b in zip(samples(late), samples(late)[1:]))


@pytest.mark.parametrize('only', [False, True])
def test_retracting_visual_only_checkpoint_removes_publishable_state(only):
    engine = ExternalOdometry(learning=False)
    if not only:
        engine.vision(START, 'native', np.eye(4))
    engine.vision(CAPTURE, 'native', rotation(30.))
    engine.revise_vision(CAPTURE, 'native', None)
    assert CAPTURE not in engine.checkpoints
    assert all(state.stamp != CAPTURE for state in engine.pending_output_states(0))
    assert engine.current.stamp == (0 if only else START)
    if only:
        assert engine.output() is None


def test_authoritative_revision_updates_variance_and_preserves_regular_duplicate_order():
    engine = ExternalOdometry(learning=False)
    first, second = np.eye(4), rotation(30.)
    lower, higher = sorted((first, second), key=lambda matrix: matrix.tobytes())
    engine.vision(START, 'native', higher, np.ones(6))
    assert not engine.vision(START, 'native', lower, np.full(6, 2.))
    assert engine.revise_vision(START, 'native', lower, np.full(6, 2.))
    np.testing.assert_array_equal(engine.current.transform, lower)
    np.testing.assert_array_equal(np.diag(engine.current.covariance), np.full(6, 2.))
    assert engine.revise_vision(START, 'native', lower, np.full(6, 3.))
    np.testing.assert_array_equal(np.diag(engine.current.covariance), np.full(6, 3.))


@pytest.mark.parametrize('projection', ['exact', 'interpolated'])
def test_mount_cache_aging_preserves_dependencies_for_late_replacement(streams, projection):
    """Evicting a live-cache endpoint must neither retract nor freeze its visual."""
    create, now, _ = streams
    stream = create()
    now[0] = CAPTURE+110_000_000
    mount(stream, START, 0., epoch='original')
    mount(stream, CAPTURE+100_000_000, 0., epoch='original')
    if projection == 'exact':
        mount(stream, CAPTURE, 0., epoch='original')
    motion(stream, START)
    stream.visual(START, 'native', native_pose(0.))
    motion(stream, CAPTURE)
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)
    pose = stream.fuser.raw_vision[CAPTURE][1].copy()
    age_live_mount_cache(stream, now, start=1_300_000_000, count=160, stride=16, epoch='original')
    assert START not in stream.mounts.packets
    assert CAPTURE in stream.fuser.raw_vision
    np.testing.assert_array_equal(stream.fuser.raw_vision[CAPTURE][1], pose)
    np.testing.assert_array_equal(stream.fuser.raw_vision[START][1], np.eye(4))
    # Even after the arrival cache evicts the exact packet, a delayed future-TF
    # diagnostic remains a non-authoritative miss for that same source.
    awaiting(stream, START, epoch='original')
    flush(stream)
    np.testing.assert_array_equal(stream.fuser.raw_vision[START][1], np.eye(4))
    changed_stamp = CAPTURE if projection == 'exact' else CAPTURE+100_000_000
    mount(stream, changed_stamp, 30. if projection == 'exact' else 60., epoch='original')
    flush(stream)
    np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)
    mount(stream, changed_stamp, None, epoch='original')
    flush(stream)
    assert CAPTURE not in stream.fuser.raw_vision
    mount(stream, changed_stamp, 30. if projection == 'exact' else 60., epoch='original')
    flush(stream)
    np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)


def test_interpolation_source_boundary_stays_effective_after_cache_aging(streams):
    create, now, _ = streams
    stream = create()
    now[0] = CAPTURE+110_000_000
    mount(stream, START, 0., epoch='old')
    mount(stream, CAPTURE+100_000_000, 60., epoch='old')
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)
    np.testing.assert_allclose(stream.fuser.current.transform, np.eye(4), atol=1e-14)
    awaiting(stream, CAPTURE-10_000_000, epoch='new')
    flush(stream)
    assert CAPTURE not in stream.fuser.raw_vision
    age_live_mount_cache(stream, now, start=1_500_000_000, count=160, stride=16)
    assert CAPTURE not in stream.fuser.raw_vision
    awaiting(stream, CAPTURE-10_000_000, epoch='old')
    flush(stream)
    np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)


@pytest.mark.parametrize('restore', ['exact', 'new_bracket'])
def test_mount_dependency_overflow_requires_complete_numeric_evidence(streams, restore):
    create, now, _ = streams
    stream = create()
    now[0] = CAPTURE+110_000_000
    mount(stream, START, 0., epoch='original')
    mount(stream, CAPTURE+100_000_000, 60., epoch='original')
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)
    for index in range(140):
        awaiting(stream, START+(index+1)*100_000, epoch='original')
        if index % 10 == 9:
            flush(stream)
    # A saturated source-evidence bracket cannot become silently trustworthy by
    # forgetting its oldest diagnostic. New numeric evidence makes it usable.
    assert CAPTURE not in stream.fuser.raw_vision
    if restore == 'exact':
        mount(stream, CAPTURE, 30., epoch='original')
    else:
        mount(stream, CAPTURE-10_000_000, 30., epoch='original')
        mount(stream, CAPTURE+10_000_000, 30., epoch='original')
    flush(stream)
    np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)


def test_native_observation_cache_is_bounded_and_releases_frozen_dependencies(streams, monkeypatch):
    create, now, _ = streams
    monkeypatch.setattr(external_odometry_fusion, '_MAX_EVENTS', 8)
    monkeypatch.setattr(rgbd_external_input, 'REPLAY_MAX_EVENTS', 8, raising=False)
    stream = create()
    now[0] = 2_010_000_000
    for index in range(24):
        stamp = START+index*1_000_000
        stream.visual(stamp, 'native', native_pose(0.))
        flush(stream)
    assert len(stream.native_visual) <= 8
    assert len(stream.pending_visual) <= 8
    retained_stamp = START+23_000_000
    mount(stream, retained_stamp, 0.)
    flush(stream)
    assert retained_stamp in stream.fuser.raw_vision
    for index in range(24, 48):
        stamp = START+index*1_000_000
        mount(stream, stamp, 0.)
        stream.visual(stamp, 'native', native_pose(0.))
        flush(stream)
    frozen = stream.fuser.base
    assert frozen.stamp > retained_stamp
    assert all(stamp > frozen.stamp for stamp in stream.native_visual)
    assert len(stream.native_visual) <= 8
    assert len(stream.mounts._retained) <= 8
    mount(stream, frozen.stamp, 90.)
    stream.visual(frozen.stamp, 'replacement', native_pose(180.))
    flush(stream)
    assert stream.fuser.base is frozen
    np.testing.assert_allclose(stream.fuser.current.transform, np.eye(4), atol=1e-14)


def test_pending_flood_cannot_evict_an_accepted_visual_owner(streams, monkeypatch):
    create, now, _ = streams
    monkeypatch.setattr(external_odometry_fusion, '_MAX_EVENTS', 8)
    monkeypatch.setattr(rgbd_external_input, 'REPLAY_MAX_EVENTS', 8)
    stream = create()
    now[0] = 2_050_000_000
    mount(stream, CAPTURE, 30.)
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)
    for index in range(24):
        stream.visual(2_000_000_000+index*1_000_000, 'native', native_pose(0.))
        flush(stream)
    assert CAPTURE in stream.native_visual
    assert len(stream.native_visual) <= 8
    mount(stream, CAPTURE, 0.)
    flush(stream)
    np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], rotation(30.), atol=1e-14)


@pytest.mark.parametrize('order', [(0., 30.), (30., 0.)])
@pytest.mark.parametrize('late_mount', [False, True])
def test_native_duplicate_selection_precedes_mount_projection(streams, order, late_mount):
    """Native 30 wins the pose tie; body-byte ordering under this mount reverses it."""
    create, now, _ = streams
    stream = create()
    now[0] = CAPTURE+110_000_000
    mount(stream, CAPTURE, 0. if late_mount else 30.)
    motion(stream, CAPTURE)
    for degrees in order:
        stream.visual(CAPTURE, 'native', native_pose(degrees))
        flush(stream)
    if late_mount:
        mount(stream, CAPTURE, 30.)
        flush(stream)
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)
    np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)
    assert samples(stream)[0].stamp_ns == CAPTURE
    assert len(samples(stream)) == 1


@pytest.mark.parametrize('amendment', ['exact', 'unavailable'])
def test_mount_replay_rebuilds_covariance_and_rejects_an_old_async_learning_result(
        streams, monkeypatch, amendment):
    create, now, _ = streams
    ordered, late = create(learning=True), create(learning=True)
    # ROS workers remain stubbed; the existing learning pool executes real fits.
    monkeypatch.setattr(rgbd_external_input.threading, 'Thread', Thread)
    covariance = np.diag([.01, .04, .09, .16, .25, .36])
    changed = START+500_000_000
    for stream in (ordered, late):
        for step in range(4):
            elapsed = step/4
            stamp = START+round(elapsed*1e9)
            now[0] = stamp+10_000_000
            degrees = 30. if stamp == changed else 0.
            if stream is ordered and stamp == changed:
                mount(stream, stamp, degrees if amendment == 'exact' else None)
            else:
                mount(stream, stamp, 0.)
            stream._receive('/external', NS(data=json.dumps(packet(elapsed, 100.+elapsed))))
            pose = native_pose(degrees, covariance)
            pose['position'][0] = elapsed
            stream.visual(stamp, 'native', pose)
            flush(stream)
    old_key, _, old_future = late.learning_work
    if amendment == 'exact':
        np.testing.assert_allclose(late.fuser.raw_vision[changed][2],
                                   [.0175, .0325, .09, .1825, .2275, .36], atol=1e-14)
    mount(late, changed, 30. if amendment == 'exact' else None)
    flush(late)
    if amendment == 'exact':
        np.testing.assert_allclose(late.fuser.raw_vision[changed][2], np.diag(covariance), atol=1e-14)
    else:
        assert changed not in late.fuser.raw_vision
    old_future.result(timeout=5.)
    late._complete_learning()
    assert late.fuser.current.learner.effective_after_ns is None
    if amendment == 'exact':
        assert late.learning_work[0] != old_key
    else:
        assert late.learning_work is None
    for stream in (ordered, late):
        finish_learning(stream, limit=3)
    np.testing.assert_allclose(late.fuser.current.transform, ordered.fuser.current.transform, atol=1e-12)
    np.testing.assert_allclose(late.fuser.current.covariance, ordered.fuser.current.covariance, atol=1e-12)
    np.testing.assert_allclose(late.fuser.current.learner.parameters, ordered.fuser.current.learner.parameters,
                               atol=1e-12)
    np.testing.assert_allclose(late.fuser.current.learner.covariance, ordered.fuser.current.learner.covariance,
                               atol=1e-12)
    assert len(late.fuser.current.learner.window) == len(ordered.fuser.current.learner.window)
    for left, right in zip(late.fuser.current.learner.window, ordered.fuser.current.learner.window):
        assert left[:2] == right[:2]
        np.testing.assert_allclose(left[4], right[4], atol=1e-12)
        np.testing.assert_allclose(left[5], right[5], atol=1e-12)
    # A selected native restart retains the body output segment, and unrelated
    # external sources cannot replace the selected motion during this replay.
    now[0] += 250_000_000
    final_stamp = now[0]-10_000_000
    for stream in (ordered, late):
        mount(stream, final_stamp, 0.)
        stream.visual(final_stamp, 'replacement_native', native_pose(90.))
        motion(stream, final_stamp, source='/other')
        flush(stream)
        assert stream.selected == '/external'
        assert final_stamp not in stream.fuser.raw_motion
        assert len({sample.segment_id for sample in samples(stream)}) == 1


@pytest.mark.parametrize('amendment', ['exact', 'unavailable', 'malformed'])
def test_evicted_mount_amendment_still_revises_accepted_camera_evidence(streams, monkeypatch, amendment):
    create, now, _ = streams
    monkeypatch.setattr(rgbd_external_input, '_MAX_PENDING_EVENTS', 4)
    stream = create()
    now[0] = CAPTURE+110_000_000
    mount(stream, CAPTURE, 0.)
    motion(stream, CAPTURE)
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)
    if amendment == 'malformed':
        stream._receive_mount(NS(data=json.dumps(dict(stamp_ns=CAPTURE, matrix=[[1.]]))))
    else:
        mount(stream, CAPTURE, 30. if amendment == 'exact' else None)
    for index in range(4):
        motion(stream, CAPTURE+index*1_000_000, source='/other')
    assert stream.dropped == 1
    flush(stream)
    if amendment == 'exact':
        np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)
    else:
        assert CAPTURE not in stream.fuser.raw_vision
        assert stream.fuser.current.visual is None
        assert not stream.fuser.pending_output_states(0)
    assert len(samples(stream)) == 1


@pytest.mark.parametrize('surviving_bracket', [False, True])
def test_mount_eviction_ledger_saturation_invalidates_unknown_dependencies(streams, monkeypatch, surviving_bracket):
    create, now, _ = streams
    monkeypatch.setattr(rgbd_external_input, '_MAX_PENDING_EVENTS', 4)
    stream = create()
    now[0] = CAPTURE+110_000_000
    mount(stream, CAPTURE, 0.)
    motion(stream, CAPTURE)
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)
    mount(stream, CAPTURE, None)
    for index in range(12):
        mount(stream, 2_000_000_000+index*1_000_000, 0.)
    if surviving_bracket:
        mount(stream, START, 0.)
        mount(stream, CAPTURE+100_000_000, 60.)
    assert stream.events.qsize() <= 4
    flush(stream)
    assert CAPTURE not in stream.fuser.raw_vision
    assert len(stream.evicted_mounts) <= 4
    mount(stream, CAPTURE, 30.)
    flush(stream)
    np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)
    assert len(samples(stream)) == 1


def test_unrelated_mounts_do_not_repeat_old_camera_projection(streams, monkeypatch):
    create, now, _ = streams
    stream = create()
    now[0] = CAPTURE+110_000_000
    for stamp in (START, CAPTURE):
        mount(stream, stamp, 0.)
        stream.visual(stamp, 'native', native_pose(0.))
    flush(stream)
    projections = []
    project = rgbd_external_input.body_pose_observation

    def observe_projection(pose, transform):
        projections.append(transform)
        return project(pose, transform)

    monkeypatch.setattr(rgbd_external_input, 'body_pose_observation', observe_projection)
    mount(stream, 2_000_000_000, 90.)
    flush(stream)
    assert not projections
    np.testing.assert_allclose(stream.fuser.current.transform, np.eye(4), atol=1e-14)


@pytest.mark.parametrize('amendment', ['retract_old_endpoint', 'restore_earlier_endpoint'])
def test_async_learning_revisits_eligible_solves_shifted_by_mount_replay(streams, monkeypatch, amendment, request):
    create, now, _ = streams
    ordered, late = create(learning=True), create(learning=True)
    monkeypatch.setattr(rgbd_external_input.threading, 'Thread', Thread)
    release_fit = Event()
    request.addfinalizer(release_fit.set)
    fit = ExternalMotionLearner.fit

    def fit_after_amendment(learner):
        release_fit.wait()
        return fit(learner)

    monkeypatch.setattr(ExternalMotionLearner, 'fit', fit_after_amendment)
    retract = amendment == 'retract_old_endpoint'
    changed = START+(750_000_000 if retract else 500_000_000)
    count = 7 if retract else 5
    for stream in (ordered, late):
        for step in range(count):
            elapsed = step*.25
            stamp = START+round(elapsed*1e9)
            now[0] = stamp+10_000_000
            unavailable = stamp == changed and ((stream is ordered) if retract else (stream is late))
            mount(stream, stamp, None if unavailable else 0.)
            stream._receive('/external', NS(data=json.dumps(packet(elapsed, 100.+elapsed))))
            pose = native_pose(0.)
            pose['position'][0] = 1.4*elapsed
            stream.visual(stamp, 'native', pose)
            flush(stream)
    original_solve = late.learning_work[0][0]
    assert original_solve == START+(750_000_000 if retract else 1_000_000_000)
    mount(late, changed, None if retract else 0.)
    flush(late)
    if retract:
        assert original_solve not in late.fuser.raw_vision
    else:
        assert original_solve in late.fuser.raw_vision
    replay_starts = []
    rebuild = late.fuser._rebuild

    def record_rebuild(stamp):
        replay_starts.append(stamp)
        return rebuild(stamp)

    monkeypatch.setattr(late.fuser, '_rebuild', record_rebuild)
    release_fit.set()
    for stream in (ordered, late):
        finish_learning(stream)
    assert min(replay_starts) == START+(1_000_000_000 if retract else 750_000_000)
    left, right = ordered.fuser.current.learner, late.fuser.current.learner
    assert len(left.window) == len(right.window) == (5 if retract else 4)
    for a, b in zip(left.window, right.window):
        assert a[:2] == b[:2]
        np.testing.assert_allclose(a[4], b[4], atol=1e-12)
        np.testing.assert_allclose(a[5], b[5], atol=1e-12)
    assert np.exp(left.parameters[0]) == pytest.approx(1.4, abs=1e-6)
    assert left.effective_after_ns == START+(1_500_000_000 if retract else 750_000_000)
    assert left.rank == 6
    assert right.effective_after_ns == left.effective_after_ns
    assert right.rank == left.rank
    np.testing.assert_allclose(right.parameters, left.parameters, atol=1e-10)
    np.testing.assert_allclose(right.covariance, left.covariance, atol=1e-10)
    np.testing.assert_allclose(late.fuser.current.transform, ordered.fuser.current.transform, atol=1e-10)
    # A fresh external-only prediction must use the same recovered calibration.
    elapsed = (count-1)*.25+.75
    now[0] = START+round(elapsed*1e9)+10_000_000
    for stream in (ordered, late):
        stream._receive('/external', NS(data=json.dumps(packet(elapsed, 100.+elapsed))))
        flush(stream)
    np.testing.assert_allclose(late.fuser.current.transform, ordered.fuser.current.transform, atol=1e-9)
    assert samples(late)[-1].stamp_ns == START+round(elapsed*1e9)
    # Replayed calibration agrees immediately at the capture-time estimate.
    # A public pose that already departed from this history can converge over
    # fresh measurements without exposing a single discontinuity to SLAM.
    for step in range(1, 9):
        stamp = elapsed + step*.25
        now[0] = START+round(stamp*1e9)+10_000_000
        for stream in (ordered, late):
            stream._receive('/external', NS(data=json.dumps(packet(stamp, 100.+stamp))))
            flush(stream)
    np.testing.assert_allclose(samples(late)[-1].position, samples(ordered)[-1].position, atol=1e-9)


@pytest.mark.parametrize('existing_owner', [True, False])
def test_large_legal_mount_batch_preserves_boundaries_before_live_cache_eviction(
        streams, monkeypatch, existing_owner):
    create, now, _ = streams
    stream = create()
    now[0] = CAPTURE+110_000_000
    mount(stream, CAPTURE-100_000_000, 0.)
    mount(stream, CAPTURE+100_000_000, 0.)
    motion(stream, CAPTURE)
    if existing_owner:
        stream.visual(CAPTURE, 'native', native_pose(30.))
    else:
        mount(stream, CAPTURE-10_000_000, None)
        # Keep known boundary evidence in the current live cache, without a
        # visual owner yet. Two captures first arrive in the large batch below.
        for index in range(10):
            mount(stream, 3_000_000_000+index*1_000_000, 0.)
    flush(stream)
    before = list(stream.publisher.messages)
    if existing_owner:
        mount(stream, CAPTURE-10_000_000, None)
    else:
        mount(stream, 2_000_000_000, 0.)

    def produce():
        for index in range(128 if existing_owner else 124):
            mount(stream, 2_001_000_000+index*1_000_000, 0.)
        if not existing_owner:
            mount(stream, CAPTURE-100_000_000, 0.)
            mount(stream, CAPTURE+100_000_000, 0.)
            for stamp in (CAPTURE, CAPTURE+1_000_000):
                stream.visual(stamp, 'native', native_pose(30.))

    ready = take_ready_while_paused(stream, monkeypatch, produce)
    assert len(ready) == 129
    assert not any(event[0] == 'mount_fault' for event in ready)
    stream._apply_ready(ready)
    assert CAPTURE not in stream.fuser.raw_vision
    assert CAPTURE+1_000_000 not in stream.fuser.raw_vision
    assert stream.publisher.messages == before
    assert all(len(evidence) <= 128 for evidence in stream.mounts._retained.values())
    # Both accepted and first-seen captures remain restorable without a resend.
    mount(stream, CAPTURE-10_000_000, 0.)
    flush(stream)
    expected = [CAPTURE] if existing_owner else [CAPTURE, CAPTURE+1_000_000]
    assert sorted(stream.fuser.raw_vision) == expected


@pytest.mark.parametrize('kind', ['singular', 'reflection', 'scale', 'projective'])
def test_invalid_rigid_mount_retracts_evidence_and_allows_following_visual(streams, kind):
    create, now, _ = streams
    stream = create()
    now[0] = CAPTURE+110_000_000
    mount(stream, CAPTURE, 0.)
    motion(stream, CAPTURE)
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)
    newer = CAPTURE+100_000_000
    stream._receive_mount(NS(data=json.dumps(dict(stamp_ns=CAPTURE, matrix=bad_matrix(kind).tolist()))))
    mount(stream, newer, 0.)
    stream.visual(newer, 'native', native_pose(0.))
    flush(stream)
    assert CAPTURE not in stream.fuser.raw_vision
    np.testing.assert_allclose(stream.fuser.raw_vision[newer][1], np.eye(4), atol=1e-14)
    assert stream.last_error is not None
    assert samples(stream)[-1].stamp_ns == newer


def test_float32_composed_rotation_remains_a_usable_mount():
    observer = CaptureMounts(dict(topic='/mount'), 'camera', None)
    # Composition produces a small ordinary float32 orthogonality residual.
    matrix = np.eye(4, dtype=np.float32)
    increment = rotation(.7).astype(np.float32)
    for _ in range(200):
        matrix = matrix @ increment
    matrix[:3, 3] = [.1, -.2, .3]
    observer.observe(dict(stamp_ns=CAPTURE, matrix=matrix.tolist()), CAPTURE)
    np.testing.assert_allclose(observer.matrix_at(CAPTURE), matrix, atol=1e-7)


@pytest.mark.parametrize('evicted', [False, True])
def test_malformed_mount_json_is_an_ordered_fault_even_if_evicted(streams, monkeypatch, evicted):
    create, now, _ = streams
    monkeypatch.setattr(rgbd_external_input, '_MAX_PENDING_EVENTS', 4)
    stream = create()
    now[0] = CAPTURE+110_000_000
    mount(stream, CAPTURE, 0.)
    motion(stream, CAPTURE)
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)
    stream._receive_mount(NS(data='{'))
    if evicted:
        for index in range(4):
            motion(stream, CAPTURE+index*1_000_000, source='/other')
    flush(stream)
    assert CAPTURE not in stream.fuser.raw_vision
    assert stream.fuser.current.visual is None
    assert stream.last_error is not None
    assert len(samples(stream)) == 1
    mount(stream, CAPTURE, 30.)
    flush(stream)
    np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)


@pytest.mark.parametrize('boundary', ['unavailable', 'malformed'])
@pytest.mark.parametrize('boundary_last', [True, False])
def test_ingress_order_survives_eviction_after_consumer_takes_head(streams, monkeypatch, boundary, boundary_last):
    create, now, _ = streams
    monkeypatch.setattr(rgbd_external_input, '_MAX_PENDING_EVENTS', 2)
    stream = create()
    now[0] = CAPTURE+110_000_000
    mount(stream, CAPTURE, 0.)
    motion(stream, CAPTURE)
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)

    def boundary_event():
        if boundary == 'unavailable':
            mount(stream, CAPTURE, None)
        else:
            stream._receive_mount(NS(data='{'))

    # Consumer removes A; producer evicts B while A is outside the queue.
    # Both orderings matter: a newer numeric correction must also restore data.
    if boundary_last:
        mount(stream, CAPTURE, 30.)
        boundary_event()
    else:
        boundary_event()
        mount(stream, CAPTURE, 30.)

    def produce():
        for index in range(2):
            motion(stream, CAPTURE+index*1_000_000, source='/other')

    ready = take_ready_while_paused(stream, monkeypatch, produce)
    stream._apply_ready(ready)
    if boundary_last:
        assert CAPTURE not in stream.fuser.raw_vision
    else:
        np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)
    assert len(samples(stream)) == 1


def test_widened_bracket_keeps_source_boundary_outside_previous_nearest_endpoints(streams):
    create, now, _ = streams
    stream = create()
    now[0] = START+60_000_000
    mount(stream, START-50_000_000, 0., epoch='B')
    awaiting(stream, START-30_000_000, epoch='C')
    mount(stream, START-20_000_000, 0., epoch='A')
    mount(stream, START+50_000_000, 0.)
    stream.visual(START, 'native', native_pose(0.))
    flush(stream)
    assert START in stream.fuser.raw_vision
    age_live_mount_cache(stream, now)
    awaiting(stream, START-20_000_000, epoch='B')
    mount(stream, START-50_000_000, 0., epoch='B')
    flush(stream)
    assert START not in stream.fuser.raw_vision
    assert stream.mounts.matrix_at(START) is None


@pytest.mark.parametrize('temporary_resolution', ['exact', 'narrow_bracket'])
def test_missing_evidence_survives_temporary_exact_or_narrow_bracket(streams, temporary_resolution):
    create, now, _ = streams
    stream = create()
    now[0] = START+110_000_000
    mount(stream, START-100_000_000, 0., epoch='A')
    mount(stream, START+100_000_000, 0., epoch='A')
    stream.visual(START, 'native', native_pose(0.))
    flush(stream)
    for index in range(140):
        awaiting(stream, START-90_000_000+index*100_000, epoch='C' if index == 0 else None)
        if index % 10 == 9:
            flush(stream)
    assert START not in stream.fuser.raw_vision
    if temporary_resolution == 'exact':
        mount(stream, START, 0., epoch='A')
    else:
        mount(stream, START-10_000_000, 0., epoch='A')
        mount(stream, START+10_000_000, 0., epoch='A')
    flush(stream)
    assert START in stream.fuser.raw_vision
    age_live_mount_cache(stream, now)
    if temporary_resolution == 'exact':
        awaiting(stream, START, epoch='B')
    else:
        awaiting(stream, START-10_000_000, epoch='B')
        awaiting(stream, START+10_000_000, epoch='B')
    mount(stream, START-100_000_000, 0., epoch='B')
    mount(stream, START+100_000_000, 0., epoch='B')
    flush(stream)
    assert START not in stream.fuser.raw_vision
    assert len(stream.mounts._retained[START]) <= 128


def test_idle_retraction_keeps_previously_accepted_owner_until_replay_base_freezes(streams):
    create, now, _ = streams
    stream = create()
    now[0] = CAPTURE+10_000_000
    mount(stream, CAPTURE, 0.)
    motion(stream, CAPTURE)
    stream.visual(CAPTURE, 'native', native_pose(30.))
    flush(stream)
    frozen = stream.fuser.base
    now[0] = CAPTURE+rgbd_external_input.REPLAY_HISTORY_NS+2_000_000_000
    mount(stream, CAPTURE, None)
    flush(stream)
    assert CAPTURE not in stream.fuser.raw_vision
    assert CAPTURE in stream.native_visual
    mount(stream, CAPTURE, 30.)
    flush(stream)
    np.testing.assert_allclose(stream.fuser.raw_vision[CAPTURE][1], np.eye(4), atol=1e-14)
    assert stream.fuser.base is frozen
    assert len(samples(stream)) == 1
    assert stream.accepted_visual == {CAPTURE}
    # Once fresh measurements advance the immutable base, the extra lifetime
    # marker and its native owner are released together.
    for offset in (0, 100_000_000):
        now[0] += offset
        motion(stream, now[0]-10_000_000)
        flush(stream)
    assert stream.fuser.base.stamp >= CAPTURE
    assert CAPTURE not in stream.native_visual
    assert CAPTURE not in stream.accepted_visual
    assert samples(stream)[-1].stamp_ns > CAPTURE
