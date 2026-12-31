import json
import threading
import time
from itertools import count
from threading import Event, Thread
from types import SimpleNamespace as NS

import numpy as np
import pytest

from plugins import rgbd_external_input
from plugins.external_motion_learning import ExternalMotionLearner
from plugins.rgbd_body_mount import CaptureMounts
from plugins.rgbd_odometry import RgbdOdometryPlugin
from test_external_odometry_fusion import attitude_packet, packet, pose_at
from plugins.external_odometry_fusion import decode_motion
from plugins.pointcloud_slam_odom import decode_slam_odom
from test_pointcloud_slam_stream import stream as slam_stream
from test_rgbd_odometry_contract import declarations
from test_rgbd_odometry_status import sessions  # noqa: F401
from test_rgbd_odometry_recovery import assisted_runtime, images
from vision_stubs import _FakeExecutor


def fusion_input():
    return rgbd_external_input.ExternalOdometryInput('/fused/state/odom', dict(
        frame_id='body', external_topic='/external', external_candidates=['/external']), learning=False)


def test_future_motion_cannot_advance_replay_or_publication(sessions):
    _, now, _ = sessions
    stream = fusion_input()
    try:
        for capture in (9.9, 10., 3609.9, 3610., 10.1, 10.2):
            if capture < 100.:
                now[0] = round(capture*1e9)
            stream._receive('/external', NS(data=json.dumps(packet(capture-1., capture))))
            stream._apply_ready(stream._take_ready())
        samples = [json.loads(message) for message in stream.publisher.messages]
        assert [sample['vendor']['motus_slam']['stamp_ns'] for sample in samples] == [
            10_000_000_000, 10_100_000_000, 10_200_000_000]
        assert samples[-1]['pose']['position'][0] == pytest.approx(.3)
        assert max(stream.fuser.raw_motion) == 10_200_000_000
    finally:
        stream.close()


def test_established_source_replays_delayed_motion_within_history(sessions):
    _, now, _ = sessions
    stream = fusion_input()

    def send(capture, velocity):
        motion = packet(capture-1., twist=[velocity, 0., 0., 0., 0., 0.])
        stream._receive('/external', NS(data=json.dumps(motion)))
        stream._apply_ready(stream._take_ready())

    try:
        for t in (7., 8., 9., 10.):
            now[0] = round(t*1e9)
            send(t, 1.)
        send(7.5, 1.04)  # Within replay history, older than the publication timeout.
        now[0] = 10_100_000_000
        send(10.1, 1.)
        samples = [json.loads(msg) for msg in stream.publisher.messages]
        assert [s['vendor']['motus_slam']['stamp_ns'] for s in samples] == [
            8_000_000_000, 9_000_000_000, 10_000_000_000, 10_100_000_000]
        assert samples[-1]['pose']['position'][0] == pytest.approx(3.12)
    finally:
        stream.close()


def test_auto_source_needs_its_own_fresh_usable_interval(sessions):
    _, now, _ = sessions
    now[0] = 10_000_000_000
    stream = rgbd_external_input.ExternalOdometryInput('/fused/state/odom', dict(
        frame_id='body', external_candidates=['/old', '/live']), learning=False)
    try:
        for source, t, x, reset in (('/old', 0., None, True), ('/old', 8.8, None, True),
                                     ('/old', 8.85, 100., False), ('/live', 8.9, 20., False)):
            stream._apply(('motion', source, *decode_motion(packet(t, x, reset=reset), now[0])))
            assert stream.selected is None
        for t in (8.95, 9.):
            yaw_only = packet(t, twist=[None, None, None, None, None, .5])
            stream._apply(('motion', '/old', *decode_motion(yaw_only, now[0])))
            assert stream.selected is None  # A partial stream alone cannot establish a body track.
        stream._apply(('motion', '/live', *decode_motion(packet(9., 20.1), now[0])))
        assert stream.selected == '/live'
        assert json.loads(stream.publisher.messages[-1])['pose']['position'][0] == pytest.approx(.1)
        assert sorted(stream.fuser.raw_motion) == [9_900_000_000, 10_000_000_000]
    finally:
        stream.close()


def test_fusion_rejects_stale_measurements_even_during_publication(sessions):
    _, now, _ = sessions
    stream = fusion_input()
    try:
        now[0] = 31_000_000_000
        for t in (0., .2):
            stream._apply(('motion', '/external', *decode_motion(packet(t, t), now[0])))
        assert not stream.publisher.messages
        assert stream.info()['status'] == 'lost'
        assert stream.info()['stamp_ns'] == 1_200_000_000
        assert stream.info()['reason'] == 'external fusion measurement is stale'

        for t in (30., 30.2):
            now[0] = 1_010_000_000 + round(t*1e9)
            stream._apply(('motion', '/external', *decode_motion(packet(t, t), now[0])))
        assert stream.info()['status'] == 'tracking'
        assert json.loads(stream.publisher.messages[-1])['vendor']['motus_slam']['stamp_ns'] == 31_200_000_000
        now[0] += 2_000_000_000
        assert stream.info()['status'] == 'lost'
    finally:
        stream.close()


def test_stale_fusion_recovers_current_motion_before_replaying_history(sessions, monkeypatch):
    _, now, _ = sessions
    stream = fusion_input()
    try:
        now[0] = 1_120_000_000
        for sec in (0., .1):
            stream._receive('/external', NS(data=json.dumps(packet(sec, 0.))))
        stream._apply_ready(stream._take_ready())
        previous_segment = stream.info()['segment_id']
        rebuild = stream.fuser._rebuild
        now[0] = 1_320_000_000
        stream._receive('/external', NS(data=json.dumps(packet(.3, 0.))))

        def missed_deadline(begin):
            rebuild(begin)
            now[0] += 1_600_000_000

        with monkeypatch.context() as context:
            context.setattr(stream.fuser, '_rebuild', missed_deadline)
            stream._apply_ready(stream._take_ready())
        assert stream.fuser.current.stamp == 1_300_000_000
        assert stream.info()['stamp_ns'] == 1_100_000_000
        now[0] = 4_000_000_000
        captured = 1_060_000_000
        queued_visual = 3_750_000_000
        old_pose = dict(position=[0., 0., 0.], quaternion=[0., 0., 0., 1.])
        stream.visual(captured, 'native', old_pose)
        stream.visual(queued_visual, 'native', old_pose)
        for sec in (2.9, 2.95):
            stream._receive('/external', NS(data=json.dumps(packet(sec, 0.))))
        def expensive_history(begin):
            if begin <= captured:
                now[0] += 1_600_000_000
            rebuild(begin)

        with monkeypatch.context() as context:
            context.setattr(stream.fuser, '_rebuild', expensive_history)
            stream._apply_ready(stream._take_ready())
        info = stream.info()
        assert info['status'] == 'tracking'
        assert info['stamp_ns'] == 3_950_000_000
        assert info['segment_id'] == previous_segment
        assert captured not in stream.fuser.raw_vision
        assert queued_visual not in stream.fuser.raw_vision

        stream.visual(captured, 'native', old_pose)
        stream._apply_ready(stream._take_ready())
        assert captured in stream.fuser.raw_vision
    finally:
        stream.close()


@pytest.mark.parametrize('first, fail_publication', [
    (10_200_000_000, False), (10_900_000_000, False), (10_200_000_000, True),
])
def test_fusion_publishes_a_completed_checkpoint_before_slow_replay_finishes(
        sessions, monkeypatch, first, fail_publication):
    _, now, _ = sessions
    stream = fusion_input()
    try:
        for stamp in (9_700_000_000, 9_800_000_000, 10_000_000_000):
            now[0] = stamp
            motion = packet((stamp - 1_000_000_000) / 1e9, stamp / 1e9)
            stream._receive('/external', NS(data=json.dumps(motion)))
            stream._apply_ready(stream._take_ready())
        segment = stream.info()['segment_id']
        now[0] = 11_200_000_000
        late_visual = 9_900_000_000
        stream.visual(late_visual, 'native', dict(position=[.2, 0., 0.], quaternion=[0., 0., 0., 1.]))
        queued = sorted({first, 10_900_000_000, 11_100_000_000, 11_200_000_000})
        for stamp in queued:
            motion = packet((stamp - 1_000_000_000) / 1e9, stamp / 1e9)
            stream._receive('/external', NS(data=json.dumps(motion)))
        if fail_publication:
            publish = stream.publisher.publish

            def publish_after_failure(message):
                if json.loads(message.data)['vendor']['motus_slam']['stamp_ns'] == first:
                    raise RuntimeError('transient publish error')
                publish(message)

            monkeypatch.setattr(stream.publisher, 'publish', publish_after_failure)

        during_replay = []
        advance = stream.fuser._advance

        def slow_advance(state, stamp, times):
            if stamp == 10_900_000_000:
                now[0] += 350_000_000
            if stamp == 11_100_000_000:
                during_replay.append(stream.info())
            return advance(state, stamp, times)

        monkeypatch.setattr(stream.fuser, '_advance', slow_advance)
        stream._apply_ready(stream._take_ready())

        assert during_replay[0]['stamp_ns'] == (queued[1] if fail_publication else first)
        assert during_replay[0]['status'] == 'tracking'
        assert during_replay[0]['segment_id'] == segment
        assert late_visual in stream.fuser.raw_vision
        assert stream.fuser.current.visual[0] == late_visual
        assert stream.info()['stamp_ns'] == 11_200_000_000
        stamps = [json.loads(msg)['vendor']['motus_slam']['stamp_ns'] for msg in stream.publisher.messages]
        assert stamps == [9_800_000_000, 10_000_000_000, *queued[int(fail_publication):]]
        assert stream.last_error == ('transient publish error' if fail_publication else None)
    finally:
        stream.close()


def test_fusion_queue_keeps_recent_events_and_skips_expired_work(sessions, monkeypatch):
    _, now, _ = sessions
    now[0] = 1_900_000_000
    enqueued_at = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: enqueued_at[0])
    monkeypatch.setattr(rgbd_external_input, '_MAX_PENDING_EVENTS', 4, raising=False)
    stream = fusion_input()
    source = stream.node.subscriptions[0]
    try:
        for i in range(8):
            t = i / 20
            source.callback(NS(data=json.dumps(packet(t, t))))
        assert stream.events.qsize() == 4
        assert stream.dropped == 4
        assert [event[2] for event in stream._take_ready()] == [
            1_200_000_000, 1_250_000_000, 1_300_000_000, 1_350_000_000]
        source.callback(NS(data=json.dumps(packet(.4, .4))))
        enqueued_at[0] += .5
        now[0] = 3_000_000_000
        # This backlog has no accepted frontier. Queue residence alone cannot
        # turn the 1.4 s packet into the initial motion sample.
        stream._apply_ready(stream._take_ready())
        assert not stream.fuser.raw_motion
        assert not stream.publisher.messages
        assert stream.dropped == 5
        for t in (1.9, 1.95):
            source.callback(NS(data=json.dumps(packet(t, t))))
        stream._apply_ready(stream._take_ready())
        emitted, = stream.publisher.messages
        assert json.loads(emitted)['pose']['position'][0] == pytest.approx(.05)
    finally:
        stream.close()


def test_fusion_batch_publishes_fresh_intermediate_measurements(sessions, monkeypatch):
    _, now, _ = sessions
    stream = fusion_input()
    try:
        now[0] = 1_250_000_000
        for at in (0., .08, .16, .24):
            stream._receive('/external', NS(data=json.dumps(packet(at, at))))

        rebuilds = []
        rebuild = stream.fuser._rebuild

        def count_rebuild(stamp):
            rebuilds.append(stamp)
            rebuild(stamp)

        monkeypatch.setattr(stream.fuser, '_rebuild', count_rebuild)
        stream._apply_ready(stream._take_ready())
        packets = [json.loads(msg) for msg in stream.publisher.messages]
        assert [p['vendor']['motus_slam']['stamp_ns'] for p in packets] == [
            1_080_000_000, 1_160_000_000, 1_240_000_000]
        assert [p['pose']['position'][0] for p in packets] == pytest.approx([.08, .16, .24])
        assert len(rebuilds) == 1
    finally:
        stream.close()


def test_partial_attitude_cannot_publish_a_pose_until_measured_translation_returns(sessions):
    _, now, _ = sessions
    now[0] = 1_500_000_000
    stream = fusion_input()
    try:
        for item in (attitude_packet(0., 10., 0., .6),
                     attitude_packet(.1, 10.1, 0., .6),
                     attitude_packet(.31, -20., .126, .6, frame='new_leg')):
            stream._apply(('motion', '/external', *decode_motion(item, now[0])))
        previous, = [json.loads(msg) for msg in stream.publisher.messages]
        assert previous['vendor']['motus_slam']['stamp_ns'] == 1_100_000_000
        sample = attitude_packet(.41, -19.9, .186, .6, frame='new_leg')
        stream._apply(('motion', '/external', *decode_motion(sample, now[0])))
        latest = json.loads(stream.publisher.messages[-1])
        assert len(stream.publisher.messages) == 2
        assert latest['vendor']['motus_slam']['stamp_ns'] == 1_410_000_000
        assert latest['pose']['quaternion'][2] == pytest.approx(np.sin(.186/2))
    finally:
        stream.close()


def test_fusion_backlog_keeps_measured_pose_brackets_without_publishing_stale_poses(sessions, monkeypatch):
    _, now, _ = sessions
    tick = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: tick[0])
    stream = fusion_input()
    try:
        for at in (0., .1, 1.6, 1.7, 1.8):
            now[0] = 1_010_000_000 + round(at*1e9)
            stream._receive('/external', NS(data=json.dumps(packet(at, at))))
        tick[0] = .35
        now[0] = 2_950_000_000
        stream._apply_ready(stream._take_ready())
        stamps = [json.loads(msg)['vendor']['motus_slam']['stamp_ns'] for msg in stream.publisher.messages]
        assert stamps == [2_600_000_000, 2_700_000_000, 2_800_000_000]
        positions = [json.loads(msg)['pose']['position'][0] for msg in stream.publisher.messages]
        assert positions == pytest.approx([1.6, 1.7, 1.8])
        assert stream.dropped == 0
    finally:
        stream.close()


def test_visual_backlog_publishes_fresh_measured_captures(sessions, monkeypatch):
    _, now, _ = sessions
    tick = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: tick[0])
    stream = fusion_input()
    try:
        now[0] = 1_210_000_000
        for stamp, x in ((1_000_000_000, 0.), (1_100_000_000, .1), (1_200_000_000, .2)):
            stream.visual(stamp, 'native', dict(position=[x, 0., 0.], quaternion=[0., 0., 0., 1.]))
        tick[0] = .35
        now[0] = 1_560_000_000
        stream._apply_ready(stream._take_ready())
        samples = [decode_slam_odom(json.loads(msg)) for msg in stream.publisher.messages]
        assert [sample.stamp_ns for sample in samples] == [1_000_000_000, 1_100_000_000, 1_200_000_000]
        assert [sample.position[0] for sample in samples] == pytest.approx([0., .1, .2])
        assert len({sample.segment_id for sample in samples}) == 1
        assert stream.dropped == 0
    finally:
        stream.close()


@pytest.mark.parametrize('boundary', ['none', 'before_bracket', 'after_bracket', 'malformed'])
def test_visual_backlog_keeps_dynamic_mount_evidence_and_boundaries(sessions, monkeypatch, boundary):
    _, now, _ = sessions
    tick = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: tick[0])
    now[0] = 1_310_000_000
    stream = rgbd_external_input.ExternalOdometryInput('/fused/state/odom', dict(
        frame_id='camera', body_mount=dict(topic='/mount'), external_topic='/external',
        external_candidates=['/external']), learning=False)

    def mount(stamp, x):
        stream._receive_mount(NS(data=json.dumps(dict(
            stamp_ns=stamp, matrix=None if x is None else pose_at(x).tolist()))))

    try:
        for at in (0., .1):
            stream._receive('/external', NS(data=json.dumps(packet(at, 100.+at))))
        stream._apply_ready(stream._take_ready())
        mount(1_100_000_000, 1.)
        for stamp, x in ((1_100_000_000, 1.1), (1_200_000_000, 2.2)):
            stream.visual(stamp, 'native', dict(position=[x, 0., 0.], quaternion=[0., 0., 0., 1.]))
        if boundary == 'before_bracket':
            mount(1_200_000_000, None)
        mount(1_300_000_000, 3.)  # Arrives after the visual capture needing interpolation.
        if boundary == 'after_bracket':
            mount(1_200_000_000, None)
        elif boundary == 'malformed':
            stream._receive_mount(NS(data=json.dumps(dict(stamp_ns=1_200_000_000, matrix=[[1.]]))))
        tick[0] = .35
        now[0] = 1_660_000_000
        stream._apply_ready(stream._take_ready())
        if boundary != 'none':
            assert len(stream.publisher.messages) == 1
            assert stream._camera_mount(1_200_000_000) is None
            if boundary == 'malformed':
                assert stream.last_error is not None
                mount(1_100_000_000, 1.)
                mount(1_300_000_000, 3.)
            else:
                mount(1_200_000_000, 2.)
            stream._apply_ready(stream._take_ready())
        packets = [json.loads(msg) for msg in stream.publisher.messages]
        samples = [decode_slam_odom(item) for item in packets]
        assert [sample.stamp_ns for sample in samples] == [1_100_000_000, 1_200_000_000]
        assert [sample.position[0] for sample in samples] == pytest.approx([.1, .2])
        assert samples[0].segment_id == samples[1].segment_id
        assert packets[-1]['vendor']['camera_mount']['packet']['matrix'][0][3] == pytest.approx(2.)
    finally:
        stream.close()


def test_visual_backlog_replays_old_correction_without_republishing_its_stamp(sessions, monkeypatch):
    _, now, _ = sessions
    tick = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: tick[0])
    stream = fusion_input()
    try:
        now[0] = 1_010_000_000
        stream.visual(1_000_000_000, 'native', dict(position=[0., 0., 0.], quaternion=[0., 0., 0., 1.]))
        stream._receive('/external', NS(data=json.dumps(packet(0., 100.))))
        stream._apply_ready(stream._take_ready())
        now[0] = 2_010_000_000
        stream._receive('/external', NS(data=json.dumps(packet(1., 101.))))
        stream._apply_ready(stream._take_ready())
        # Accepted while fresh, then queued until it is too old for publication.
        stream.visual(2_000_000_000, 'native', dict(position=[.98, 0., 0.], quaternion=[0., 0., 0., 1.]))
        for at in (2., 3.):
            now[0] = 1_010_000_000 + round(at*1e9)
            stream._receive('/external', NS(data=json.dumps(packet(at, 100.+at))))
        tick[0] = 2.1
        now[0] = 4_110_000_000
        stream._apply_ready(stream._take_ready())
        samples = [decode_slam_odom(json.loads(msg)) for msg in stream.publisher.messages]
        assert [sample.stamp_ns for sample in samples] == [
            1_000_000_000, 2_000_000_000, 3_000_000_000, 4_000_000_000]
        assert 2.95 < samples[-1].position[0] < 3.
        assert stream.dropped == 0
    finally:
        stream.close()


@pytest.mark.parametrize('queue_delay', [0., .35])
@pytest.mark.parametrize('bad_stamp', [1_000_000_000, 3_600_000_000_000])
def test_visual_queue_rejects_expired_and_future_captures(sessions, monkeypatch, queue_delay, bad_stamp):
    _, now, _ = sessions
    tick = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: tick[0])
    stream = fusion_input()
    try:
        now[0] = 20_000_000_000
        stream.visual(20_000_000_000, 'native', dict(position=[0., 0., 0.], quaternion=[0., 0., 0., 1.]))
        stream._apply_ready(stream._take_ready())
        stream.visual(bad_stamp, 'other', dict(position=[100., 0., 0.], quaternion=[0., 0., 0., 1.]))
        tick[0] = queue_delay
        now[0] = 20_500_000_000
        stream._apply_ready(stream._take_ready())
        stream.visual(20_100_000_000, 'native', dict(position=[.1, 0., 0.], quaternion=[0., 0., 0., 1.]))
        stream._apply_ready(stream._take_ready())
        samples = [decode_slam_odom(json.loads(msg)) for msg in stream.publisher.messages]
        assert [sample.stamp_ns for sample in samples] == [20_000_000_000, 20_100_000_000]
        assert samples[-1].position[0] == pytest.approx(.1)
        assert stream.fuser.current.stamp == 20_100_000_000
        assert stream.dropped == 1
    finally:
        stream.close()


def test_pending_visual_expires_before_its_mount_arrives(sessions):
    _, now, _ = sessions
    stream = rgbd_external_input.ExternalOdometryInput('/fused/state/odom', dict(
        frame_id='camera', body_mount=dict(topic='/mount'), external_topic='/external',
        external_candidates=['/external']), learning=False)
    try:
        now[0] = 1_010_000_000
        stream._receive('/external', NS(data=json.dumps(packet(0., 100.))))
        stream.visual(1_000_000_000, 'old_native', dict(position=[100., 0., 0.], quaternion=[0., 0., 0., 1.]))
        stream._apply_ready(stream._take_ready())
        assert not stream.publisher.messages
        now[0] = 20_010_000_000
        for stamp in (1_000_000_000, 20_000_000_000):
            stream._receive_mount(NS(data=json.dumps(dict(stamp_ns=stamp, matrix=np.eye(4).tolist()))))
        stream.visual(20_000_000_000, 'new_native', dict(position=[0., 0., 0.], quaternion=[0., 0., 0., 1.]))
        stream._apply_ready(stream._take_ready())
        sample, = [decode_slam_odom(json.loads(msg)) for msg in stream.publisher.messages]
        assert sample.stamp_ns == 20_000_000_000
        assert sample.position == pytest.approx((0., 0., 0.))
        assert not stream.pending_visual
    finally:
        stream.close()


@pytest.mark.parametrize('leading', ['visual', 'selected_motion', 'automatic_motion'])
def test_visual_backlog_uses_the_newest_usable_capture_for_replay_floor(sessions, monkeypatch, leading):
    _, now, _ = sessions
    tick = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: tick[0])
    calibration = dict(frame_id='body', external_candidates=['/external'])
    if leading != 'automatic_motion':
        calibration['external_topic'] = '/external'
    stream = rgbd_external_input.ExternalOdometryInput('/fused/state/odom', calibration, learning=False)
    try:
        now[0] = 9_000_000_000
        stream.visual(now[0], 'old_native', dict(position=[100., 0., 0.], quaternion=[0., 0., 0., 1.]))
        tick[0] = 11.
        now[0] = 20_000_000_000
        if leading == 'visual':
            stream.visual(now[0], 'new_native', dict(position=[0., 0., 0.], quaternion=[0., 0., 0., 1.]))
        else:
            for at in (19., 19.1):
                now[0] = 1_000_000_000 + round(at*1e9)
                stream._receive('/external', NS(data=json.dumps(packet(at, at))))
        stream._apply_ready(stream._take_ready())
        sample, = [decode_slam_odom(json.loads(msg)) for msg in stream.publisher.messages]
        assert sample.stamp_ns == (20_000_000_000 if leading == 'visual' else 20_100_000_000)
        assert sample.position[0] == pytest.approx(0. if leading == 'visual' else .1)
        assert stream.dropped == 1
    finally:
        stream.close()


@pytest.mark.parametrize('unusable', ['invalid_pose', 'missing_mount'])
def test_unusable_visual_cannot_shorten_queued_replay_history(sessions, monkeypatch, unusable):
    _, now, _ = sessions
    tick = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: tick[0])
    calibration = dict(frame_id='body', external_topic='/external', external_candidates=['/external'])
    if unusable == 'missing_mount':
        calibration['body_mount'] = dict(topic='/mount')
    stream = rgbd_external_input.ExternalOdometryInput('/fused/state/odom', calibration, learning=False)
    try:
        now[0] = 9_000_000_000
        if unusable == 'missing_mount':
            stream._receive_mount(NS(data=json.dumps(dict(stamp_ns=now[0], matrix=np.eye(4).tolist()))))
        stream.visual(now[0], 'native', dict(position=[0., 0., 0.], quaternion=[0., 0., 0., 1.]))
        now[0] = 20_000_000_000
        tick[0] = 11.
        stream.visual(now[0], 'native', dict(position=[1., 0., 0.],
            quaternion=[0., 0., 0., 0.] if unusable == 'invalid_pose' else [0., 0., 0., 1.]))
        stream._apply_ready(stream._take_ready())
        assert not stream.publisher.messages
        assert list(stream.fuser.raw_vision) == [9_000_000_000]
        assert stream.fuser.current.stamp == 9_000_000_000
    finally:
        stream.close()


@pytest.mark.parametrize('overflow', [False, True])
def test_fusion_backlog_preserves_external_pose_reset(sessions, monkeypatch, overflow):
    _, now, _ = sessions
    now[0] = 1_510_000_000
    timing = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: timing[0])
    monkeypatch.setattr(rgbd_external_input, '_MAX_PENDING_EVENTS', 2)
    stream = fusion_input()
    source = stream.node.subscriptions[0]
    try:
        for t, x in ((0., 10.), (.1, 10.1)):
            source.callback(NS(data=json.dumps(packet(t, x))))
        stream._apply_ready(stream._take_ready())
        source.callback(NS(data=json.dumps(packet(.2, -90., reset=True))))
        timing[0] = 0.3
        if overflow:
            source.callback(NS(data=json.dumps(packet(.3, -89.9))))
        source.callback(NS(data=json.dumps(packet(.5, -89.7))))
        now[0] = 1_510_000_000
        stream._apply_ready(stream._take_ready())
        assert json.loads(stream.publisher.messages[-1])['pose']['position'][0] == pytest.approx(.4)
    finally:
        stream.close()


@pytest.mark.parametrize('overflow', [False, True])
def test_fusion_backlog_does_not_integrate_a_dropped_twist_interval(sessions, monkeypatch, overflow):
    _, now, _ = sessions
    now[0] = 1_510_000_000
    timing = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: timing[0])
    monkeypatch.setattr(rgbd_external_input, '_MAX_PENDING_EVENTS', 2)
    stream = fusion_input()
    source = stream.node.subscriptions[0]

    def send(t, x):
        source.callback(NS(data=json.dumps(packet(t, twist=[x, 0., 0., 0., 0., 0.]))))

    try:
        send(0., 1.)
        send(.1, 1.)
        stream._apply_ready(stream._take_ready())
        send(.2, 0.)
        timing[0] = 0.3
        if overflow:
            send(.3, 0.)
        send(.5, 0.)
        now[0] = 1_510_000_000
        stream._apply_ready(stream._take_ready())
        expected = .1 if overflow else .2
        assert json.loads(stream.publisher.messages[-1])['pose']['position'][0] == pytest.approx(expected)
    finally:
        stream.close()


def test_fusion_does_not_bridge_overwritten_reset_with_out_of_order_pose(sessions, monkeypatch):
    _, now, _ = sessions
    now[0] = 1_610_000_000
    monkeypatch.setattr(rgbd_external_input, '_MAX_PENDING_EVENTS', 2)
    stream = fusion_input()
    source = stream.node.subscriptions[0]

    def send(t, x, reset=False):
        source.callback(NS(data=json.dumps(packet(t, x, reset=reset))))

    try:
        send(0., 100.)
        send(.1, 100.1)
        stream._apply_ready(stream._take_ready())
        send(.2, -90., reset=True)
        send(.45, 7., reset=True)
        send(.3, -89.9)
        send(.5, 7.1)
        now[0] = 1_510_000_000
        stream._apply_ready(stream._take_ready())
        assert json.loads(stream.publisher.messages[-1])['pose']['position'][0] == pytest.approx(.2)
        send(.35, -89.8)
        now[0] = 1_610_000_000
        send(.6, 7.2)
        stream._apply_ready(stream._take_ready())
        assert json.loads(stream.publisher.messages[-1])['pose']['position'][0] == pytest.approx(.3)
    finally:
        stream.close()


def test_visual_loss_does_not_change_public_fusion_status_or_segment(sessions, monkeypatch):
    _, wall_clock, _ = sessions
    wall_clock[0] = 1_610_000_000
    executor = _FakeExecutor()
    card = RgbdOdometryPlugin({}, executor)
    camera = declarations()
    camera['/rgb']['vendor']['body_from_camera'] = np.eye(4).tolist()
    card.dispatch('rgbd_odometry', dict(action='start', camera_info=camera,
                  input_topics=['/rgb', '/depth', '/external'],
                  input_bindings={'/external': 'state/odom'}))
    session = card.instances['default'][0]
    stream = card.external_streams['default']
    source = next(sub for sub in stream.node.subscriptions if sub.topic == '/external')
    now = [time.monotonic()]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    try:
        for stamp, position in ((0., 10.), (.2, 10.2)):
            source.callback(NS(data=json.dumps(packet(stamp, position))))
            stream._apply(stream._take_ready()[0])
        first = card.dispatch('rgbd_odometry', dict(action='info'))
        assert first['status'] == 'tracking'
        segment = first['segment_id']
        assert stream.node not in executor.nodes
        session.gate.fault('native visual tracking lost', 'visual')
        source.callback(NS(data=json.dumps(packet(.4, 10.4))))
        stream._apply(stream._take_ready()[0])
        fused = card.dispatch('rgbd_odometry', dict(action='info'))
        assert fused['status'] == 'tracking' and fused['visual_status'] == 'lost'
        assert fused['segment_id'] == segment and fused['visual_segment_id'] == session.segment
        assert fused['last_measurement_ns'] == 1_400_000_000

        session.process.returncode = 0
        images(session, time.time_ns())
        card._recover()
        now[0] += .9
        card._recover()
        replacement = card.instances['default'][0]
        assert replacement is not session and replacement.external_stream is stream
        replacement.process.returncode = 0
        source.callback(NS(data=json.dumps(packet(.6, 10.6))))
        stream._apply(stream._take_ready()[0])
        resumed = card.dispatch('rgbd_odometry', dict(action='info'))
        assert resumed['status'] == 'tracking' and resumed['segment_id'] == segment
        assert resumed['visual_segment_id'] == replacement.segment
        assert resumed['last_measurement_ns'] == 1_600_000_000
        now[0] += 2.
        expired = card.dispatch('rgbd_odometry', dict(action='info'))
        assert expired['status'] == 'lost' and expired['segment_id'] == segment
    finally:
        session.process.returncode = 0
        card.shutdown()


@pytest.mark.parametrize('with_imu', [False, True])
def test_registered_card_publishes_external_body_motion_at_new_stamps(sessions, monkeypatch, with_imu):
    _, wall_clock, _ = sessions
    wall_clock[0] = 1_760_000_000
    if with_imu:
        assisted_runtime(monkeypatch)
    camera = declarations()
    camera['/rgb']['vendor']['body_from_camera'] = pose_at(1).tolist()
    card = RgbdOdometryPlugin({}, _FakeExecutor())
    imu = ['/sensor'] if with_imu else []
    result = card.dispatch('rgbd_odometry', dict(action='start', camera_info=camera,
                           input_topics=['/rgb', '/depth', '/external', *imu],
                           input_bindings={'/external': 'state/odom', '/sensor': 'sensor/imu'}))
    assert result['state'] == 'running', result
    session = card.instances['default'][0]
    stream = card.external_streams['default']
    try:
        assert result['config']['imu_assisted'] is with_imu
        assert result['topic_in'][-1]['format'] == 'state/odom'
        stream._apply(('visual', 1_000_000_000, 'old', dict(
            position=[11., 0., 0.], quaternion=[0., 0., 0., 1.])))
        source = next(sub for sub in stream.node.subscriptions if sub.topic == '/external')
        for at, position in ((0., 100.), (.25, 100.25), (.5, 100.5)):
            source.callback(NS(data=json.dumps(packet(at, position))))
            stream._apply(stream._take_ready()[0])
        body = json.loads(stream.publisher.messages[-1])
        assert body['pose']['position'][0] == pytest.approx(10.5)
        assert body['pose']['child_frame_id'] == 'body'
        assert body['vendor']['motus_slam']['extrinsic']['matrix'][0][3] == 1.
        segment = body['vendor']['motus_slam']['segment_id']
        stream._apply(('visual', 1_500_000_000, 'new', dict(position=[-30., 0., 0.],
                                                          quaternion=[0., 0., 0., 1.])))
        source.callback(NS(data=json.dumps(packet(.75, 100.75))))
        stream._apply(stream._take_ready()[0])
        continued = json.loads(stream.publisher.messages[-1])
        assert continued['vendor']['motus_slam']['segment_id'] == segment
        assert continued['pose']['position'][0] == pytest.approx(10.75)
    finally:
        session.process.returncode = 0
        card.shutdown()


def test_dynamic_camera_transform_is_interpolated_in_capture_time():
    mounts = CaptureMounts(dict(topic='/mount'), 'camera', 'ignored')
    mounts.observe(dict(stamp_ns=100, matrix=pose_at(1).tolist()), 100)
    mounts.observe(dict(stamp_ns=200, matrix=pose_at(3).tolist()), 200)
    np.testing.assert_allclose(mounts.matrix_at(150), pose_at(2))
    assert mounts.matrix_at(50) is None


def test_external_pose_forwards_measured_camera_mount_at_its_own_stamp(sessions):
    _, wall_clock, _ = sessions
    wall_clock[0] = 1_410_000_000
    camera = declarations()
    camera['/rgb']['vendor']['body_mount'] = dict(topic='/mount')
    card = RgbdOdometryPlugin({}, _FakeExecutor())
    card.dispatch('rgbd_odometry', dict(action='start', camera_info=camera,
                  input_topics=['/rgb', '/depth', '/external'],
                  input_bindings={'/external': 'state/odom'}))
    session = card.instances['default'][0]
    stream = card.external_streams['default']
    source = next(sub for sub in stream.node.subscriptions if sub.topic == '/external')
    try:
        capture = 1_100_000_000
        stream._apply(('mount', dict(stamp_ns=capture, matrix=pose_at(1).tolist()), capture))
        for stamp, position in ((0., 10.), (.2, 10.2)):
            source.callback(NS(data=json.dumps(packet(stamp, position))))
            stream._apply(stream._take_ready()[0])
        first = json.loads(stream.publisher.messages[-1])
        output = first['vendor']
        assert output['motus_slam']['stamp_ns'] == 1_200_000_000
        evidence = output['camera_mount']['packet']
        assert evidence['stamp_ns'] == capture
        assert evidence['matrix'][0][3] == 1.
        assert evidence['parent_frame'] == 'body' and evidence['child_frame'] == 'camera_optical'
        slam = slam_stream(cloud_frame='camera_optical', pose_capture_mount=True)
        slam.odom(first, now=1.2)
        slam.cloud(1_250_000_000, 'camera_optical', [[1., 0., 0.]], now=1.25)
        assert not slam.accepted
        capture = 1_300_000_000
        stream._apply(('mount', dict(stamp_ns=capture, matrix=pose_at(2).tolist()), capture))
        source.callback(NS(data=json.dumps(packet(.4, 10.4))))
        stream._apply(stream._take_ready()[0])
        slam.odom(json.loads(stream.publisher.messages[-1]), now=1.4)
        frame, = slam.accepted
        assert frame.cloud_stamp_ns == 1_250_000_000
        assert frame.child_from_cloud[0, 3] == pytest.approx(1.75)
    finally:
        session.process.returncode = 0
        card.shutdown()


def test_external_pose_publishes_while_parameter_solve_is_pending(sessions, monkeypatch):
    _, wall_clock, _ = sessions
    wall_clock[0] = 2_260_000_000
    solving, release, entered, published = (Event() for _ in range(4))
    original_solve = ExternalMotionLearner._solve

    def slow_solve(learner):
        solving.set()
        release.wait(2.)
        return original_solve(learner)

    monkeypatch.setattr(ExternalMotionLearner, '_solve', slow_solve)
    # Both completed solves exceed the historical 50 ms wall-time budget.
    from plugins import external_motion_learning
    elapsed = count(0, 100_000_000)
    monkeypatch.setattr(external_motion_learning, 'perf_counter_ns', lambda: next(elapsed))
    card = RgbdOdometryPlugin({}, _FakeExecutor())
    camera = declarations()
    camera['/rgb']['vendor']['body_from_camera'] = np.eye(4).tolist()
    result = card.dispatch('rgbd_odometry', dict(action='start', camera_info=camera,
                           input_topics=['/rgb', '/depth', '/external'],
                           input_bindings={'/external': 'state/odom'}))
    assert result['state'] == 'running', result
    stream = card.external_streams['default']
    source = next(sub for sub in stream.node.subscriptions if sub.topic == '/external')
    monkeypatch.setattr(threading, 'Thread', Thread)

    def push_motion(t, x):
        source.callback(NS(data=json.dumps(packet(t, x))))
        stream._apply(stream._take_ready()[0])

    def train():
        for step in range(4):
            t = step / 4
            push_motion(t, 4*t)
            stream._apply(('visual', 1_000_000_000+round(t*1e9), 'old',
                           dict(position=[3*t, 0., 0.], quaternion=[0., 0., 0., 1.])))
        entered.set()
        push_motion(1., 4.)
        published.set()

    runner = Thread(target=train)
    runner.start()
    try:
        assert solving.wait(1.)
        assert entered.wait(.25) and published.wait(.25)
        sample = json.loads(stream.publisher.messages[-1])
        assert sample['vendor']['motus_slam']['stamp_ns'] == 2_000_000_000
        assert sample['vendor']['external_fusion']['learning']['effective_after_ns'] is None

        # Changing the raw interval invalidates the result already in flight.
        push_motion(.375, 1.6)
        previous = stream.learning_work[2]
        release.set()
        previous.result(timeout=2.)
        stream._complete_learning()
        assert stream.fuser.current.learner.effective_after_ns is None
        replacement = stream.learning_work[2]
        assert replacement is not previous
        replacement.result(timeout=2.)
        stream._complete_learning()
        push_motion(1.25, 5.)
        sample = json.loads(stream.publisher.messages[-1])
        assert sample['vendor']['external_fusion']['learning']['effective_after_ns'] == 1_750_000_000
    finally:
        release.set()
        runner.join(3.)
        card.instances['default'][0].process.returncode = 0
        card.shutdown()


@pytest.mark.parametrize('age_ns', [400_000_000, 1_600_000_000])
def test_completed_learning_rebuilds_with_fresh_motion(sessions, monkeypatch, age_ns):
    _, now, _ = sessions
    now[0] = 1_300_000_000
    stream = fusion_input()
    rebuilds = []
    try:
        stream._receive('/external', NS(data=json.dumps(packet(0., 0.))))
        stream.visual(1_100_000_000, 'native',
                      dict(position=[0., 0., 0.], quaternion=[0., 0., 0., 1.]))
        stream._receive('/external', NS(data=json.dumps(packet(.2, .2))))
        stream._apply_ready(stream._take_ready())
        completed = NS(result=lambda: None, done=lambda: True)
        key = (1_100_000_000,)
        result = object()
        stream.learning_work = (key, result, completed)

        rebuild = stream.fuser._rebuild
        def record_rebuild(stamp):
            rebuilds.append(stamp)
            rebuild(stamp)
        monkeypatch.setattr(stream.fuser, '_rebuild', record_rebuild)
        now[0] = key[0] + age_ns
        newest = now[0] - 10_000_000
        for stamp in (newest - 50_000_000, newest):
            stream._receive('/external', NS(data=json.dumps(packet((stamp-1e9)/1e9, .2))))
        stream._apply_ready(stream._take_ready())
        assert stream.learning_work is None
        assert stream.learning_results[key] is result
        expected_start = key[0] if age_ns < 1_500_000_000 else 1_200_000_001
        assert rebuilds == [expected_start]
        assert stream.info()['stamp_ns'] == newest
        assert stream.info()['status'] == 'tracking'
    finally:
        stream.close()


def test_untyped_core_wire_classifies_external_odometry_from_payload(sessions, monkeypatch):
    _, wall_clock, _ = sessions
    wall_clock[0] = 1_260_000_000
    assisted_runtime(monkeypatch)
    card = RgbdOdometryPlugin({}, _FakeExecutor())
    try:
        result = card.dispatch('rgbd_odometry', dict(action='start', camera_info=declarations(),
                               input_topics=['/rgb', '/depth', '/arbitrary-motion']))
        assert result['state'] == 'running', result
        stream = card.external_streams['default']
        source = stream.node.subscriptions[0]
        assert not stream.active
        source.callback(NS(data=json.dumps(dict(schema='motus.imu/1'))))
        assert stream.events.empty()
        for t, x in ((0., 20.), (.25, 20.25)):
            source.callback(NS(data=json.dumps(packet(t, x))))
            stream._apply(stream._take_ready()[0])
            if t == 0.:
                assert not stream.active and not stream.publisher.messages
        assert stream.active and stream.selected == '/arbitrary-motion'
        assert json.loads(stream.publisher.messages[-1])['pose']['position'][0] == pytest.approx(.25)
    finally:
        if 'default' in card.instances:
            card.instances['default'][0].process.returncode = 0
        card.shutdown()


@pytest.mark.parametrize('boundary', ['reset', 'full_twist', 'other_origin'])
@pytest.mark.parametrize('delay', ['before_selection', 'after_selection'])
def test_candidate_respects_known_boundary_across_delayed_pose(sessions, boundary, delay):
    _, now, _ = sessions
    now[0] = 2_000_000_000
    stream = rgbd_external_input.ExternalOdometryInput('/fused/state/odom', dict(
        frame_id='body', external_candidates=['/candidate']), learning=False)

    def send(item):
        stream._apply(('motion', '/candidate', *decode_motion(item, now[0])))

    barrier = {'reset': packet(.8, reset=True), 'full_twist': packet(.8, twist=[0.]*6),
               'other_origin': packet(.8, 400., frame='old_world')}[boundary]
    try:
        send(barrier)
        send(packet(.9, 51.))
        if delay == 'before_selection':
            send(packet(.7, 1.))
        assert stream.selected is None
        send(packet(1., 51.1))
        assert stream.selected == '/candidate'
        if delay == 'after_selection':
            send(packet(.7, 1.))
        assert stream.fuser.current.transform[0, 3] == pytest.approx(.1)
    finally:
        stream.close()


def test_late_visual_backward_reversal_rejected_while_wheel_slip_allowed(sessions):
    """Late visual replay reversing a fresh forward chassis step is dropped; wheel slip is accepted."""
    _, now, _ = sessions
    now[0] = 1_500_000_000
    stream = fusion_input()
    source = stream.node.subscriptions[0]
    try:
        # Advance chassis forward: 0.0 -> 0.1 -> 0.2 -> 0.3 m and publish up to t=0.3s.
        for t, x in ((0.0, 0.0), (0.1, 0.10), (0.2, 0.20), (0.3, 0.30)):
            source.callback(NS(data=json.dumps(packet(t, x))))
        stream._apply_ready(stream._take_ready())
        assert stream.fuser._output_stamp == 1_300_000_000

        # Seed visual alignment at t=0.0s (first visual in segment).
        assert stream._apply_visual(1_000_000_000, 'vis', dict(
            position=[0.0, 0.0, 0.0], quaternion=[0.0, 0.0, 0.0, 1.0]))
        dropped_before = stream.dropped

        # Late visual at t=0.2s claims robot moved -0.15 m backward while chassis moved +0.20 m forward.
        assert stream._apply_visual(1_200_000_000, 'vis', dict(
            position=[-0.15, 0.0, 0.0], quaternion=[0.0, 0.0, 0.0, 1.0]))
        assert stream.dropped == dropped_before + 1
        assert 1_200_000_000 not in stream.fuser.raw_vision

        # Late visual at t=0.1s representing legitimate wheel slip (visual_disp = 0.0) is accepted.
        assert stream._apply_visual(1_100_000_000, 'vis', dict(
            position=[0.0, 0.0, 0.0], quaternion=[0.0, 0.0, 0.0, 1.0]))
        assert 1_100_000_000 in stream.fuser.raw_vision
    finally:
        stream.close()


def test_status_publisher_throttles_steady_batch_while_emitting_state_transitions(sessions, monkeypatch):
    _, now, _ = sessions
    tick = [10.0]
    monkeypatch.setattr(rgbd_external_input.time, 'monotonic', lambda: tick[0])
    stream = fusion_input()
    try:
        # Multi-checkpoint batch emits every odom pose but only one status message.
        now[0] = 1_250_000_000
        for at in (0., .05, .10, .15, .20):
            stream._receive('/external', NS(data=json.dumps(packet(at, at))))
        stream._apply_ready(stream._take_ready())
        assert len(stream.publisher.messages) == 4
        assert len(stream.status_publisher.messages) == 1

        # Rapid 20 Hz updates inside the 200 ms throttle window still publish odom at 20 Hz
        # without duplicating status JSON payloads.
        for at in (.25, .30):
            tick[0] += .05
            now[0] = 1_000_000_000 + round(at * 1e9) + 20_000_000
            stream._receive('/external', NS(data=json.dumps(packet(at, at))))
            stream._apply_ready(stream._take_ready())
        assert len(stream.publisher.messages) == 6
        assert len(stream.status_publisher.messages) == 1

        # Crossing 200 ms triggers a fresh periodic status message.
        tick[0] += .12
        now[0] = 1_370_000_000
        stream._receive('/external', NS(data=json.dumps(packet(.35, .35))))
        stream._apply_ready(stream._take_ready())
        assert len(stream.status_publisher.messages) == 2

        # A visual_state change publishes immediately even inside the throttle window.
        stream.visual_state = 'lost'
        tick[0] += .05
        now[0] = 1_420_000_000
        stream._receive('/external', NS(data=json.dumps(packet(.40, .40))))
        stream._apply_ready(stream._take_ready())
        assert len(stream.status_publisher.messages) == 3
        assert json.loads(stream.status_publisher.messages[-1])['visual_status'] == 'lost'

        # Recovering from reported_stale emits immediately even inside the throttle window.
        stream.reported_stale = True
        tick[0] += .05
        now[0] = 1_470_000_000
        stream._receive('/external', NS(data=json.dumps(packet(.45, .45))))
        stream._apply_ready(stream._take_ready())
        assert len(stream.status_publisher.messages) == 4
        assert stream.reported_stale is False
    finally:
        stream.close()


def test_burst_exceeding_legacy_64_event_queue_capacity_does_not_drop_events(sessions):
    _, now, _ = sessions
    stream = rgbd_external_input.ExternalOdometryInput('/fused/state/odom', dict(
        frame_id='camera', body_mount=dict(topic='/mount'), external_topic='/external',
        external_candidates=['/external']), learning=False)
    try:
        # 2 seconds of 40 Hz non-static mounts + 20 Hz motion = 120 events in one backlog burst.
        mount_mat = np.eye(4).tolist()
        for idx in range(40):
            stamp = 1_000_000_000 + idx * 50_000_000
            now[0] = stamp + 10_000_000
            for offset in (0, 25_000_000):
                stream._receive_mount(NS(data=json.dumps(dict(
                    stamp_ns=stamp + offset, matrix=mount_mat, mode='dynamic', status='available'))))
            stream._receive('/external', NS(data=json.dumps(packet(idx * .05, idx * .02))))
        assert stream.dropped == 0
        ready = stream._take_ready()
        assert len(ready) == 120
        stream._apply_ready(ready)
        assert stream.dropped == 0
        assert stream.info()['status'] == 'tracking'
    finally:
        stream.close()


def test_20hz_leg_odom_with_5hz_late_visual_stays_fresh_fast_and_zero_drops(sessions, monkeypatch):
    """Throughput regression: 20 Hz leg_odom + 40 Hz mounts + 5 Hz visual (0.9 s late + 2 s gap)."""
    _, now, _ = sessions
    tick = [100.0]
    monkeypatch.setattr(rgbd_external_input.time, 'monotonic', lambda: tick[0])
    stream = rgbd_external_input.ExternalOdometryInput('/fused/state/odom', dict(
        frame_id='camera', body_mount=dict(topic='/mount', parent_frame='body'),
        external_topic='/external', external_candidates=['/external']), learning=True)
    # Restore real Thread for the asynchronous learning executor after stubbed ROS setup.
    monkeypatch.setattr(threading, 'Thread', Thread)

    mount_mat = np.eye(4).tolist()
    x = y = yaw = 0.0
    dt = 0.05
    pending_visuals = []
    batch_ms = []
    t_wall_start = time.perf_counter()
    try:
        for idx in range(240):  # 12 seconds at 20 Hz
            t_s = idx * dt
            stamp = 10_000_000_000 + round(t_s * 1e9)
            now[0] = stamp + 20_000_000  # 20 ms measurement age
            tick[0] = 100.0 + t_s
            vx = 0.35 + 0.15 * np.sin(t_s * 0.7)
            vy = 0.05 * np.cos(t_s * 0.5)
            wz = 0.25 * np.sin(t_s * 0.4)
            x += float(vx * np.cos(yaw) - vy * np.sin(yaw)) * dt
            y += float(vx * np.sin(yaw) + vy * np.cos(yaw)) * dt
            yaw += float(wz) * dt

            for m_off in (0, 25_000_000):
                stream._receive_mount(NS(data=json.dumps(dict(
                    stamp_ns=stamp + m_off, matrix=mount_mat, mode='static',
                    status='available', epoch='bumi'))))

            item = attitude_packet(t_s + 9.0, x, yaw, wz)
            item['pose']['position'] = [x, y, 0.0]
            item['pose']['process_covariance'] = (np.eye(6) * (0.01 * (t_s + 1.0))).ravel().tolist()
            item['twist'] = [float(vx), float(vy), 0.0, 0.0, 0.0, float(wz)]
            stream._receive('/external', NS(data=json.dumps(item)))

            # 5 Hz asynchronous visual poses arriving 0.9 s late, with a 2 s dropout at t=[4, 6]s.
            if idx % 4 == 0 and not (4.0 <= t_s <= 6.0):
                vstamp = stamp + 17_000_000
                vpose = dict(position=[x * 1.25, y * 1.1, 0.0],
                             quaternion=[0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))])
                pending_visuals.append((now[0] + 900_000_000, vstamp, vpose))

            while pending_visuals and pending_visuals[0][0] <= now[0]:
                _, vstamp, vpose = pending_visuals.pop(0)
                stream.visual(vstamp, 'native', vpose)

            if stream.learning_work is not None and stream.learning_work[2].done():
                pass
            elif stream.learning_work is not None and idx % 4 == 0:
                stream.learning_work[2].result(timeout=5.0)

            s0 = time.perf_counter_ns()
            stream._apply_ready(stream._take_ready())
            batch_ms.append((time.perf_counter_ns() - s0) / 1e6)

            if idx >= 1:
                info = stream.info()
                assert info['status'] == 'tracking', f'stale at step {idx}: {info}'

        if stream.learning_work is not None:
            stream.learning_work[2].result(timeout=5.0)
            stream._apply_ready([])

        total_s = time.perf_counter() - t_wall_start
        samples = [json.loads(msg) for msg in stream.publisher.messages]
        stamps = [s['vendor']['motus_slam']['stamp_ns'] for s in samples]
        assert len(samples) == 239  # full 20 Hz output (all intervals after first pose)
        assert all(a < b for a, b in zip(stamps, stamps[1:]))
        assert stream.dropped == 0
        assert stream.last_error is None
        # Status topic is throttled (~5 Hz) rather than duplicating every 20 Hz odom message.
        assert 40 <= len(stream.status_publisher.messages) <= 75
        learning = stream.info()['learning']
        assert learning['rank'] > 0
        assert learning['effective_after_ns'] is not None
        assert learning['solve_ms'] < 250.0
        assert np.percentile(batch_ms, 95) < 150.0
        assert total_s < 15.0
    finally:
        stream.close()
