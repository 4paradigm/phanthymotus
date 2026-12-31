"""Optional RGB must never hold up an admitted scan or restart its map."""
import json
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_pointcloud_slam_ros import NativeProcess, cloud, settings, published, send
from vision_stubs import _wait_until


@pytest.fixture
def rgb_node(tmp_path, monkeypatch):
    import plugins.pointcloud_slam_ros as ros
    monkeypatch.setattr(ros, 'RtabmapProcess', NativeProcess)
    NativeProcess.instances = []
    n = ros.RtabmapNode('/o', '/c', settings(rgb_input={'topic': '/rgb', 'camera_info': {}}),
                        session_dir=tmp_path / 'session')
    n._receipt_clock = lambda: 1.
    n._measurement_clock_ns = lambda: 1_000_000_000
    n.start()
    yield n
    n.close()
    n.destroy_node()


def test_bad_rgb_metadata_still_maps_every_scan_in_one_native_process(rgb_node):
    n = rgb_node
    for stamp in (1000, 1100, 1200):
        n._measurement_clock_ns = lambda s=stamp: s * 1_000_000
        send(n, stamp)
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == (stamp - 1000)//100 + 1)
    envelopes = published(n, '/sensor_data')
    assert len(envelopes) == 1
    assert len(envelopes[0].raw_messages) == 3
    assert len(NativeProcess.instances) == 1
    assert n.status()['segments'] == 1
    assert n.status()['loop_closure_mode'] == 'pointcloud'
    assert n.status()['rgb_input']['state'] == 'fallback'
    for msg in envelopes[0].raw_messages:
        assert msg.laser_scan.data
        assert not msg.left.data and not msg.right.data
        assert msg.left_camera_info == [] and msg.local_transform == []
        assert msg.laser_scan_format == 5
        rotation = msg.imu_local_transform.rotation
        assert (rotation.x, rotation.y, rotation.z, rotation.w) == (0., 0., 0., 0.)
        assert [f.name for f in msg.laser_scan.fields] == ['x', 'y', 'z']
        assert msg.header.stamp == msg.laser_scan.header.stamp


def test_fallback_does_not_bypass_required_odometry_loss(rgb_node):
    n = rgb_node
    from test_pointcloud_slam_stream import odom
    missing = odom(1000, status='lost'); missing['pose'] = None
    n._odom(NS(data=json.dumps(missing)))
    n._cloud(cloud())
    assert not _wait_until(lambda: n.status()['forwarded_clouds'], timeout=.1)
    assert not published(n, '/sensor_data')


def test_rotation_prior_requires_a_capture_bracket_in_the_declared_base(tmp_path, monkeypatch):
    import struct
    import zlib
    import plugins.pointcloud_slam_ros as ros
    from test_pointcloud_slam_stream import chassis

    monkeypatch.setattr(ros, 'RtabmapProcess', NativeProcess)
    profile = dict(topic='/gyro', child_frame_id='body', gyro_frame_id='imu',
                   child_from_gyro=[[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    n = ros.RtabmapNode('/o', '/c', settings(imu_rotation_hint=profile), session_dir=tmp_path)
    n._receipt_clock = lambda: 1.
    try:
        callback = next(s.callback for s in n.subscriptions if s.topic == '/gyro')
        def imu(ms, time_basis='source_capture'):
            callback(NS(data=json.dumps(dict(schema='motus.imu/1', time_basis=time_basis,
                stamp_ns=ms*10**6, gyro_frame_id='imu', angular_velocity=[1., 0., 0.]))))

        n.start()
        imu(990)
        imu(1010)
        imu(1220)  # Publication lag can put a later gyro gap (>200 ms) before this cloud.
        for index, stamp in enumerate((1000, 1020, 1040), start=1):
            n._measurement_clock_ns = lambda s=stamp: s*10**6
            if stamp == 1040:
                imu(1030, 'receipt_estimated')
                imu(1050)
            n._odom(NS(data=json.dumps(chassis(stamp))))
            n._cloud(cloud(stamp*10**6))
            assert _wait_until(lambda: n.status()['forwarded_clouds'] == index)
        envelopes = published(n, '/sensor_data')[0].raw_messages
        payloads = [zlib.decompress(bytes(msg.user_data)[:-12]) for msg in envelopes]
        assert payloads[0][48:56] == b'MOTUSCH1'
        tag, generation, x, y, z, w = struct.unpack('<8sQ4d', payloads[0][:48])
        assert tag == b'MOTUSRH1' and generation > 0
        np.testing.assert_allclose([x, y, z, w], [0., np.sin(.005), 0., np.cos(.005)])
        assert all(len(payload) == 40 and payload[:8] == b'MOTUSCH1' for payload in payloads[1:])
        assert all(msg.imu_local_transform.rotation.w == 0. for msg in envelopes)
    finally:
        n.close()
        n.destroy_node()


def test_native_envelope_marks_only_continuous_measured_chassis_poses(rgb_node):
    import struct
    import zlib
    from test_pointcloud_slam_stream import chassis, odom

    n = rgb_node
    samples = [chassis(1000), chassis(1100, .02), odom(1200, .03)]
    for index, sample in enumerate(samples, start=1):
        ns = sample['stamp_ms'] * 1_000_000
        n._measurement_clock_ns = lambda t=ns: t
        n._odom(NS(data=json.dumps(sample)))
        n._cloud(cloud(ns))
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == index)

    first, second, other = published(n, '/sensor_data')[0].raw_messages
    for message in (first, second):
        wire = bytes(message.user_data)
        assert struct.unpack('<iii', wire[-12:]) == (1, 40, 0)
        assert zlib.decompress(wire[:-12]).startswith(b'MOTUSCH1')
    assert bytes(first.user_data) == bytes(second.user_data)
    assert not getattr(other, 'user_data', None)


def test_native_envelope_carries_only_witnessed_measured_visual_runs(rgb_node):
    from dataclasses import replace
    import zlib
    from plugins.spatial_input import InputAdapterRegistry
    from test_pointcloud_slam_stream import measured_rgbd

    n = rgb_node
    registry = InputAdapterRegistry()
    n._input_registry = registry
    n.stream.ingress_clock_id = registry.clock_id

    def send(ms, x, segment='a', witness=True):
        sample, parent = measured_rgbd(ms, x, segment, registry.clock_id)
        msg = NS(data=json.dumps(sample))
        if witness:
            context = registry.register_derived('/o', msg, parent, 'rgbd_odometry')
        else:
            # Metadata can claim the expected lineage without a local publication.
            context = replace(parent, observation_id='copied', parent_observation_ids=(parent.observation_id,),
                              transformations=parent.transformations+('rgbd_odometry',))
        stamp = parent.observation_stamp_ns
        n._measurement_clock_ns = lambda: stamp
        n._odom(msg, context)
        n._cloud(cloud(stamp))

    samples = [(1000, 0.), (1900, .08), (2000, .09, 'reset'), (2100, .10, 'reset', False)]
    for count, values in enumerate(samples, 1):
        send(*values)
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == count)

    n._cloud(cloud(1_900_000_000))  # A delayed cloud cannot carry the retired token.
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 5)
    first, next_pose, reset, unwitnessed, delayed = published(n, '/sensor_data')[0].raw_messages
    old_run = zlib.decompress(bytes(first.user_data)[:-12])
    assert old_run.startswith(b'MOTUSOD1')
    assert zlib.decompress(bytes(next_pose.user_data)[:-12]) == old_run
    assert zlib.decompress(bytes(reset.user_data)[:-12]) != old_run
    assert not getattr(unwitnessed, 'user_data', None)
    assert not getattr(delayed, 'user_data', None)


def test_native_envelope_carries_driver_visual_origin_without_a_continuity_claim(rgb_node):
    import zlib
    from test_pointcloud_slam_stream import odom

    n = rgb_node
    for index, (ms, segment) in enumerate(((1000, 'first'), (1100, 'first'), (1200, 'new')), 1):
        stamp = ms * 1_000_000
        sample = odom(ms, .01*index, segment)
        sample['pose']['frame_id'] = segment+'_odom'
        sample['pose']['child_frame_id'] = segment+'_base'
        sample['vendor'] = dict(source='rtabmap_rgbd_odometry', status='tracking', segment_id=segment,
            pose_reference='body', motus_slam=dict(status='tracking', segment_id=segment, stamp_ns=stamp,
                extrinsic=dict(mode='static', parent_frame=segment+'_base', child_frame='camera',
                               matrix=np.eye(4).tolist())))
        n._measurement_clock_ns = lambda t=stamp: t
        n._odom(NS(data=json.dumps(sample)))
        n._cloud(cloud(stamp))
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == index)

    first, second, restarted = published(n, '/sensor_data')[0].raw_messages
    origins = [zlib.decompress(bytes(getattr(msg, 'user_data', b''))[:-12])
               if getattr(msg, 'user_data', None) else b'' for msg in (first, second, restarted)]
    assert all(origin.startswith(b'MOTUSOR1') and len(origin) == 24 for origin in origins)
    assert origins[0] == origins[1] != origins[2]


def rgb_camera():
    return {'schema': 'motus.camera/1', 'topic': '/rgb', 'format': 'image/jpeg',
            'width': 4, 'height': 4, 'K': [1, 0, 1, 0, 1, 1, 0, 0, 1],
            'D': [0.]*5, 'distortion_model': 'pinhole',
            'vendor': {'frame_id': 'camera', 'clock_id': 'clock',
                       'registration': 'registered_rectified',
                       'timestamp_semantics': 'source_capture_mapped'}}


@pytest.fixture
def calibrated_node(tmp_path, monkeypatch, request):
    import plugins.pointcloud_slam_ros as ros
    monkeypatch.setattr(ros, 'RtabmapProcess', NativeProcess)
    NativeProcess.instances = []
    n = ros.RtabmapNode(getattr(request, 'param', '/o'), '/c', settings(rgb_input={'topic': '/rgb', 'camera_info': rgb_camera()}),
                        session_dir=tmp_path / 'session')
    n._receipt_clock = lambda: 1.
    n._measurement_clock_ns = lambda: 1_000_000_000
    # Isolate the external JPEG codec; the actual decoder queue, joins, native
    # envelope construction and fallback/recovery all run normally.
    n._rgb._decode_jpeg = lambda data: np.ones((4, 4, 3), np.uint8) if data == b'good' else None
    n.start()
    yield n
    n.close()
    n.destroy_node()


def image(n, ms, data=b'good'):
    from sensor_msgs.msg import CompressedImage
    msg = CompressedImage()
    msg.data, msg.format = data, 'jpeg'
    msg.header = NS(stamp=NS(sec=ms//1000, nanosec=ms%1000*1_000_000), frame_id='camera')
    n._rgb_image(msg)
    return msg


@pytest.mark.parametrize("silent_odom", [False, True])
def test_visual_depth_keeps_the_measured_grid_after_preview_decimation(calibrated_node, silent_odom):
    from plugins.camera_geometry import CameraModel
    from plugins.spatial_input import InputAdapterRegistry, _identity
    from plugins.spatial_time import FrameContext
    from test_pointcloud_plugin import _FakeImage, _plugin, metric_f32_declaration
    from test_pointcloud_slam_stream import odom

    n = calibrated_node
    w, h = 640, 480
    n._rgb.width, n._rgb.height = w, h
    n._rgb.K = np.array([[600., 0., 319.5], [0., 600., 239.5], [0., 0., 1.]])
    n._rgb.geometry = CameraModel(dict(width=w, height=h, K=n._rgb.K))
    n._rgb._decode_jpeg = lambda _: np.zeros((h, w, 3), np.uint8)
    n.stream.max_cloud_points = 20_000
    registry = InputAdapterRegistry()
    n._input_registry = registry
    plugin, executor = _plugin({'metric_cloud': True})
    calibration = dict(metric_f32_declaration(w, h), K=n._rgb.K.ravel().tolist())
    assert plugin.dispatch('pointcloud', dict(action='start', input_topic='/depth',
                          camera_info={'/depth': calibration}))['state'] == 'running'
    producer = executor.nodes[0]
    producer._input_registry = registry
    raw = np.full((h, w), 2., dtype='<f4')
    raw[1, 1] = 0
    depth = _FakeImage(data=raw.tobytes(), encoding='32FC1', width=w, height=h, step=4*w)
    ms = 1500 if silent_odom else 1000
    stamp = ms*1_000_000
    depth.header = NS(stamp=NS(sec=1, nanosec=stamp%10**9), frame_id='camera')
    context = FrameContext('depth1', stamp, 'clock', 'source_capture', stamp, stamp, 'ingress')
    expected = 1
    if silent_odom:
        send(n)
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
        expected = 2
    try:
        producer._emit_depth(depth, context)
        metric = next(p for p in producer.publishers if p.topic.endswith('/pointcloud_metric'))
        scan = metric.raw_messages[0]
        n._measurement_clock_ns = lambda: stamp
        n._receipt_clock = lambda: ms/1000
        if not silent_odom:
            n._odom(NS(data=json.dumps(odom(ms))))
        image(n, ms)
        assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
        n._cloud(scan, registry._derived[_identity(metric.topic, scan)])
        if silent_odom:
            assert n.stream.pending_count == 1
            with registry._lock:
                registry._derived_depth.clear()
            n._receipt_clock = lambda: 2.51
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == expected)
        message = published(n, '/sensor_data')[0].raw_messages[-1]
        assert message.laser_scan.width == 19_200
        assert message.right.encoding == '16UC1' and message.right.step == 2 * w
        measured = np.frombuffer(message.right.data, dtype='<u2').reshape(h, w)
        np.testing.assert_array_equal(measured, np.rint(raw * 1000.).astype('<u2'))
        if silent_odom:
            assert n._pose_loss_seq == 1
            assert n.stream.pending_count == 0
            n._measurement_clock_ns = lambda: 2_500_000_000
            n._cloud(cloud(2_500_000_000))
            assert _wait_until(lambda: n.status()['forwarded_clouds'] == expected + 1)
            assert n.stream.pending_count == 0
    finally:
        producer.stop()
        registry.close()


def test_rgb_error_and_recovery_keep_forwarding_scan_in_same_map(calibrated_node):
    n = calibrated_node
    original = image(n, 1000)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    first = published(n, '/sensor_data')[0].raw_messages[-1]
    assert first.left.data and first.right.data
    assert n.status()['loop_closure_mode'] == 'image'
    assert first.left.header.stamp == original.header.stamp
    assert first.left_camera_info[0].k == rgb_camera()['K']
    assert first.left.width == first.right.width == 4
    assert first.right.encoding == '16UC1' and first.right.step == 8
    assert np.frombuffer(first.right.data, '<u2').max() == 3000

    n._measurement_clock_ns = lambda: 1_100_000_000
    image(n, 1100, b'bad')
    assert _wait_until(lambda: n._rgb.info()['decode_failures'] == 1)
    send(n, 1100)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)
    second = published(n, '/sensor_data')[0].raw_messages[-1]
    assert second.laser_scan.data and not second.left.data
    assert n.status()['loop_closure_mode'] == 'pointcloud'

    n._measurement_clock_ns = lambda: 1_200_000_000
    image(n, 1200)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 2)
    send(n, 1200)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 3)
    assert published(n, '/sensor_data')[0].raw_messages[-1].left.data
    assert n.status()['loop_closure_mode'] == 'image'
    assert len(NativeProcess.instances) == 1
    assert n.status()['segments'] == 1


def test_stalled_rgb_decoder_does_not_block_scan_mapping(calibrated_node):
    n = calibrated_node
    entered, release = threading.Event(), threading.Event()

    def blocked(data):
        entered.set()
        assert release.wait(2)
        return np.ones((4, 4, 3), np.uint8)

    n._rgb._decode_jpeg = blocked
    try:
        image(n, 1000)
        assert entered.wait(1)
        send(n)
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
        assert n.status()['loop_closure_mode'] == 'pointcloud'
        assert not published(n, '/sensor_data')[0].raw_messages[-1].left.data
    finally:
        release.set()


def test_rgb_original_time_and_motion_are_compensated_without_retiming(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n = calibrated_node
    n._measurement_clock_ns = lambda: 1_020_000_000
    source = image(n, 1020)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    n._odom(NS(data=json.dumps(odom(1000, x=0))))
    n._cloud(cloud(1_000_000_000))
    n._odom(NS(data=json.dumps(odom(1040, x=.4))))
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    msg = published(n, '/sensor_data')[0].raw_messages[-1]
    assert msg.left.data
    assert msg.header.stamp.sec == 1 and msg.header.stamp.nanosec == 0
    assert msg.left.header.stamp == source.header.stamp
    assert msg.left.header.stamp.nanosec == 20_000_000
    assert msg.local_transform[0].translation.x == pytest.approx(.2)
    assert source.header.frame_id == 'camera'


def test_rgb_subscription_failure_does_not_block_required_mapping(tmp_path, monkeypatch):
    import plugins.pointcloud_slam_ros as ros
    monkeypatch.setattr(ros, 'RtabmapProcess', NativeProcess)

    class Registry:
        clock_id = 'local-ingress'
        def acquire(self, topic, kind, declaration, callback):
            if topic == '/rgb':
                raise RuntimeError('RGB source unavailable')
            return NS(close=lambda: None)

    n = ros.RtabmapNode('/o', '/c', settings(rgb_input={'topic': '/rgb', 'camera_info': rgb_camera()}),
                        session_dir=tmp_path, input_registry=Registry())
    n._receipt_clock = lambda: 1.
    n._measurement_clock_ns = lambda: 1_000_000_000
    n.start()
    try:
        send(n)
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
        assert n.status()['loop_closure_mode'] == 'pointcloud'
        assert 'unavailable' in n.status()['rgb_input']['reason']
    finally:
        n.close()
        n.destroy_node()


def test_stalled_optional_projection_does_not_block_scan_mapping(calibrated_node, monkeypatch):
    import plugins.pointcloud_slam_rgb as rgb
    n = calibrated_node
    entered, release = threading.Event(), threading.Event()
    original = rgb.project_depth

    def blocked(*args):
        entered.set()
        assert release.wait(2)
        return original(*args)

    monkeypatch.setattr(rgb, 'project_depth', blocked)
    try:
        image(n, 1000)
        assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
        send(n)
        assert entered.wait(1)
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1, timeout=.6)
        assert n.status()['rgb_preparation']['first_map_budget_ms'] == 400
        assert 'exceeded 400 ms' in n.status()['rgb_input']['reason']
        n._measurement_clock_ns = lambda: 1_100_000_000
        send(n, 1100)
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2, timeout=.2)
        assert n.status()['loop_closure_mode'] == 'pointcloud'
        assert len(NativeProcess.instances) == 1
        assert n.status()['rgb_preparation']['timeouts'] >= 1
        assert n.status()['rgb_preparation']['published_images'] == 0
    finally:
        release.set()


def test_rgb_fault_invalidates_an_inflight_image_attachment(calibrated_node, monkeypatch):
    import plugins.pointcloud_slam_rgb as rgb
    from sensor_msgs.msg import CompressedImage
    n = calibrated_node
    entered, release = threading.Event(), threading.Event()
    project = rgb.project_depth

    def paused(*args):
        entered.set()
        assert release.wait(2)
        return project(*args)

    monkeypatch.setattr(rgb, 'project_depth', paused)
    try:
        image(n, 1000)
        assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
        send(n)
        assert entered.wait(1)
        invalid = CompressedImage()
        invalid.header = NS(stamp=NS(sec=1, nanosec=1_000_000), frame_id='wrong-frame')
        invalid.format, invalid.data = 'jpeg', b'bad'
        n._rgb_image(invalid)
        # A decode fault is asynchronous; wait for the actual invalidation.
        assert _wait_until(lambda: n._rgb.info()['decode_failures'] == 1)
        release.set()
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
        assert not published(n, '/sensor_data')[0].raw_messages[-1].left.data
        assert n.status()['loop_closure_mode'] == 'pointcloud'
    finally:
        release.set()


def test_null_external_pose_reaches_existing_native_map_without_a_frozen_pose(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n = calibrated_node
    image(n, 1000)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    lost = odom(1100, status='lost'); lost['pose'] = None
    n._odom(NS(data=json.dumps(lost)))
    image(n, 1100)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 2)
    n._cloud(cloud(1_100_000_000))
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)
    msg = published(n, '/sensor_data')[0].raw_messages[-1]
    assert msg.left.data and msg.right.data
    orientation = published(n, '/odom')[0].raw_messages[-1].pose.pose.orientation
    assert (orientation.x, orientation.y, orientation.z, orientation.w) == (0., 0., 0., 0.)
    assert len(NativeProcess.instances) == 1
    assert n.stream.pending_count == 0


def test_no_pose_and_distinct_capture_times_does_not_invent_motion(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n = calibrated_node
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    lost = odom(1100); lost['pose'] = None
    n._odom(NS(data=json.dumps(lost)))
    image(n, 1110)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    n._cloud(cloud(1_100_000_000))
    assert not _wait_until(lambda: n.status()['forwarded_clouds'] == 2, timeout=.05)
    msg = published(n, '/sensor_data')[0].raw_messages[-1]
    assert not msg.left.data
    assert 'motion' in n.status()['rgb_input']['reason']


def test_pose_less_observations_are_bounded_and_stop_with_capture(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n = calibrated_node
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    lost = odom(1100); lost['pose'] = None
    n._odom(NS(data=json.dumps(lost)))
    for i in range(100):
        n._cloud(cloud(1_100_000_000+i))
    assert n.stream.pending_count == 0
    assert n.status()['runtime_queue'] <= n.stream.max_pending
    n.freeze_capture()
    count = n.status()['forwarded_clouds']
    n._cloud(cloud(2_000_000_000))
    assert n.status()['forwarded_clouds'] == count


def test_native_visual_tracking_status_requires_native_recovery_evidence(calibrated_node):
    n = calibrated_node
    send(n)
    assert _wait_until(lambda: n._active is not None)
    n._native_info(NS(ref_id=1, loop_closure_id=0, proximity_detection_id=1,
        stats_keys=['Motus/RecoveryState/', 'Motus/Relocalizations/', 'Motus/VisualInliers/'],
        stats_values=[3., 1., 47.]), n._active)
    assert n.status()['native_recovery'] == dict(state='visual_tracking', relocalizations=1, visual_inliers=47)
    assert n.status()['native_loop_closures'] == 0
    assert n.status()['native_proximity_detections'] == 1


def test_native_local_visual_reacquisition_reports_old_landmark_inliers(calibrated_node):
    n = calibrated_node
    send(n)
    assert _wait_until(lambda: n._active is not None)
    msg = NS(ref_id=8, loop_closure_id=0, proximity_detection_id=0,
        stats_keys=['Motus/RecoveryState/', 'Motus/Relocalizations/', 'Motus/VisualInliers/',
                    'Motus/VisualReacquiredInliers/'], stats_values=[3., 1., 74., 55.])
    n._native_info(msg, n._active)
    assert n.status()['native_recovery'] == dict(state='visual_tracking', relocalizations=1,
        visual_inliers=74, visual_reacquired_inliers=55)
    msg.stats_values[0] = 1.
    n._native_info(msg, n._active)
    assert 'visual_reacquired_inliers' not in n.status()['native_recovery']


def test_native_relocalization_match_is_separate_from_local_visual_inliers(calibrated_node):
    n=calibrated_node;send(n)
    assert _wait_until(lambda:n._active is not None)
    n._native_info(NS(ref_id=8,loop_closure_id=0,proximity_detection_id=0,
        stats_keys=['Motus/RecoveryState/','Motus/Relocalizations/','Motus/VisualInliers/',
                    'Motus/RecoveryNode/','Motus/RecoveryAnchor/','Motus/RecoveryInliers/'],
        stats_values=[2.,1.,141.,8.,2.,43.]),n._active)
    status=n.status()['native_recovery']
    assert status['relocalization_node']==8 and status['relocalization_anchor']==2
    assert status['relocalization_inliers']==43 and status['visual_inliers']==141
    assert n.status()['native_loop_closures']==0


def test_saved_map_can_receive_pose_less_observations_before_any_new_external_pose(tmp_path, monkeypatch):
    import sqlite3
    import plugins.pointcloud_slam_ros as ros
    class RestoredProcess(NativeProcess):
        def __init__(self, *args, restored=False, **kwargs):
            super().__init__(*args, **kwargs)
            assert restored
        def start(self):
            assert self.database_path.is_file()
            self.started = True
    monkeypatch.setattr(ros, 'RtabmapProcess', RestoredProcess)
    database = tmp_path/'restored.db'
    with sqlite3.connect(database) as db:
        db.execute('CREATE TABLE Node(id INTEGER PRIMARY KEY)'); db.execute('INSERT INTO Node VALUES(42)')
    n = ros.RtabmapNode('/o','/c',settings(rgb_input={'topic':'/rgb','camera_info':rgb_camera()}),
        session_dir=tmp_path,restored_map=dict(database=str(database),segment_id='saved',frame_id='saved_map'))
    n._rgb._decode_jpeg = lambda data: np.ones((4,4,3),np.uint8)
    n._receipt_clock = lambda:1.; n._measurement_clock_ns=lambda:1_000_000_000
    n.start()
    try:
        image(n,1000)
        assert _wait_until(lambda:n._rgb.info()['decoded']==1)
        n._cloud(cloud())
        assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
        assert n.status()['segment_id']=='saved'
        assert published(n,'/sensor_data')[0].raw_messages[-1].left.data
        assert not n.stream._poses
    finally:
        n.close(); n.destroy_node()


@pytest.mark.parametrize('jpeg_first', [True, False], ids=['jpeg-before-cloud', 'jpeg-after-cloud'])
def test_odom_silence_keeps_each_pending_clouds_matching_rgb(calibrated_node, jpeg_first):
    n = calibrated_node
    if jpeg_first:
        image(n, 1000)
        assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)

    for count, ms in enumerate(range(1100, 1700, 100), 1):
        scan = cloud(ms * 1_000_000)
        if not jpeg_first:
            n._cloud(scan)
        image(n, ms)
        assert _wait_until(lambda: n._rgb.info()['decoded'] == count + int(jpeg_first))
        if jpeg_first:
            n._cloud(scan)
        # Once the odometry wait queue fills, each arrival releases its oldest
        # scan. Let the native worker publish it before sending the next input.
        if count > n.stream.max_pending:
            expected = 1 + count - n.stream.max_pending
            assert _wait_until(lambda: n.status()['forwarded_clouds'] == expected)

    messages = published(n, '/sensor_data')[0].raw_messages[1:]
    assert [msg.header.stamp.nanosec for msg in messages] == [100_000_000, 200_000_000, 300_000_000, 400_000_000]
    assert all(msg.left.data and msg.right.data and msg.left.header.stamp == msg.header.stamp
               and msg.right.header.stamp == msg.header.stamp for msg in messages)
    assert n.status()['dropped_runtime_queue'] == 0
    assert n.stream.pending_count == n.stream.max_pending
    assert len(n._rgb_reservations) <= n.stream.max_pending * 3
    n.freeze_capture()
    assert n.stream.pending_count == 0
    assert not n._rgb_reservations and not n._cloud_ingress


def test_missing_native_capability_does_not_register_an_unstarted_segment(calibrated_node, monkeypatch):
    n=calibrated_node
    def unavailable(self): raise RuntimeError('visual recovery runtime unavailable')
    monkeypatch.setattr(NativeProcess,'validate_runtime',unavailable,raising=False)
    send(n)
    assert _wait_until(lambda:n.status()['state']=='error')
    assert n._segments==[]
    with pytest.raises(RuntimeError,match='visual recovery runtime unavailable'):
        n.close()
    n._runtime_error=''  # Fixture can dispose the already stopped gateway.


def test_unlocated_native_result_clears_the_previous_tracking_diagnostic(calibrated_node):
    n=calibrated_node
    send(n)
    assert _wait_until(lambda:n._active is not None)
    keys=['Motus/RecoveryState/','Motus/Relocalizations/','Motus/VisualInliers/']
    n._native_info(NS(ref_id=1,loop_closure_id=0,proximity_detection_id=0,
        stats_keys=keys,stats_values=[3.,1.,47.]),n._active)
    n._native_info(NS(ref_id=0,stats_keys=keys,stats_values=[1.,1.,0.]),n._active)
    assert n.status()['native_recovery']['state']=='searching'
    assert n.status()['native_updates']==1


def test_pose_less_inflight_cloud_waits_for_its_pending_decode(calibrated_node, monkeypatch):
    from test_pointcloud_slam_stream import odom
    n=calibrated_node
    send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    started,release,preparing=threading.Event(),threading.Event(),threading.Event()
    def decode(data):
        started.set()
        assert release.wait(1.)
        return np.ones((4,4,3),np.uint8)
    original=n._rgb_attachment
    def attachment(*args):
        preparing.set()
        return original(*args)
    monkeypatch.setattr(n._rgb,'_decode_jpeg',decode)
    monkeypatch.setattr(n,'_rgb_attachment',attachment)
    lost=odom(1100);lost['pose']=None
    n._odom(NS(data=json.dumps(lost)))
    image(n,1100)
    assert started.wait(1.)
    n._cloud(cloud(1_100_000_000))
    try:
        assert preparing.wait(1.)
        assert not _wait_until(lambda:n.status()['forwarded_clouds']==2,timeout=.003)
    finally:
        release.set()
    assert _wait_until(lambda:n.status()['forwarded_clouds']==2)
    message=published(n,'/sensor_data')[0].raw_messages[-1]
    assert message.left.data and message.right.data
    assert len(NativeProcess.instances)==1


def _local_motion(node):
    from plugins.pointcloud_slam_motion import MotionTimeline
    motion=NS(timeline=MotionTimeline(12),submit=lambda *args:None,close=lambda:None,
              status=lambda:{'state':'estimating'})
    node._motion=motion
    return motion.timeline


def _motion_result(timeline,stamp,x):
    from test_pointcloud_slam_motion import result
    pose,info=result(stamp,x)
    timeline.observe('pose',pose);timeline.observe('info',info)


def _send_witnessed_pose(node, registry, ms, x, segment):
    from test_pointcloud_slam_stream import measured_rgbd

    sample, parent = measured_rgbd(ms, x, segment, registry.clock_id)
    message = NS(data=json.dumps(sample))
    node._odom(message, registry.register_derived(node._odom_topic, message, parent, 'rgbd_odometry'))


def test_rgbd_gateway_uses_a_query_for_a_scan_between_witnessed_origins(calibrated_node):
    import zlib
    from plugins.spatial_input import InputAdapterRegistry

    n = calibrated_node
    registry = InputAdapterRegistry()
    n._input_registry = registry
    n.stream.ingress_clock_id = registry.clock_id

    _send_witnessed_pose(n, registry, 1000, 4., 'before-reset')
    n._cloud(cloud(1_000_000_000))
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    image(n, 1100)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    n._cloud(cloud(1_100_000_000))
    _send_witnessed_pose(n, registry, 1200, 0., 'after-reset')
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)

    root, query = published(n, '/sensor_data')[0].raw_messages
    assert zlib.decompress(bytes(root.user_data)[:-12]).startswith(b'MOTUSOD1')
    assert query.left.data and query.right.data and query.laser_scan.data
    assert not getattr(query, 'user_data', None)
    assert published(n, '/odom')[0].raw_messages[-1].pose.pose.orientation.w == 0.


@pytest.mark.parametrize('has_measured_motion', [False, True])
def test_rgb_projection_across_witnessed_origin_reset_needs_independent_motion(
        calibrated_node, has_measured_motion):
    from plugins.spatial_input import InputAdapterRegistry

    n = calibrated_node
    registry = InputAdapterRegistry()
    n._input_registry = registry
    n.stream.ingress_clock_id = registry.clock_id
    timeline = _local_motion(n)
    if has_measured_motion:
        _motion_result(timeline, 1_100_000_000, 0.)
        _motion_result(timeline, 1_200_000_000, .1)

    _send_witnessed_pose(n, registry, 1000, 0., 'before-reset')
    n._cloud(cloud(1_000_000_000))
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    _send_witnessed_pose(n, registry, 1100, 0., 'before-reset')
    _send_witnessed_pose(n, registry, 1101, .25, 'after-reset')
    image(n, 1101)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    n._cloud(cloud(1_100_000_000))
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)

    native = published(n, '/sensor_data')[0].raw_messages[-1]
    assert native.laser_scan.data
    if has_measured_motion:
        assert native.left.data
        assert native.local_transform[0].translation.x == pytest.approx(.001)
    else:
        assert not native.left.data


def test_pose_less_async_projection_uses_measured_local_motion_without_global_pose(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n=calibrated_node
    send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    timeline=_local_motion(n)
    _motion_result(timeline,1_000_000_000,100.)
    _motion_result(timeline,1_200_000_000,100.2)
    lost=odom(1100);lost['pose']=None
    n._odom(NS(data=json.dumps(lost)))
    image(n,1110)
    assert _wait_until(lambda:n._rgb.info()['decoded']==1)
    n._cloud(cloud(1_100_000_000))
    assert _wait_until(lambda:n.status()['forwarded_clouds']==2)
    msg=published(n,'/sensor_data')[0].raw_messages[-1]
    assert msg.left.data and msg.right.data
    assert msg.left.header.stamp.nanosec==110_000_000
    assert msg.laser_scan.header.stamp.nanosec==100_000_000
    assert msg.local_transform[0].translation.x==pytest.approx(.01)
    assert published(n,'/odom')[0].raw_messages[-1].pose.pose.orientation.w==0.
    assert len(NativeProcess.instances)==1


@pytest.mark.parametrize('calibrated_node', ['/rgbd_odometry/test/state/odom', '/o'], indirect=True)
@pytest.mark.parametrize('chassis', [False, True])
def test_searching_rgb_query_waits_for_next_measured_scan(calibrated_node, chassis):
    from test_pointcloud_slam_stream import odom

    n = calibrated_node
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    if chassis:
        from test_pointcloud_slam_stream import chassis as chassis_sample
        n._odom(NS(data=json.dumps(chassis_sample(1050))))
        n._cloud(cloud(1_050_000_000))
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)
    before = n.status()['forwarded_clouds']
    n._active['native_recovery'] = {'state': 'searching'}
    timeline = _local_motion(n)
    _motion_result(timeline, 1_100_000_000, 0.)
    missing = odom(1100)
    missing['pose'] = None
    n._odom(NS(data=json.dumps(missing)))
    image(n, 1101)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    n._cloud(cloud(1_100_000_000))
    assert _wait_until(lambda: len(n._motion_waiting) == 1)
    # The second 2 Hz scan brackets an image captured just after the first.
    if chassis or n._odom_topic == '/o':
        assert _wait_until(lambda: n.status()['forwarded_clouds'] > before, timeout=1.)
        assert not published(n, '/sensor_data')[0].raw_messages[-1].left.data
        return
    assert not _wait_until(lambda: n.status()['forwarded_clouds'] > before, timeout=.55)
    _motion_result(timeline, 1_600_000_000, .5)
    n._wake.set()
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)
    data = published(n, '/sensor_data')[0].raw_messages[-1]
    assert data.left.header.stamp.nanosec == 101_000_000
    assert data.laser_scan.header.stamp.nanosec == 100_000_000
    assert data.local_transform[0].translation.x == pytest.approx(.001)
    assert published(n, '/odom')[0].raw_messages[-1].pose.pose.orientation.w == 0.


@pytest.mark.parametrize('calibrated_node', ['/rgbd_odometry/test/state/odom'], indirect=True)
@pytest.mark.parametrize('motion_arrives', [True, False])
def test_searching_rgb_decoded_after_cloud_admission_waits_for_measured_motion(calibrated_node, motion_arrives):
    from test_pointcloud_slam_stream import odom

    n = calibrated_node
    n.stream.max_age_s = 1.
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    n._active['native_recovery'] = {'state': 'searching'}
    timeline = _local_motion(n)
    _motion_result(timeline, 1_100_000_000, 0.)
    missing = odom(1100)
    missing['pose'] = None
    n._odom(NS(data=json.dumps(missing)))

    # The gateway worker can only run after the cloud has entered the queue.
    # Release it with a decoded image that was unavailable during admission.
    with n._lock:
        n._cloud(cloud(1_100_000_000))
        assert n._queue and 1_100_000_000 not in n._rgb_reservations
        image(n, 1101)
        assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    assert _wait_until(lambda: len(n._motion_waiting) == 1)
    assert not _wait_until(lambda: n.status()['forwarded_clouds'] > 1, timeout=.55)

    if motion_arrives:
        _motion_result(timeline, 1_600_000_000, .5)
        n._wake.set()
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2, timeout=.8)
    data = published(n, '/sensor_data')[0].raw_messages[-1]
    assert data.laser_scan.header.stamp.nanosec == 100_000_000
    assert published(n, '/odom')[0].raw_messages[-1].pose.pose.orientation.w == 0.
    if motion_arrives:
        assert data.left.header.stamp.nanosec == 101_000_000
        assert data.local_transform[0].translation.x == pytest.approx(.001)
    else:
        assert not data.left.data
        assert 1_100_000_000 not in n._rgb_reservations and not n._motion_waiting


def test_async_lost_observation_waits_boundedly_for_actual_motion_result(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n=calibrated_node
    send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    timeline=_local_motion(n)
    lost=odom(1100);lost['pose']=None
    n._odom(NS(data=json.dumps(lost)))
    image(n,1110)
    assert _wait_until(lambda:n._rgb.info()['decoded']==1)
    n._cloud(cloud(1_100_000_000))
    assert not _wait_until(lambda:n.status()['forwarded_clouds']>1,timeout=.05)
    assert len(n._motion_waiting)==1
    _motion_result(timeline,1_000_000_000,0.)
    _motion_result(timeline,1_200_000_000,.2)
    n._wake.set()
    assert _wait_until(lambda:n.status()['forwarded_clouds']==2)
    assert published(n,'/sensor_data')[0].raw_messages[-1].left.data
    n.freeze_capture()
    assert not n._motion_waiting and not n._rgb_reservations


def test_waiting_async_observation_retains_its_numeric_rgb_mount(calibrated_node, monkeypatch):
    from test_pointcloud_slam_stream import odom
    n=calibrated_node;send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    timeline=_local_motion(n)
    mount=np.eye(4);mount[0,3]=.02
    monkeypatch.setattr(n._rgb,'capture_mount',lambda *args:mount.copy())
    lost=odom(1100);lost['pose']=None;n._odom(NS(data=json.dumps(lost)))
    image(n,1110)
    assert _wait_until(lambda:n._rgb.info()['decoded']==1)
    n._cloud(cloud(1_100_000_000))
    assert _wait_until(lambda:len(n._motion_waiting)==1)
    mount[0,3]=.4
    _motion_result(timeline,1_000_000_000,0.)
    _motion_result(timeline,1_200_000_000,.2)
    n._wake.set()
    assert _wait_until(lambda:n.status()['forwarded_clouds']==2)
    msg=published(n,'/sensor_data')[0].raw_messages[-1]
    assert msg.local_transform[0].translation.x==pytest.approx(.03)


def test_motion_waits_and_mount_snapshots_are_bounded_and_cleared_on_stop(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n=calibrated_node;send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    _local_motion(n)
    lost=odom(1100);lost['pose']=None;n._odom(NS(data=json.dumps(lost)))
    for index,ms in enumerate(range(1100,4100,300),1):
        image(n,ms+10)
        assert _wait_until(lambda:n._rgb.info()['decoded']==index)
        n._cloud(cloud(ms*1_000_000))
    assert _wait_until(lambda:len(n._motion_waiting)>0)
    assert len(n._motion_waiting)<=n.stream.max_pending
    assert len(n._motion_mounts)<=n.stream.max_pending*3
    n.freeze_capture()
    assert not n._motion_waiting and not n._motion_mounts and not n._rgb_reservations


def test_cloud_reaches_local_motion_before_an_external_pose_exists(calibrated_node):
    n=calibrated_node
    observed=[]
    _local_motion(n)
    n._motion.submit=lambda stamp,points,matrix:observed.append((stamp,points,matrix))
    n._cloud(cloud(1_100_000_003))
    assert len(observed)==1 and observed[0][0]==1_100_000_003
    np.testing.assert_array_equal(observed[0][1],[[1.,2.,3.]])
    np.testing.assert_array_equal(observed[0][2],np.eye(4))
    assert not published(n,'/sensor_data')


def test_valid_external_pose_keeps_scan_mapping_when_async_motion_is_unavailable(calibrated_node):
    n=calibrated_node
    _local_motion(n)
    image(n,1010)
    assert _wait_until(lambda:n._rgb.info()['decoded']==1)
    send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    msg=published(n,'/sensor_data')[0].raw_messages[-1]
    assert msg.laser_scan.data and not msg.left.data
    assert not n._motion_waiting
    assert published(n,'/odom')[0].raw_messages[-1].pose.pose.orientation.w==1.


def test_fused_rgb_attachment_uses_the_mount_at_its_own_capture(tmp_path, monkeypatch):
    from plugins import pointcloud_slam_ros as ros
    from test_pointcloud_slam_stream import external_fusion

    monkeypatch.setattr(ros, 'RtabmapProcess', NativeProcess)
    n = ros.RtabmapNode('/o', '/c', settings(extrinsic_mode='dynamic', child_from_cloud=None,
        pose_capture_mount=True, rgb_input={'topic': '/rgb', 'camera_info': rgb_camera()}),
        session_dir=tmp_path/'session')
    try:
        for ms, x, offset in ((1000, 0., .2), (1040, .04, .5)):
            sample = external_fusion(ms, x)
            matrix = np.eye(4); matrix[0, 3] = offset
            sample['vendor']['camera_mount'] = dict(packet=dict(stamp_ns=ms*1_000_000,
                parent_frame='body', child_frame='camera', matrix=matrix.tolist()))
            n.stream.odom(sample, now=ms/1000)
        stamp = 1_000_000_000
        n._rgb_reservations[stamp] = (1_040_000_000, np.ones((4, 4, 3), np.uint8), 0)
        matrix = np.eye(4); matrix[0, 3] = .2
        pose = n.stream._poses[0]
        result = n._rgb_attachment(cloud().header, stamp, pose, matrix, np.array([[0., 0., 20.]]))
        assert result[3].translation.x == pytest.approx(.54)
    finally:
        n.close(); n.destroy_node()


def test_external_recovery_discards_waiting_unlocated_frames(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n=calibrated_node;send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    timeline=_local_motion(n)
    missing=odom(1100);missing['pose']=None
    n._odom(NS(data=json.dumps(missing)))
    image(n,1110)
    assert _wait_until(lambda:n._rgb.info()['decoded']==1)
    n._cloud(cloud(1_100_000_000))
    assert _wait_until(lambda:len(n._motion_waiting)==1)
    send(n,1200)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==2)
    _motion_result(timeline,1_000_000_000,0.)
    _motion_result(timeline,1_200_000_000,.2)
    n._wake.set()
    assert not _wait_until(lambda:n.status()['forwarded_clouds']>2,timeout=.1)
    assert not n._motion_waiting and not n._motion_mounts


def test_lost_pose_retains_a_slow_projection_without_extending_the_wait_budget(calibrated_node,monkeypatch):
    from test_pointcloud_slam_stream import odom
    import plugins.pointcloud_slam_rgb as rgb
    n=calibrated_node;send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    missing=odom(1100);missing['pose']=None
    n._odom(NS(data=json.dumps(missing)))
    image(n,1100)
    assert _wait_until(lambda:n._rgb.info()['decoded']==1)
    entered,release=threading.Event(),threading.Event()
    original=rgb.project_depth
    def delayed(*args):
        entered.set()
        assert release.wait(2)
        return original(*args)
    monkeypatch.setattr(rgb,'project_depth',delayed)
    try:
        n._cloud(cloud(1_100_000_000))
        assert entered.wait(1)
        assert _wait_until(lambda:n.status()['rgb_preparation']['timeouts']>0)
        assert n.status()['forwarded_clouds']==1
        release.set();n._wake.set()
        assert _wait_until(lambda:n.status()['forwarded_clouds']==2)
        msg=published(n,'/sensor_data')[0].raw_messages[-1]
        assert msg.left.data and msg.right.data
        assert n.status()['rgb_preparation']['budget_ms']==20
    finally:release.set()


def test_map_has_an_internal_archive_id_without_a_producer_segment_label(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n=calibrated_node
    sample=odom(1000)
    sample['vendor']['motus_slam'].pop('segment_id')
    n._odom(NS(data=json.dumps(sample)))
    n._cloud(cloud(1_000_000_000))
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    assert n._active['segment_id']=='segment_0'
    n.close()
    assert n.artifacts()['segments'][0]['segment_id']=='segment_0'


@pytest.mark.parametrize('completion_during_publish',[False,True])
def test_ready_projection_is_not_discarded_by_an_older_unbracketed_observation(calibrated_node,monkeypatch,completion_during_publish):
    from test_pointcloud_slam_stream import odom
    import plugins.pointcloud_slam_rgb as rgb
    n=calibrated_node;send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    timeline=_local_motion(n)
    _motion_result(timeline,1_200_000_000,0.)
    _motion_result(timeline,1_400_000_000,.2)
    missing=odom(1100);missing['pose']=None
    n._odom(NS(data=json.dumps(missing)))
    image(n,1110)
    assert _wait_until(lambda:n._rgb.info()['decoded']==1)
    n._cloud(cloud(1_100_000_000))
    assert _wait_until(lambda:len(n._motion_waiting)==1)
    entered,release=threading.Event(),threading.Event()
    original=rgb.project_depth
    def delayed(*args):
        entered.set()
        assert release.wait(2)
        return original(*args)
    monkeypatch.setattr(rgb,'project_depth',delayed)
    race_enabled,raced=threading.Event(),threading.Event()
    publish=n._publish_pair
    def finish_before_preparation(segment,item,motion_generation=None):
        if completion_during_publish and race_enabled.is_set() and item[0]==1_100_000_000 and not raced.is_set():
            raced.set();release.set()
            assert _wait_until(lambda:n._rgb_task is not None and n._rgb_task[1].done())
        return publish(segment,item,motion_generation)
    monkeypatch.setattr(n,'_publish_pair',finish_before_preparation)
    try:
        image(n,1310)
        assert _wait_until(lambda:n._rgb.info()['decoded']==2)
        n._cloud(cloud(1_300_000_000))
        assert entered.wait(1)
        assert _wait_until(lambda:len(n._motion_waiting)==2)
        if completion_during_publish:
            race_enabled.set();n._wake.set()
            assert _wait_until(raced.is_set)
        else:release.set()
        assert _wait_until(lambda:n.status()['forwarded_clouds']==2)
        message=published(n,'/sensor_data')[0].raw_messages[-1]
        assert message.header.stamp.nanosec==300_000_000
        assert message.left.data and message.right.data
        assert message.left.header.stamp.nanosec==310_000_000
        assert n.status()['rgb_preparation']['budget_ms']==20
        n.close()
        assert n._rgb_task is None
    finally:release.set()


def test_external_recovery_prevents_a_cancelled_projection_restoring_old_rgb(calibrated_node,monkeypatch):
    from test_pointcloud_slam_stream import odom
    from plugins.pointcloud_slam_motion import MotionPending
    n=calibrated_node;send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    timeline=_local_motion(n)
    entered,release=threading.Event(),threading.Event()
    def missing_motion(*args):
        entered.set()
        assert release.wait(2)
        raise MotionPending('no measured bracket')
    monkeypatch.setattr(timeline,'relative',missing_motion)
    missing=odom(1100);missing['pose']=None
    n._odom(NS(data=json.dumps(missing)))
    image(n,1110)
    assert _wait_until(lambda:n._rgb.info()['decoded']==1)
    try:
        n._cloud(cloud(1_100_000_000))
        assert entered.wait(1)
        future=n._rgb_task[1]
        assert _wait_until(lambda:len(n._motion_waiting)==1)
        send(n,1200)
        assert _wait_until(lambda:n.status()['forwarded_clouds']==2)
        assert not n._motion_waiting and 1_100_000_000 not in n._rgb_reservations
        release.set()
        assert _wait_until(future.done)
        assert 1_100_000_000 not in n._rgb_reservations
        assert 1_100_000_000 not in n._motion_mounts
        assert len(NativeProcess.instances)==1
    finally:release.set()


def test_newer_null_observation_retires_an_overtaken_waiter_but_accepts_new_smaller_stamp(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n=calibrated_node;timeline=_local_motion(n)
    send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    missing=odom(1100);missing['pose']=None;n._odom(NS(data=json.dumps(missing)))
    image(n,1110)
    assert _wait_until(lambda:n._rgb.info()['decoded']==1)
    n._cloud(cloud(1_100_000_000))
    assert _wait_until(lambda:len(n._motion_waiting)==1)
    image(n,1200)
    assert _wait_until(lambda:n._rgb.info()['decoded']==2)
    n._cloud(cloud(1_200_000_000))
    assert _wait_until(lambda:n.status()['forwarded_clouds']==2)
    _motion_result(timeline,1_000_000_000,0.)
    _motion_result(timeline,1_200_000_000,.2)
    n._wake.set()
    assert not _wait_until(lambda:n.status()['forwarded_clouds']>2,timeout=.15)
    assert _wait_until(lambda:not n._motion_waiting)
    assert 1_100_000_000 not in n._rgb_reservations
    assert 1_100_000_000 not in n._motion_mounts
    assert n.status()['dropped_runtime_queue']>=1
    image(n,1050)
    assert _wait_until(lambda:n._rgb.info()['decoded']==3)
    n._cloud(cloud(1_050_000_000))
    assert _wait_until(lambda:n.status()['forwarded_clouds']==3)
    messages=published(n,'/sensor_data')[0].raw_messages
    assert [m.header.stamp.sec*10**9+m.header.stamp.nanosec for m in messages]==[
        1_000_000_000,1_200_000_000,1_050_000_000]
    assert messages[-1].left.data and messages[-1].right.data


def test_publish_lock_retires_an_overtaken_internal_admission(calibrated_node):
    n=calibrated_node;_local_motion(n);send(n)
    assert _wait_until(lambda:n.status()['forwarded_clouds']==1)
    with n._lock:
        n._published_seq=3
        n._rgb_reservations[1_100_000_000]=object()
        n._motion_mounts[1_100_000_000]=np.eye(4)
    n._publish_pair(n._active,(1_100_000_000,cloud(1_100_000_000),None,np.eye(4),1.,2))
    assert n.status()['forwarded_clouds']==1
    assert n.status()['dropped_runtime_queue']==1
    assert 1_100_000_000 not in n._rgb_reservations
    assert 1_100_000_000 not in n._motion_mounts


@pytest.fixture
def held_projection(monkeypatch):
    import plugins.pointcloud_slam_rgb as rgb
    entered, release = threading.Event(), threading.Event()
    project = rgb.project_depth

    def delayed(*args):
        entered.set()
        assert release.wait(2)
        return project(*args)

    monkeypatch.setattr(rgb, 'project_depth', delayed)
    yield entered, release
    release.set()


@pytest.mark.parametrize("rgb_skew_ms", [0, 1])
def test_searching_forwards_a_scan_even_if_rgb_preparation_stays_blocked(calibrated_node, held_projection, rgb_skew_ms):
    from test_pointcloud_slam_stream import odom

    n = calibrated_node
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    lost = odom(1100, status='lost')
    lost['pose'] = None
    n._odom(NS(data=json.dumps(lost)))
    n._native_info(NS(ref_id=0, stats_keys=['Motus/RecoveryState/', 'Motus/Relocalizations/',
        'Motus/VisualInliers/'], stats_values=[1., 0., 0.]), n._active)
    entered, release = held_projection
    try:
        if rgb_skew_ms:
            timeline = _local_motion(n)
            _motion_result(timeline, 1_100_000_000, 0.)
            _motion_result(timeline, 1_200_000_000, .1)
        image(n, 1100 + rgb_skew_ms)
        assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
        n._cloud(cloud(1_100_000_000))
        assert entered.wait(1.)
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2, timeout=1.2)
        scan = published(n, '/sensor_data')[0].raw_messages[-1]
        assert scan.laser_scan.data and not scan.left.data
        assert published(n, '/odom')[0].raw_messages[-1].pose.pose.orientation.w == 0.
    finally:
        release.set()


@pytest.mark.parametrize("action", ["deliver", "lose_pose_again", "stop"])
def test_searching_handles_slow_rgb_for_returning_external_pose(calibrated_node, held_projection, action):
    """A new external origin alone cannot locate an observation on the old map."""
    from test_pointcloud_slam_stream import odom
    n = calibrated_node
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    missing = odom(1050, status='lost')
    missing['pose'] = None
    n._odom(NS(data=json.dumps(missing)))
    n._native_info(NS(ref_id=0, stats_keys=['Motus/RecoveryState/', 'Motus/Relocalizations/',
        'Motus/VisualInliers/'], stats_values=[1., 0., 0.]), n._active)

    entered, release = held_projection
    image(n, 1100)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    n._odom(NS(data=json.dumps(odom(1100, x=20, segment='new-origin'))))
    n._cloud(cloud(1_100_000_000))
    assert entered.wait(1)
    assert _wait_until(lambda: n.status()['rgb_preparation']['timeouts'] >= 1)
    future = n._rgb_task[1]
    if action == 'lose_pose_again':
        n._odom(NS(data=json.dumps(missing)))
        n._odom(NS(data=json.dumps(odom(1200, x=-40, segment='third-origin'))))
    elif action == 'stop':
        n.freeze_capture()
    release.set()
    assert _wait_until(future.done)
    if action != 'deliver':
        assert not _wait_until(lambda: n.status()['forwarded_clouds'] > 1, timeout=.1)
        assert not n._motion_waiting
        return
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)
    replayed = published(n, '/sensor_data')[0].raw_messages[-1]
    assert replayed.left.data and replayed.right.data and replayed.laser_scan.data
    assert replayed.left.header.stamp.nanosec == 100_000_000
    assert published(n, '/odom')[0].raw_messages[-1].pose.pose.position.x == 20.
    assert len(NativeProcess.instances) == 1
    assert n.status()['native_recovery']['state'] == 'searching'
    assert not n._motion_waiting


def test_null_pose_heartbeats_preserve_admitted_localization_queries(calibrated_node):
    from test_pointcloud_slam_stream import odom
    n = calibrated_node
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    absent = odom(1100, status='lost')
    absent['pose'] = None
    heartbeat = NS(data=json.dumps(absent))
    with n._lock:
        n._odom(heartbeat)
        n._cloud(cloud(1_100_000_000))
        assert len(n._queue) == 1
        n._odom(heartbeat)
        assert len(n._queue) == 1
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)
    assert published(n, '/odom')[0].raw_messages[-1].pose.pose.orientation.w == 0.


def test_overtaken_external_observation_cannot_publish_after_later_query(calibrated_node):
    from plugins.pointcloud_slam_odom import decode_slam_odom
    from test_pointcloud_slam_stream import odom
    n = calibrated_node
    send(n)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    with n._lock:
        n._published_seq = 3
    pose = decode_slam_odom(odom(1100))
    n._publish_pair(n._active, (1_100_000_000, cloud(1_100_000_000), pose, np.eye(4), 1., 2))
    assert n.status()['forwarded_clouds'] == 1
    assert n.status()['dropped_runtime_queue'] >= 1


def test_new_map_retains_first_scan_with_its_slow_visual_anchor(calibrated_node, held_projection):
    n = calibrated_node
    entered, release = held_projection
    image(n, 1000)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    send(n)
    assert entered.wait(1)
    # The first view can become the only connected retrieval anchor.
    assert not _wait_until(lambda: n.status()['forwarded_clouds'], timeout=.06)
    release.set()
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    root = published(n, '/sensor_data')[0].raw_messages[0]
    assert root.left.data and root.right.data and root.laser_scan.data
    assert root.left.header.stamp == root.header.stamp


@pytest.mark.parametrize('has_root', [False, True])
def test_measured_rgb_anchor_waits_for_tianyi_projection_latency(calibrated_node, held_projection, has_root):
    n = calibrated_node
    if has_root:
        send(n, 1000)
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    sent = int(has_root)
    ms = 1100 if has_root else 1000
    entered, release = held_projection
    image(n, ms)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    send(n, ms)
    assert entered.wait(1)
    # The field probe measured about 290ms p95. Keep this observation
    # associated with its own prepared RGB-D at that latency.
    assert not _wait_until(lambda: n.status()['forwarded_clouds'] > sent, timeout=.29)
    release.set()
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == sent+1)
    envelope = published(n, '/sensor_data')[0].raw_messages[-1]
    assert envelope.left.data and envelope.right.data and envelope.laser_scan.data
    assert envelope.left.header.stamp == envelope.header.stamp


@pytest.mark.parametrize('first_visual_unconfirmed', [False, True])
def test_new_map_prefers_complete_observation_until_native_root(calibrated_node, first_visual_unconfirmed):
    from test_pointcloud_slam_stream import odom
    n = calibrated_node
    expected = []
    if first_visual_unconfirmed:
        image(n, 900)
        assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
        send(n, 900)
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
        expected.append(900)
    image(n, 1000)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == len(expected) + 1)
    n._odom(NS(data=json.dumps(odom(1000))))
    n._cloud(cloud(1_000_000_000, points=[(.1, .1, -1.)]))
    image(n, 1100)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == len(expected) + 2)
    send(n, 1100)
    expected.append(1100)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] >= len(expected))
    envelopes = published(n, '/sensor_data')[0].raw_messages
    assert [(m.header.stamp.sec * 1000 + m.header.stamp.nanosec // 1_000_000,
             bool(m.left.data and m.right.data)) for m in envelopes] == [(ms, True) for ms in expected]
    n._native_info(NS(ref_id=1, loop_closure_id=0, proximity_detection_id=0,
                      stats_keys=['Motus/RecoveryState/', 'Motus/Relocalizations/', 'Motus/VisualInliers/'],
                      stats_values=[0., 0., 0.]), n._active)
    send(n, 1200)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == len(expected) + 1, timeout=.2)
    assert not envelopes[-1].left.data


@pytest.mark.parametrize("phase", ["projection", "native_ack"])
def test_freeze_interrupts_pending_root_work(calibrated_node, held_projection, phase):
    n = calibrated_node
    entered, release = held_projection
    image(n, 1000)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    send(n)
    assert entered.wait(1)
    send(n, 1100)
    if phase == 'native_ack':
        release.set()
        assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    n.freeze_capture()
    assert _wait_until(lambda: not n._worker.is_alive(), timeout=.1)
    assert n.status()['forwarded_clouds'] == int(phase == 'native_ack')


def test_healthy_tracking_skips_scan_motion_and_activates_on_pose_loss_and_pauses_on_recovery(calibrated_node):
    from test_pointcloud_slam_stream import odom

    n = calibrated_node
    submitted = []
    paused = []
    _local_motion(n)
    n._motion.submit = lambda stamp, points, matrix: submitted.append(stamp)
    n._motion.pause = lambda: paused.append(True)

    send(n, 1000)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    send(n, 1100)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)
    assert submitted == []

    # Pose loss flushes recent buffered clouds and starts feeding incoming clouds.
    lost = odom(1200, status='lost')
    lost['pose'] = None
    n._odom(NS(data=json.dumps(lost)))
    assert submitted == [1_000_000_000, 1_100_000_000]
    n._cloud(cloud(1_200_000_000))
    assert submitted == [1_000_000_000, 1_100_000_000, 1_200_000_000]
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 3)

    # External odometry recovery pauses ScanMotion and stops feeding subsequent tracking clouds.
    paused_before = len(paused)
    send(n, 1300)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 4)
    assert len(paused) > paused_before
    assert submitted == [1_000_000_000, 1_100_000_000, 1_200_000_000]


def test_tracking_rgb_alignment_fallback_activates_scan_motion_for_bounded_window(calibrated_node):
    n = calibrated_node
    clock = [1.0]
    n._receipt_clock = lambda: clock[0]
    submitted = []
    paused = []
    _local_motion(n)
    n._motion.submit = lambda stamp, points, matrix: submitted.append(stamp)
    n._motion.pause = lambda: paused.append(True)

    # First frame has an unbracketed async RGB (1010 ms vs single pose at 1000 ms),
    # which triggers on-demand scan motion fallback.
    image(n, 1010)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    send(n, 1000)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    assert submitted == [1_000_000_000]

    # Within the fallback window, incoming clouds continue feeding ScanMotion.
    clock[0] = 2.0
    send(n, 1100)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)
    assert submitted == [1_000_000_000, 1_100_000_000]

    # Once the fallback window expires under healthy tracking, feeding stops and ScanMotion pauses.
    paused_before = len(paused)
    clock[0] = 7.0
    send(n, 1200)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 3)
    assert submitted == [1_000_000_000, 1_100_000_000]
    assert len(paused) > paused_before


def test_subms_hardware_synced_rgb_is_reserved_at_ingress(calibrated_node):
    """RealSense-like 20 us color/depth stamp skew must still match ingress reservations."""
    from sensor_msgs.msg import CompressedImage
    n = calibrated_node
    rgb_msg = CompressedImage()
    rgb_msg.data, rgb_msg.format = b'good', 'jpeg'
    rgb_msg.header = NS(stamp=NS(sec=1, nanosec=20_000), frame_id='camera')  # 20 us after 1_000_000_000 ns cloud
    n._rgb_image(rgb_msg)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    send(n, 1000)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    msg = published(n, '/sensor_data')[0].raw_messages[-1]
    assert msg.left.data and msg.right.data
    assert n.status()['loop_closure_mode'] == 'image'


def test_high_rate_rgb_throttles_background_decode_while_retaining_history(calibrated_node):
    """30 Hz JPEG bursts should cap background decoding while retaining every compressed frame."""
    import time
    from sensor_msgs.msg import CompressedImage
    n = calibrated_node

    def push_ns(stamp_ns):
        msg = CompressedImage()
        msg.data, msg.format = b'good', 'jpeg'
        sec, nsec = divmod(stamp_ns, 10**9)
        msg.header = NS(stamp=NS(sec=sec, nanosec=nsec), frame_id='camera')
        n._rgb_image(msg)

    base_ns = 1_000_000_000
    # Prime 2 frames spaced by 300 ms so the rolling buffer has >= 2 decoded frames.
    push_ns(base_ns)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    push_ns(base_ns + 300_000_000)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 2)
    # Push 6 rapid 30 Hz frames (~33 ms apart, all within 250 ms of the last decoded stamp).
    for i in range(1, 7):
        push_ns(base_ns + 300_000_000 + i * 33_000_000)
    time.sleep(0.05)
    assert n._rgb.info()['decoded'] == 2
    # Every throttled frame must still be decodable on demand via take_retained().
    target = base_ns + 300_000_000 + 4 * 33_000_000
    retained = n._rgb.take_retained(target, max_skew_ns=1_000_000)
    assert retained is not None and retained[0] == target


def test_hardware_synced_retained_jpeg_preferred_over_skewed_decoded_frame(calibrated_node):
    """When background decoding is throttled, prefer a sub-ms retained JPEG over a 15 ms skewed decoded frame."""
    from sensor_msgs.msg import CompressedImage
    from test_pointcloud_slam_stream import odom

    n = calibrated_node
    n._rgb._decode_jpeg = lambda data: np.full((4, 4, 3), data[0], dtype=np.uint8)

    def push_ns(stamp_ns, marker_byte):
        msg = CompressedImage()
        msg.data, msg.format = bytes([marker_byte]), 'jpeg'
        sec, nsec = divmod(stamp_ns, 10**9)
        msg.header = NS(stamp=NS(sec=sec, nanosec=nsec), frame_id='camera')
        n._rgb_image(msg)

    # Prime 2 decoded frames so the 250 ms background throttle activates, leaving a
    # decoded frame 15 ms before the target cloud (1985 ms vs 2000 ms).
    push_ns(1_600_000_000, 10)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    push_ns(1_985_000_000, 20)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 2)
    # Exact hardware-synced JPEG (+20 us) arrives while throttled -> retained in _jpeg_history only.
    push_ns(2_000_020_000, 99)

    n._measurement_clock_ns = lambda: 2_000_000_000
    n._odom(NS(data=json.dumps(odom(1980, x=0.0))))
    n._odom(NS(data=json.dumps(odom(2000, x=0.2))))
    n._cloud(cloud(2_000_000_000))
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    msg = published(n, '/sensor_data')[0].raw_messages[-1]
    assert msg.left.data and msg.right.data
    assert msg.left.header.stamp.sec == 2 and msg.left.header.stamp.nanosec == 20_000
    assert bytes(msg.left.data)[0] == 99
    # Hardware-synced pair keeps identity local transform (avoiding motion-skew reprojection).
    assert msg.local_transform[0].translation.x == pytest.approx(0.0)


def test_project_measured_depth_distorted_camera_uses_cv2_remap_fast_path_and_caches_maps(monkeypatch):
    import sys
    from plugins.camera_geometry import CameraModel
    from plugins import pointcloud_slam_rgb as rgb_mod

    w, h = 8, 6
    K = np.array([[10., 0., 3.5], [0., 10., 2.5], [0., 0., 1.]])
    source = CameraModel(dict(width=w, height=h, K=K, distortion_model='plumb_bob',
                              D=[0.05, -0.02, 0.0, 0.0, 0.0]))
    init_calls = []
    remap_calls = []

    def fake_init(k_in, d_in, r_in, new_k, size, mtype):
        init_calls.append(size)
        yy, xx = np.mgrid[0:size[1], 0:size[0]].astype(np.float32)
        return xx, yy

    def fake_remap(src, mx, my, interpolation, borderMode=0, borderValue=0.):
        remap_calls.append((interpolation, borderMode, borderValue))
        assert np.all(np.isfinite(src))
        return src.copy()

    fake_cv2 = NS(
        CV_32FC1=5,
        INTER_NEAREST=0,
        BORDER_CONSTANT=0,
        initUndistortRectifyMap=fake_init,
        remap=fake_remap,
    )
    monkeypatch.setitem(sys.modules, 'cv2', fake_cv2)
    rgb_mod._DEPTH_RECTIFY_MAPS.clear()

    depth = np.full((h, w), 2.5, dtype=np.float32)
    depth[0, 0] = np.nan
    depth[0, 1] = 12.0  # > maximum
    depth[0, 2] = 0.05  # < minimum
    out1 = rgb_mod.project_measured_depth((depth, source, 0.1, 10.0), np.eye(4), K, w, h)
    out2 = rgb_mod.project_measured_depth((depth, source, 0.1, 10.0), np.eye(4), K, w, h)
    assert len(init_calls) == 1  # Rectification maps cached across frames.
    assert len(remap_calls) == 2 and remap_calls[0][0] == fake_cv2.INTER_NEAREST
    assert out1[0, 0] == 0. and out1[0, 1] == 0. and out1[0, 2] == 0. and out1[1, 1] == 2.5
    np.testing.assert_array_equal(out1, out2)


def test_project_measured_depth_non_identity_and_rotated_matches_reference():
    from plugins.pointcloud_slam_rgb import project_measured_depth, project_depth

    w, h = 32, 24
    src_K = np.array([[40., 0., 15.5], [0., 42., 11.5], [0., 0., 1.]])
    dst_K = np.array([[48., 0., 16.0], [0., 48., 12.0], [0., 0., 1.]])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    depth = 2.0 + 0.02 * (xx - 16.0) - 0.01 * (yy - 12.0)
    depth[8:16, 10:20] = 1.0  # foreground occluder
    depth[0, :] = 0.0
    depth[1, 1] = np.nan

    # Reference 3D backprojection -> project_depth.
    valid = np.isfinite(depth) & (depth > 0.1) & (depth <= 8.0)
    ys, xs = np.nonzero(valid)
    d = depth[ys, xs]
    pts = np.column_stack(((xs - 15.5) * d / 40.0, (ys - 11.5) * d / 42.0, d)).astype(np.float32)

    theta = 0.08
    rot_T = np.array([
        [np.cos(theta), 0., np.sin(theta), 0.02],
        [0., 1., 0., -0.01],
        [-np.sin(theta), 0., np.cos(theta), 0.05],
        [0., 0., 0., 1.],
    ])
    for T in (np.array([[1., 0., 0., 0.015], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]), rot_T):
        actual = project_measured_depth((depth, (40., 42., 15.5, 11.5), 0.1, 8.0), T, dst_K, w, h)
        expected = project_depth(pts, T, dst_K, w, h)
        assert actual.dtype == np.float32 and actual.shape == (h, w)
        # Allow occasional single-pixel rounding tie on float32 boundaries while verifying foreground accuracy.
        both = (actual > 0) & (expected > 0)
        assert np.count_nonzero(both) > 0.9 * np.count_nonzero(expected > 0)
        np.testing.assert_allclose(actual[both], expected[both], atol=1e-4, rtol=0.)


def test_rgb_attachment_depth_mm_clamps_submillimeter_and_zeroes_invalid(calibrated_node):
    n = calibrated_node
    n._rgb.width, n._rgb.height = 4, 2
    n._rgb.K = np.array([[2., 0., 1.], [0., 2., 1.], [0., 0., 1.]])
    stamp = 1_000_000_000
    n._rgb_reservations[stamp] = (stamp, np.ones((2, 4, 3), np.uint8), 0)
    raw = np.array([[0.0, -1.0, np.nan, np.inf], [0.0002, 2.3456, 65.535, 70.0]], dtype=np.float32)
    measured = (raw, (2., 2., 1., 1.), 0.0001, 100.0)
    result = n._rgb_attachment(cloud().header, stamp, None, np.eye(4), np.zeros((1, 3), np.float32),
                               measured_depth=measured)
    assert result is not None
    _, right, _, _, _ = result
    actual = np.frombuffer(right.data, dtype='<u2').reshape(2, 4)
    np.testing.assert_array_equal(actual, [[0, 0, 0, 0], [1, 2346, 65535, 0]])


def test_stationary_gating_never_blocks_first_stationary_visual_anchor_then_gates_duplicates(calibrated_node):
    n = calibrated_node
    clock = [1.0]
    n._receipt_clock = lambda: clock[0]
    n._measurement_clock_ns = lambda: int(clock[0] * 1_000_000_000)

    # Frame 1 forwards WITHOUT RGB (no image yet) and establishes connected Node 1.
    send(n, 1000)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 1)
    assert not published(n, '/sensor_data')[0].raw_messages[-1].left.data
    hdr1 = NS(frame_id='map', stamp=NS(sec=1, nanosec=0))
    pose = NS(position=NS(x=0., y=0., z=0.), orientation=NS(x=0., y=0., z=0., w=1.))
    n._native_info(NS(header=hdr1, ref_id=1, loop_closure_id=0, proximity_detection_id=0,
                      stats_keys=['Motus/RecoveryState/', 'Motus/Relocalizations/', 'Motus/VisualInliers/'],
                      stats_values=[0., 0., 0.]), n._active)
    n._native_graph(NS(header=hdr1, poses_id=[1], poses=[pose], links=[]), n._active)

    # Now an RGB image arrives while stationary: MUST NOT be gated because prior node lacked RGB!
    clock[0] = 1.5
    image(n, 1500)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 1)
    send(n, 1500)
    assert _wait_until(lambda: n.status()['forwarded_clouds'] == 2)
    assert published(n, '/sensor_data')[0].raw_messages[-1].left.data
    hdr2 = NS(frame_id='map', stamp=NS(sec=1, nanosec=500_000_000))
    n._native_info(NS(header=hdr2, ref_id=2, loop_closure_id=0, proximity_detection_id=0,
                      stats_keys=['Motus/RecoveryState/', 'Motus/Relocalizations/', 'Motus/VisualInliers/'],
                      stats_values=[0., 0., 25.]), n._active)

    # Next stationary frame (0.5 s later) ALREADY has a visual anchor -> cleanly gated!
    clock[0] = 2.0
    image(n, 2000)
    assert _wait_until(lambda: n._rgb.info()['decoded'] == 2)
    send(n, 2000)
    assert _wait_until(lambda: n.status()['stationary_gating']['skipped'] == 1)
    assert n.status()['forwarded_clouds'] == 2
