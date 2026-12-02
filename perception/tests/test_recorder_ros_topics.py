"""Native Humble DDS/MCAP integration. Run in a separate ROS domain, e.g.:

    ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=93 python3 -m pytest --noconftest \
        perception/tests/test_recorder_ros_topics.py
"""
import json
from pathlib import Path
import sys
import time
from uuid import uuid4
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def spin_until(executor, predicate, description):
    deadline = time.monotonic() + 15
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail(f'Timed out waiting for {description}')
        executor.spin_once(timeout_sec=0.05)


def test_one_input_records_discovered_and_late_ros_types(tmp_path):
    # The default unit suite supplies ROS stubs. This test requires native DDS.
    pytest.importorskip('rclpy._rclpy_pybind11')
    bag = pytest.importorskip('rosbag2_py')
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Int32, String
    import yaml
    from plugins.recorder import RecorderPlugin

    ns = f'/recorder_test_{uuid4().hex}'
    text, number, joints, offline = [f'{ns}/{name}' for name in ('text', 'number', 'joints', 'offline')]
    types = {text: 'std_msgs/msg/String', number: 'std_msgs/msg/Int32',
             joints: 'sensor_msgs/msg/JointState'}
    reliabilities = {text: ReliabilityPolicy.RELIABLE, number: ReliabilityPolicy.BEST_EFFORT,
                     joints: ReliabilityPolicy.RELIABLE}
    expected = {topic: [] for topic in (*types, offline)}
    rclpy.init(args=[])
    source = rclpy.create_node('recorder_test_source', namespace=ns)
    executor = SingleThreadedExecutor()
    executor.add_node(source)
    card = RecorderPlugin({'data_dir': str(tmp_path)}, executor)

    def call(action, **params):
        return card.dispatch('recorder', {'action': action, **params})

    def streams():
        return {stream['topic']: stream for stream in call('info')['topic_in']}

    def wait_for_subscription(publisher, topic):
        # Local ROS graph/type discovery precedes the DDS QoS handshake.
        # A volatile publisher may lose its first sample between those events.
        spin_until(executor, lambda: streams()[topic].get('ros_type') == types[topic],
                   f'ROS type discovery for {topic}')
        spin_until(executor, lambda: publisher.get_subscription_count() == 1,
                   f'one DDS-matched subscriber for {topic}')
        assert streams()[topic]['subscription_qos']['reliability'] == reliabilities[topic].name.lower()

    def publish(publisher, topic, msg):
        # Publishing the serialized buffer gives an exact oracle even for CDR
        # fields with alignment padding. Each sample is sent exactly once.
        raw = serialize_message(msg)
        before = time.time_ns()
        publisher.publish(raw)
        count = len(expected[topic]) + 1
        spin_until(executor, lambda: call('info')['stats']['streams'][topic]['received'] >= count,
                   f'sample {count} on {topic}')
        stats = call('info')['stats']['streams'][topic]
        assert stats['received'] == count and before <= stats['last_recv_ns'] <= time.time_ns()
        expected[topic].append((raw, stats['last_recv_ns']))

    try:
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        best_effort = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        text_pub = source.create_publisher(String, text, reliable)
        int_pub = source.create_publisher(Int32, number, best_effort)
        assert len(card.get_tools()[0]['topic_in']) == 1
        call('start', input_topic=text, input_topics=[number, offline, text, joints, number, text])
        assert len(call('info')['topic_in']) == len(expected)
        wait_for_subscription(text_pub, text)
        wait_for_subscription(int_pub, number)
        assert streams()[joints].get('ros_type') is None
        task = '  记录三路 / raw  '
        call('record', task=task)
        publish(text_pub, text, String(data='plain text – 非 JSON'))
        publish(int_pub, number, Int32(data=-123))

        late_pub = source.create_publisher(JointState, joints, reliable)
        wait_for_subscription(late_pub, joints)
        for index in (1, 2):
            msg = JointState()
            msg.header.stamp.sec = 1730000000 + index
            msg.header.stamp.nanosec = 456789 + index
            msg.header.frame_id = 'robot/base'
            msg.name = ['left_joint', 'right_joint']
            msg.position = [0.125 * index, -0.5]
            msg.velocity = [0.25, -0.125]
            msg.effort = [1.0, 2.0]
            publish(late_pub, joints, msg)
        publish(text_pub, text, String(data='last\ntext'))
        publish(int_pub, number, Int32(data=2147483647))
        saved = call('save')
    finally:
        card.shutdown()
        executor.remove_node(source)
        source.destroy_node()
        executor.shutdown()
        rclpy.shutdown()

    assert saved['written_by_topic'] == {topic: len(rows) for topic, rows in expected.items()}
    with zipfile.ZipFile(saved['path']) as package:
        manifest = json.loads(package.read('manifest.json'))
        package.extractall(tmp_path / 'replay')
    assert manifest['state'] == 'saved' and manifest['task'] == task
    assert manifest['queue_dropped'] == 0
    records = {s['topic']: s for s in manifest['streams']}
    assert len(records) == len(manifest['streams']) == len(expected)
    for topic, rows in expected.items():
        stream = records[topic]
        assert stream['ros_type'] == types.get(topic)
        assert stream['received'] == stream['written'] == len(rows)
        assert stream['has_samples'] is bool(rows)
        assert stream['first_recv_ns'] == (rows[0][1] if rows else None)
        assert stream['last_recv_ns'] == (rows[-1][1] if rows else None)
        if rows:
            profile, = yaml.safe_load(stream['offered_qos_profiles'])
            assert profile['reliability'] == int(reliabilities[topic])

    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(tmp_path / 'replay'), storage_id='mcap'),
                bag.ConverterOptions('', ''))
    assert {entry.name: entry.type for entry in reader.get_all_topics_and_types()} == types
    actual = {topic: [] for topic in expected}
    while reader.has_next():
        topic, raw, recv_ns = reader.read_next()
        actual[topic].append((raw, recv_ns))
    assert actual == expected
