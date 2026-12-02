"""Recorder graph changes that are difficult to force deterministically through DDS."""
from enum import IntEnum
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugins.recorder import ros_topics


class Policy(IntEnum):
    KEEP_LAST = 1
    RELIABLE = 2
    BEST_EFFORT = 3
    VOLATILE = 4
    TRANSIENT_LOCAL = 5


def endpoint(ros_type, *, reliable=True, latched=False):
    duration = NS(nanoseconds=2_000_000_003)
    qos = NS(depth=15, history=Policy.KEEP_LAST,
             reliability=Policy.RELIABLE if reliable else Policy.BEST_EFFORT,
             durability=Policy.TRANSIENT_LOCAL if latched else Policy.VOLATILE,
             lifespan=duration, deadline=duration, liveliness=0, liveliness_lease_duration=duration,
             avoid_ros_namespace_conventions=False)
    return NS(topic_type=ros_type, qos_profile=qos)


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setitem(sys.modules, 'rclpy.qos', NS(
        DurabilityPolicy=Policy, HistoryPolicy=Policy, QoSProfile=NS, ReliabilityPolicy=Policy))
    rcl_node, receive, report = Mock(), Mock(), Mock()
    rcl_node.create_subscription.side_effect = lambda *args, **kwargs: object()
    resolve = Mock(return_value=object())
    monkeypatch.setattr(ros_topics, '_message_class', resolve)
    graph = ros_topics._Discovery(rcl_node, ['/a', '/b'], receive, report)
    return NS(node=rcl_node, resolve=resolve, raw=receive, report=report, scan=graph.scan,
              states=lambda: {args[1]: args[2] for args, _ in report.call_args_list})


def test_type_support_retry_and_ambiguous_publishers_do_not_affect_other_topics(graph):
    endpoints = {'/a': [endpoint('vendor/msg/State')], '/b': [endpoint('other/msg/State')]}
    graph.node.get_publishers_info_by_topic.side_effect = endpoints.__getitem__
    graph.resolve.side_effect = [ImportError('vendor interface missing'), object(), object()]
    graph.scan()
    assert graph.states()['/a']['ros_type'] == 'vendor/msg/State'
    assert graph.states()['/a']['subscription_status'] == 'type_support_unavailable'
    assert 'vendor interface missing' in graph.states()['/a']['subscription_error']
    assert graph.states()['/b']['subscription_status'] == 'subscribed'
    graph.scan()
    assert graph.states()['/a']['subscription_status'] == 'subscribed'
    callback = graph.node.create_subscription.call_args[0][2]
    callback(b'valid')
    endpoints['/a'].append(endpoint('other/msg/Conflicting'))
    graph.scan()
    assert graph.states()['/a']['ros_type'] is None
    assert graph.states()['/a']['subscription_status'] == 'ambiguous_type'
    assert graph.states()['/a']['publisher_count'] == 2
    assert graph.node.destroy_subscription.call_count == 1
    callback(b'queued by retired reader')
    assert graph.raw.call_count == 1
    assert graph.node.create_subscription.call_count == 2


def test_disappearance_graph_errors_and_qos_changes(graph):
    endpoints = [endpoint('std_msgs/msg/String', latched=True)]
    graph.node.get_publishers_info_by_topic.side_effect = lambda t: list(endpoints) if t == '/a' else []
    graph.scan()
    first_callback = graph.node.create_subscription.call_args[0][2]
    assert graph.node.create_subscription.call_args[1] == {'raw': True}
    assert graph.states()['/b']['subscription_status'] == 'waiting'
    assert graph.states()['/a']['subscription_qos']['durability'] == 'transient_local'
    endpoints.clear()
    graph.scan()
    assert graph.states()['/a']['publisher_count'] == 0
    assert graph.states()['/a']['ros_type'] == 'std_msgs/msg/String'
    first_callback(b'tail')
    graph.node.get_publishers_info_by_topic.side_effect = RuntimeError('temporary graph failure')
    graph.scan()
    assert graph.states()['/a']['subscription_status'] == 'subscribed'
    assert graph.states()['/a']['publisher_count'] is None
    assert graph.states()['/a']['subscription_error'] == 'temporary graph failure'
    first_callback(b'in flight')
    graph.node.destroy_subscription.assert_not_called()
    assert graph.raw.call_count == 2
    endpoints.extend([endpoint('std_msgs/msg/String', latched=True),
                      endpoint('std_msgs/msg/String', reliable=False)])
    graph.node.get_publishers_info_by_topic.side_effect = lambda t: list(endpoints) if t == '/a' else []
    graph.scan()
    current = graph.states()['/a']
    assert current['subscription_qos'] == {
        'depth': 20, 'history': 'keep_last', 'reliability': 'best_effort', 'durability': 'volatile'}
    offers = json.loads(current['offered_qos_profiles'])
    assert len(offers) == 2 and offers[0]['deadline'] == {'sec': 2, 'nsec': 3}
    assert graph.node.destroy_subscription.call_count == 1
    first_callback(b'old reader')
    assert graph.raw.call_count == 2
    count = graph.report.call_count
    endpoints.reverse()
    graph.scan()
    assert graph.report.call_count == count
    assert graph.node.create_subscription.call_count == 2
