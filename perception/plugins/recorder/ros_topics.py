"""Discover selected ROS 2 publishers and subscribe to their serialized messages."""
from dataclasses import dataclass
import json
import time


def _duration(value):
    sec, nsec = divmod(value.nanoseconds, 1_000_000_000)
    return {'sec': sec, 'nsec': nsec}


def _offered_profiles(endpoints):
    # Humble rosbag2 stores offered_qos_profiles as a YAML sequence of numeric
    # rmw_qos_profile_t policies. JSON is valid YAML and is stable across scans.
    profiles = []
    for endpoint in endpoints:
        qos = endpoint.qos_profile
        profiles.append(json.dumps({
            'history': int(qos.history), 'depth': qos.depth,
            'reliability': int(qos.reliability), 'durability': int(qos.durability),
            'deadline': _duration(qos.deadline), 'lifespan': _duration(qos.lifespan),
            'liveliness': int(qos.liveliness),
            'liveliness_lease_duration': _duration(qos.liveliness_lease_duration),
            'avoid_ros_namespace_conventions': qos.avoid_ros_namespace_conventions,
        }))
    return '[' + ', '.join(sorted(profiles)) + ']' if profiles else ''


def _subscription_qos(endpoints):
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    # Match Humble rosbag2's selection for mixed publishers. Request durable
    # history only if every publisher can offer it, likewise for reliability.
    reliable = all(e.qos_profile.reliability == ReliabilityPolicy.RELIABLE for e in endpoints)
    latched = all(e.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL for e in endpoints)
    return QoSProfile(depth=20, history=HistoryPolicy.KEEP_LAST,
                      reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL if latched else DurabilityPolicy.VOLATILE)


def _message_class(ros_type):
    from rclpy.type_support import check_is_valid_msg_type
    from rosidl_runtime_py.utilities import get_message

    msg_type = get_message(ros_type)
    check_is_valid_msg_type(msg_type)
    return msg_type


@dataclass
class _Route:
    subscription: object = None
    binding: tuple = None
    reported: dict = None


class _Discovery:
    def __init__(self, node, streams, on_raw, on_discovery):
        self.node = node
        self.routes = {topic: _Route() for topic in streams}
        self.on_raw = on_raw
        self.on_discovery = on_discovery

    def _remove(self, route):
        handle = route.subscription
        route.subscription = route.binding = None
        if handle is not None:
            self.node.destroy_subscription(handle)

    def _report(self, topic, route, fields):
        if route.reported != fields:
            self.on_discovery(self.node, topic, fields.copy())
            route.reported = fields

    def _update(self, topic, route):
        fields = {'ros_type': None, 'subscription_status': 'waiting', 'publisher_count': None,
                  'subscription_error': '', 'subscription_qos': None, 'offered_qos_profiles': ''}
        try:
            # A graph query that includes subscribers would rediscover our own
            # old type after the publisher disappeared or changed its interface.
            endpoints = self.node.get_publishers_info_by_topic(topic)
            types = sorted({endpoint.topic_type for endpoint in endpoints})
            fields['publisher_count'] = len(endpoints)
            fields['offered_qos_profiles'] = _offered_profiles(endpoints)
        except Exception as error:
            if route.subscription is not None:
                # The query failed; the DDS reader can still be receiving.
                fields = dict(route.reported, publisher_count=None, subscription_error=str(error))
                return self._report(topic, route, fields)
            fields.update(subscription_status='discovery_error', subscription_error=str(error))
            return self._report(topic, route, fields)

        if not types and route.subscription is not None:
            # A departing publisher may leave samples in the middleware's reader
            # queue. Keep that reader, its verified type and last offered QoS,
            # so even a same-type publisher's first message on return can arrive.
            fields = dict(route.reported, publisher_count=0, subscription_error='')
            return self._report(topic, route, fields)

        if len(types) != 1:
            self._remove(route)
            if types:
                fields.update(subscription_status='ambiguous_type',
                              subscription_error='Publishers offer multiple types: ' + ', '.join(types))
            return self._report(topic, route, fields)

        ros_type = fields['ros_type'] = types[0]
        qos = _subscription_qos(endpoints)
        binding = (ros_type, qos.reliability, qos.durability)
        if route.binding != binding:
            self._remove(route)
            try:
                msg_type = _message_class(ros_type)
            except Exception as error:
                fields.update(subscription_status='type_support_unavailable',
                              subscription_error=f'{ros_type}: {error}')
                return self._report(topic, route, fields)

            def receive(raw):
                recv_ns = time.time_ns()
                # An executor may have scheduled work for a removed handle.
                if route.subscription is handle:
                    self.on_raw(self.node, topic, raw, recv_ns)

            try:
                handle = self.node.create_subscription(msg_type, topic, receive, qos, raw=True)
            except Exception as error:
                fields.update(subscription_status='subscription_error', subscription_error=str(error))
                return self._report(topic, route, fields)
            route.subscription = handle
            route.binding = binding

        fields.update(subscription_status='subscribed', subscription_qos={
            'reliability': qos.reliability.name.lower(), 'durability': qos.durability.name.lower(),
            'history': qos.history.name.lower(), 'depth': qos.depth})
        try:
            # Timer and subscriptions share the node's default mutually exclusive
            # callback group. The consumer can register its bag channel here
            # before the executor delivers even an already-latched message.
            self._report(topic, route, fields)
        except Exception:
            self._remove(route)
            raise

    def scan(self):
        for topic, route in self.routes.items():
            try:
                self._update(topic, route)
            except Exception as error:
                self.node.get_logger().error(f'Recorder discovery failed for {topic}: {error}')


def open_node(streams, on_raw, on_discovery):
    """Return an unspun node. Its first discovery runs after executor installation."""
    from rclpy.clock import Clock, ClockType
    from rclpy.node import Node
    from rclpy.validate_full_topic_name import validate_full_topic_name

    for topic in streams:
        validate_full_topic_name(topic)
    node = Node('perception_recorder')
    try:
        if streams:
            discovery = _Discovery(node, streams, on_raw, on_discovery)
            node.create_timer(0.5, discovery.scan, clock=Clock(clock_type=ClockType.STEADY_TIME))
        return node
    except BaseException:
        node.destroy_node()
        raise
