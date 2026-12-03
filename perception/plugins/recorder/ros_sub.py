"""Dynamic raw-bytes ROS 2 subscriber with automatic topic type and QoS discovery."""

from __future__ import annotations

import itertools
import logging
import time

log = logging.getLogger(__name__)

_NODE_SEQ = itertools.count()
_DISCOVERY_PERIOD_S = 0.5
_SUB_DEPTH = 20


def _qos_for_publishers(publishers) -> tuple[object, str]:
    """Pick a compatible subscriber QoS and emit rosbag2 YAML metadata."""
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    if publishers and all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in publishers):
        reliability = ReliabilityPolicy.RELIABLE
        rel_val = 1
    else:
        reliability = ReliabilityPolicy.BEST_EFFORT
        rel_val = 2

    if publishers and all(p.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL for p in publishers):
        durability = DurabilityPolicy.TRANSIENT_LOCAL
        dur_val = 1
    else:
        durability = DurabilityPolicy.VOLATILE
        dur_val = 2

    profile = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=_SUB_DEPTH,
        reliability=reliability,
        durability=durability,
    )
    qos_yaml = (
        f"- history: 1\n"
        f"  depth: {_SUB_DEPTH}\n"
        f"  reliability: {rel_val}\n"
        f"  durability: {dur_val}\n"
        f"  deadline:\n    sec: 9223372036\n    nsec: 854775807\n"
        f"  lifespan:\n    sec: 9223372036\n    nsec: 854775807\n"
        f"  liveliness: 1\n"
        f"  liveliness_lease_duration:\n    sec: 9223372036\n    nsec: 854775807\n"
        f"  avoid_ros_namespace_conventions: false\n"
    )
    return profile, qos_yaml


def open_recorder_node(topics: list[str], on_message, on_status):
    """Create a ROS 2 Node that discovers and raw-subscribes to each topic."""
    from rclpy.node import Node
    from rosidl_runtime_py.utilities import get_message

    class _RecorderNode(Node):
        def __init__(self):
            super().__init__(f"perception_recorder_{next(_NODE_SEQ)}")
            self._topics = list(dict.fromkeys(topics))
            self._on_message = on_message
            self._on_status = on_status
            self._subs = {}
            self._terminal: set[str] = set()
            self._reported: dict[str, dict] = {}
            self._timer = self.create_timer(_DISCOVERY_PERIOD_S, self._discover)
            self._discover()

        def _emit_status(self, topic: str, status: dict) -> None:
            if self._reported.get(topic) != status:
                self._reported[topic] = dict(status)
                self._on_status(self, topic, status)

        def _discover(self) -> None:
            pending = [
                t for t in self._topics if t not in self._subs and t not in self._terminal
            ]
            if not pending:
                self._timer.cancel()
                return

            graph = dict(self.get_topic_names_and_types())
            for topic in pending:
                types = sorted(set(graph.get(topic) or ()))
                if not types:
                    self._emit_status(topic, {"subscription_status": "waiting", "ros_type": None})
                    continue
                if len(types) > 1:
                    self._terminal.add(topic)
                    self._emit_status(
                        topic,
                        {
                            "subscription_status": "type_conflict",
                            "ros_type": None,
                            "error": f"多个发布者声明了不同消息类型: {', '.join(types)}",
                        },
                    )
                    continue

                ros_type = types[0]
                try:
                    msg_cls = get_message(ros_type)
                except Exception as exc:
                    self._terminal.add(topic)
                    self._emit_status(
                        topic,
                        {
                            "subscription_status": "unsupported_type",
                            "ros_type": ros_type,
                            "error": f"无法加载消息类型 {ros_type}: {exc}",
                        },
                    )
                    continue

                publishers = self.get_publishers_info_by_topic(topic)
                qos, qos_yaml = _qos_for_publishers(publishers)

                def _make_cb(t: str):
                    return lambda raw: self._on_message(self, t, bytes(raw), time.time_ns())

                self._subs[topic] = self.create_subscription(
                    msg_cls, topic, _make_cb(topic), qos, raw=True
                )
                self._emit_status(
                    topic,
                    {
                        "subscription_status": "subscribed",
                        "ros_type": ros_type,
                        "offered_qos_profiles": qos_yaml,
                    },
                )
                log.info("[recorder] subscribed %s (%s)", topic, ros_type)

            if all(t in self._subs or t in self._terminal for t in self._topics):
                self._timer.cancel()

        def statuses(self) -> dict[str, dict]:
            return {t: dict(st) for t, st in self._reported.items()}

        def close(self) -> None:
            self._timer.cancel()

    return _RecorderNode()
