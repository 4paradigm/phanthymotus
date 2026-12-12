"""Subscribe to explicitly configured MQTT telemetry and publish JSON to DDS."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

PREFIX = "iot_mqtt"
TOPIC = "/perception/iot_mqtt/telemetry"
MAX_PAYLOAD = 32 * 1024
PORT = {"format": "data/json", "topic": TOPIC, "desc": "MQTT 遥测"}

CONFIG = {
    "broker_host": {"type": "string", "title": "Broker 主机", "x-sensitive": True},
    "broker_port": {"type": "integer", "title": "Broker 端口", "minimum": 1,
                    "maximum": 65535, "default": 8883},
    "tls": {"type": "boolean", "title": "TLS", "default": True},
    "username": {"type": "string", "title": "用户名", "x-sensitive": True, "default": ""},
    "password": {"type": "string", "title": "密码", "format": "password", "default": ""},
    "mqtt_topics": {"type": "string", "title": "MQTT 主题",
                    "description": "逗号分隔，最多 16 个精确主题"},
    "stale_after_s": {"type": "integer", "title": "数据有效期（秒）", "minimum": 1,
                      "maximum": 86400, "default": 60},
}
ACTIONS = {
    "get_latest": {"params": ["mqtt_topic"], "required": ["mqtt_topic"], "readOnly": True,
                   "description": "按主题查询最近遥测及其接收时间、有效期和连接状态。"},
    "list_topics": {"params": [], "required": [], "readOnly": True,
                    "description": "列出已配置的 MQTT 主题和当前连接状态。"},
}

TOOLS = [{
    "name": PREFIX, "type": "processor", "multiInstance": False,
    "description": "IoT 物联网接入。从 MQTT 订阅设备遥测并输出为 JSON。",
    "topic_out": [PORT],
    "configSchema": {"type": "object", "properties": CONFIG},
    "inputSchema": {
        "type": "object", "required": ["action"],
        "properties": {
            "action": {"type": "string", "enum": ["start", "stop", "info", "config", *ACTIONS]},
            "mqtt_topic": {"type": "string", "description": "list_topics 返回的精确主题"},
        },
        "x-action-params": ACTIONS,
    },
}]


@dataclass
class _Session:
    node: object
    publish: object
    client: object
    topics: tuple
    state: str = "connecting"
    latest: dict = field(default_factory=dict)
    received: int = 0
    invalid: int = 0


def _dependencies():
    import paho.mqtt.client as mqtt
    from rclpy import create_node
    from std_msgs.msg import String
    return mqtt, create_node, String


def _options(cfg: dict) -> tuple:
    host = cfg.get("broker_host", "")
    if not isinstance(host, str) or not host.strip() or any(c.isspace() or c in "/\\@\0" for c in host.strip()):
        raise ValueError("broker_host 需要主机名或 IP 地址")
    port = cfg.get("broker_port", 8883)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("broker_port 应为 1–65535 的整数")
    tls = cfg.get("tls", True)
    username, password = cfg.get("username", ""), cfg.get("password", "")
    if type(tls) is not bool or not isinstance(username, str) or not isinstance(password, str):
        raise ValueError("tls 应为布尔值，用户名和密码应为字符串")
    if (username or password) and not tls:
        raise ValueError("使用用户名或密码时必须启用 TLS")
    if password and not username:
        raise ValueError("使用密码时必须填写用户名")
    raw_topics = cfg.get("mqtt_topics", "")
    if not isinstance(raw_topics, str):
        raise ValueError("mqtt_topics 需要逗号分隔的主题")
    topics = tuple(dict.fromkeys(topic.strip() for topic in raw_topics.split(",") if topic.strip()))
    if not 1 <= len(topics) <= 16 or any(
        len(topic.encode("utf-8")) > 512 or any(char in topic for char in "+#\0")
        for topic in topics
    ):
        raise ValueError("请填写 1–16 个精确主题，每个最多 512 字节")
    stale = cfg.get("stale_after_s", 60)
    if type(stale) is not int or not 1 <= stale <= 86400:
        raise ValueError("stale_after_s 应为 1–86400 的整数")
    return host.strip(), port, tls, username, password, topics, stale


class IotMqttPlugin:
    PREFIX = PREFIX
    OMIT_PAYLOAD_LOGS = True

    def __init__(self, cfg: dict):
        self._cfg = {key: cfg[key] for key in CONFIG if key in cfg}
        self._control = threading.Lock()
        self._lock = threading.Lock()
        self._session = None
        self._closed = False

    def get_tools(self) -> list:
        return TOOLS

    def dispatch(self, name: str, args: dict):
        action = args.get("action") if name == PREFIX else name
        try:
            if action == "info":
                with self._lock:
                    return self._info()
            if action == "list_topics":
                with self._lock:
                    raw = self._cfg.get("mqtt_topics", "")
                    topics = [topic.strip() for topic in raw.split(",") if topic.strip()] if isinstance(raw, str) else []
                    return {"ok": True, "state": self._info()["connection"],
                            "topics": list(dict.fromkeys(topics))}
            if action == "get_latest":
                return self._latest(args.get("mqtt_topic"))
            if action in ("start", "stop", "config"):
                with self._control:
                    if self._closed:
                        return {"ok": False, "error": "IoT 卡片已关闭"}
                    if action == "start":
                        return self._start()
                    if action == "stop":
                        self._stop()
                        return {"ok": True, "state": "idle"}
                    return self._configure(args)
        except ValueError as error:
            return {"ok": False, "error": str(error)}
        return None

    def _info(self) -> dict:
        session = self._session
        if session is None:
            return {"ok": True, "state": "idle", "connection": "idle", "topic_out": [PORT]}
        return {"ok": True, "state": "running", "connection": session.state,
                "received": session.received, "invalid": session.invalid, "topic_out": [PORT]}

    def _configure(self, args: dict) -> dict:
        new = {**self._cfg, **{key: args[key] for key in CONFIG if key in args}}
        _options(new)
        with self._lock:
            if self._session and new != self._cfg:
                raise ValueError("请停止卡片后再修改 MQTT 配置")
            self._cfg = new
        return {"ok": True, "status": "configured"}

    def _start(self) -> dict:
        with self._lock:
            if self._session:
                return self._info()
        host, port, tls, username, password, topics, _stale = _options(self._cfg)
        node = None
        session = None
        try:
            mqtt, create_node, message_type = _dependencies()
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            if tls:
                client.tls_set()
            if username:
                client.username_pw_set(username, password or None)
            client.reconnect_delay_set(min_delay=1, max_delay=30)
            node = create_node(PREFIX)
            pub = node.create_publisher(message_type, TOPIC, 10)

            def publish(payload):
                pub.publish(message_type(data=payload))

            session = _Session(node, publish, client, topics)
            client.user_data_set(session)
            client.on_connect = self._on_connect
            client.on_connect_fail = self._on_connect_fail
            client.on_disconnect = self._on_disconnect
            client.on_subscribe = self._on_subscribe
            client.on_message = self._on_message
            client.connect_async(host, port, keepalive=30)
            with self._lock:
                self._session = session
            if client.loop_start() != mqtt.MQTT_ERR_SUCCESS:
                raise RuntimeError("MQTT network loop did not start")
        except Exception:
            if session:
                with self._lock:
                    self._session = None
                self._dispose(session)
            elif node:
                node.destroy_node()
            log.error("could not initialize MQTT telemetry")
            return {"ok": False, "error": "MQTT 卡片启动失败，请检查 paho-mqtt、TLS 和 ROS 环境"}
        with self._lock:
            return self._info()

    def _on_connect(self, client, session, _flags, reason, _props):
        with self._lock:
            if self._session is session:
                session.state = "broker_rejected" if reason.is_failure else "subscribing"
                if not reason.is_failure:
                    code, _mid = client.subscribe([(topic, 1) for topic in session.topics])
                    if code != 0:
                        session.state = "subscription_failed"

    def _on_connect_fail(self, _client, session):
        with self._lock:
            if self._session is session:
                session.state = "disconnected"
                session.latest.clear()

    def _on_disconnect(self, client, session, _flags, _reason, _props):
        self._on_connect_fail(client, session)

    def _on_subscribe(self, _client, session, _mid, reasons, _props):
        with self._lock:
            if self._session is session:
                success = len(reasons) == len(session.topics) and all(not code.is_failure for code in reasons)
                session.state = "connected" if success else "subscription_failed"

    def _on_message(self, _client, session, message):
        try:
            if message.topic not in session.topics or len(message.payload) > MAX_PAYLOAD:
                raise ValueError
            data = json.loads(message.payload.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError
            sample = {"event": "iot_telemetry", "mqtt_topic": message.topic, "data": data,
                      "received_at_unix_s": time.time(), "retained": bool(message.retain)}
            payload = json.dumps(sample, ensure_ascii=True, allow_nan=False)
        except (ValueError, RecursionError):
            with self._lock:
                if self._session is session:
                    session.invalid += 1
            return
        with self._lock:
            if self._session is not session or session.state != "connected":
                return
            session.latest[message.topic] = (time.monotonic(), sample)
            session.received += 1
            try:
                session.publish(payload)
            except Exception:
                log.exception("failed to publish MQTT telemetry to DDS")

    def _latest(self, topic) -> dict:
        if not isinstance(topic, str) or not topic:
            raise ValueError("请填写 mqtt_topic")
        with self._lock:
            session = self._session
            if not session:
                return {"ok": True, "state": "idle", "mqtt_topic": topic}
            if topic not in session.topics:
                raise ValueError("该主题未在卡片配置中订阅")
            if session.state != "connected":
                return {"ok": True, "state": session.state, "mqtt_topic": topic}
            cached = session.latest.get(topic)
            if cached is None:
                return {"ok": True, "state": "no_data", "mqtt_topic": topic}
            received, sample = cached
            age = time.monotonic() - received
            if age >= self._cfg.get("stale_after_s", 60):
                return {"ok": True, "state": "stale", "mqtt_topic": topic,
                        "age_s": round(age, 3), "received_at_unix_s": sample["received_at_unix_s"]}
            return {"ok": True, "state": "retained" if sample["retained"] else "fresh",
                    "age_s": round(age, 3), **sample}

    @staticmethod
    def _dispose(session):
        try:
            session.client.disconnect()
        finally:
            try:
                session.client.loop_stop()
            finally:
                session.node.destroy_node()

    def _stop(self):
        with self._lock:
            session, self._session = self._session, None
        if session:
            self._dispose(session)

    def shutdown(self):
        with self._control:
            self._closed = True
            self._stop()
