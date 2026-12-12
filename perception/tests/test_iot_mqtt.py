import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins import iot_mqtt


class FakeClient:
    def __init__(self, version):
        self.subscriptions = []
        self.tls = False

    def tls_set(self):
        self.tls = True

    def reconnect_delay_set(self, **kwargs):
        pass

    def user_data_set(self, session):
        self.session = session

    def connect_async(self, host, port, **kwargs):
        self.endpoint = host, port

    def loop_start(self):
        return 0

    def loop_stop(self):
        self.stopped = True

    def disconnect(self):
        self.on_disconnect(self, self.session, None, None, None)

    def subscribe(self, topics):
        self.subscriptions.append(topics)
        return 0, 1

    def connect(self, accepted=True):
        success = SimpleNamespace(is_failure=False)
        self.on_connect(self, self.session, None, success, None)
        replies = [SimpleNamespace(is_failure=not accepted)] * len(self.session.topics)
        self.on_subscribe(self, self.session, 1, replies, None)

    def message(self, topic, payload, retain=False):
        self.on_message(self, self.session, SimpleNamespace(topic=topic, payload=payload, retain=retain))


class FakeNode:
    def __init__(self, name):
        self.published = []

    def create_publisher(self, message_type, topic, depth):
        assert topic == iot_mqtt.TOPIC
        return SimpleNamespace(publish=lambda msg: self.published.append(json.loads(msg.data)))

    def destroy_node(self):
        self.destroyed = True


def test_connection_telemetry_staleness_and_cleanup(monkeypatch):
    mqtt = SimpleNamespace(Client=FakeClient,
                           CallbackAPIVersion=SimpleNamespace(VERSION2=2), MQTT_ERR_SUCCESS=0)
    monkeypatch.setattr(iot_mqtt, "_dependencies", lambda: (mqtt, FakeNode, SimpleNamespace))
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(iot_mqtt.time, "monotonic", lambda: clock.now)
    card = iot_mqtt.IotMqttPlugin({})
    assert not card.dispatch("start", {})["ok"]
    opts = {"broker_host": "127.0.0.1", "mqtt_topics": "lab/temperature, lab/online"}
    assert not card.dispatch("config", {**opts, "mqtt_topics": "lab/#"})["ok"]
    assert card.dispatch("config", opts)["ok"]
    assert card.dispatch("start", {})["connection"] == "connecting"
    session = card._session
    client = session.client
    query = {"mqtt_topic": "lab/temperature"}
    assert client.tls and client.endpoint == ("127.0.0.1", 8883)
    client.connect(accepted=False)
    assert card.dispatch("get_latest", query)["state"] == "subscription_failed"
    client.connect()
    assert client.subscriptions[-1] == [("lab/temperature", 1), ("lab/online", 1)]
    assert card.dispatch("get_latest", query)["state"] == "no_data"

    client.message("lab/temperature", b'{"temperature_c": 24}', retain=True)
    assert card.dispatch("get_latest", query)["state"] == "retained"
    client.message("lab/temperature", b'{"temperature_c": 25}')
    assert card.dispatch("get_latest", query)["state"] == "fresh"
    client.message("lab/temperature", b'{"temperature_c": 1e999}')
    client.message("lab/temperature", b'[]')
    client.message("lab/other", b'{"temperature_c": 80}')
    assert len(session.node.published) == 2
    assert session.node.published[-1]["data"] == {"temperature_c": 25}
    assert card.dispatch("info", {})["invalid"] == 3

    clock.now += 60
    assert card.dispatch("get_latest", query)["state"] == "stale"
    assert "data" not in card.dispatch("get_latest", query)
    assert not card.dispatch("config", {**opts, "broker_port": 1883})["ok"]
    client.disconnect()
    assert card.dispatch("get_latest", query)["state"] == "disconnected"
    client.connect()
    assert card.dispatch("get_latest", query)["state"] == "no_data"
    assert len(client.subscriptions) == 3
    card.dispatch("stop", {})
    client.message("lab/temperature", b'{"temperature_c": 26}')
    assert client.stopped and session.node.destroyed and len(session.node.published) == 2
    assert card.dispatch("stop", {})["ok"]
