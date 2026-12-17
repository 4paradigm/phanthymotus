"""Continuous and synchronous control loops with real VLA/HTTP and simulated peers."""

import base64
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import sys
from threading import Event, Thread
import time
from types import SimpleNamespace

from PIL import Image
import pytest

from plugins.vla import plugin as vla


NAMES = [f"joint{i}" for i in range(1, 8)] + ["gripper"]
CAMERAS = {"top_rgb": "/fixture/top/compressed", "wrist_rgb": "/fixture/wrist/compressed"}
CAMERA_IDS = {"top_rgb": "fixture/top/color", "wrist_rgb": "fixture/wrist/color"}
STATE, READY, RECEIPT = "/fixture/joints", "/fixture/ready", "/fixture/receipt"
SYNC = "motus.sync_chunk/1"
MODEL = "eight_axis_fixture"
EXEC_STEPS = 10
BUDGET = dict(max_infer_wait_ms=5000, max_state_drift=[0.03] * 7 + [0.05],
              max_exec_steps=20, chunk_deadline_ms=15000)
MODEL_GROUPS = [dict(name="arm", mode="joint_position", offset=0, count=7),
                dict(name="gripper", mode="joint_position", offset=7, count=1)]
DRIVER_GROUPS = [dict(group, resource=group["name"], unit=unit)
                 for group, unit in zip(MODEL_GROUPS, ("rad", "normalized"))]
DESCRIPTOR = dict(control_interface="motus.control/1", mode="joint_position", dof=8,
                  joint_names=NAMES, units=dict(angle="rad", normalized="0-1"), groups=DRIVER_GROUPS,
                  # Offline descriptor only: these are not calibrated hardware limits.
                  limits=dict(lower=[-3] * 7 + [0], upper=[3] * 7 + [1],
                              max_velocity=[2] * 8, max_delta_per_step=[0.2] * 8),
                  force_torque=None,
                  rate=dict(expected_hz=14, max_hz=14, watchdog_ms=500),
                  sync_chunk=dict(schema=SYNC, ready_topic=READY, receipt_topic=RECEIPT, **BUDGET))
CAPS = dict(schema="motus.vla/1", model=MODEL, control_mode="joint_position",
            state_dim=8, action_dim=8, state_names=NAMES.copy(), action_names=NAMES.copy(),
            control_groups=MODEL_GROUPS,
            control_hz=14, chunk_size=50, supports_rtc=False, needs_state=True,
            needs_eef_state=False, n_cameras=2, camera_keys=list(CAMERAS), image_size=224)
# Measured position is independent of every commanded target, including the gripper.
MEASURED = [0.10, 0.20, -0.30, -0.40, 0.50, 0.60, -0.70, 0.52]
MEASURED_NEXT = [0.11, 0.20, -0.30, -0.40, 0.50, 0.60, -0.70, 0.52]
# 0 = fully open (80 mm), 1 = fully closed/grasp. Both appear in the executed prefix.
ACTIONS = [[0.12 + i / 1000, *MEASURED[1:7], float(i != EXEC_STEPS - 1)] for i in range(50)]
IDENTITY = ("source", "session_id", "generation", "chunk_id")
GRAPH = {topic: ["sensor_msgs/msg/CompressedImage"] for topic in CAMERAS.values()}
GRAPH.update({topic: ["std_msgs/msg/String"] for topic in (STATE, READY, RECEIPT)})


def wall_ms():
    return time.time_ns() // 1_000_000


def jpeg(rgb, size=(224, 224)):
    data = BytesIO()
    Image.new("RGB", size, rgb).save(data, format="JPEG")
    return data.getvalue()


@pytest.fixture
def cloud():
    stub = SimpleNamespace(caps=deepcopy(CAPS), actions=deepcopy(ACTIONS), gets=[], calls=[],
                           arrived=Event(), release=Event(), response_attempted=Event())
    stub.release.set()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            stub.gets.append(self.path)
            if self.path == "/capabilities":
                self.reply(stub.caps)
            elif self.path == "/healthz":
                self.reply({"status": "ok", "ready": True})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/infer":
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            stub.calls.append(request)
            stub.arrived.set()
            if stub.release.wait(8):
                try:
                    self.reply({"schema": "motus.vla/1", "seq": request["seq"], "actions": stub.actions})
                finally:
                    stub.response_attempted.set()

        def reply(self, payload):
            body = json.dumps(payload).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # The client may have discarded a timed-out request already.
                pass

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        stub.url = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield stub
        finally:
            stub.release.set()
            server.shutdown()
            thread.join()


class Servo:
    """Wire receiver and actuator stub; applying targets never updates feedback."""

    def __init__(self):
        self.received = []
        self.applied = []
        self.measured = MEASURED.copy()
        self.stationary = True

    def receive(self, msg):
        self.received.append(json.loads(msg.data))

    def apply_next(self):
        target = self.received[len(self.applied)]
        assert len(target["values"]) == 8
        self.applied.append(target["values"].copy())
        self.stationary = False
        return target

    def measure(self, values, *, stationary):
        self.measured = values.copy()
        self.stationary = stationary


class Rig:
    def __init__(self, cloud):
        self.cloud = cloud
        self.cameras = CAMERAS
        self.graph = deepcopy(GRAPH)
        self.receipt_reliabilities = ()
        self.wires = [dict(topic=topic, format="image/jpeg", camera_info=dict(
            schema="motus.camera/1", id=CAMERA_IDS[key], topic=topic))
            for key, topic in CAMERAS.items()]
        self.wires.append(dict(topic=STATE, format="state/joint"))
        self.camera_map = {topic: dict(camera_id=CAMERA_IDS[key], role=key, cam_key=key)
                           for key, topic in CAMERAS.items()}
        self.node = None
        self.servo = Servo()
        self.commands = self.servo.received
        self.first_images = dict(zip(CAMERAS, [jpeg("red"), jpeg("blue")]))
        self.next_images = dict(zip(CAMERAS, [jpeg("green"), jpeg("yellow")]))
        self.card = vla.VLAPlugin(dict(provider="vla_cloud", endpoint=cloud.url,
                                      cloud_model_name=MODEL, timeout_ms=1000,
                                      execution_mode="sync_chunk", camera_map=self.camera_map,
                                      sync_chunk=dict(exec_steps=EXEC_STEPS, **BUDGET)), executor=self)

    def add_node(self, node):
        self.node = node

    def remove_node(self, node):
        if self.node is node:
            self.node = None

    def action(self, action, **args):
        return self.card.dispatch("vla", dict(action=action, **args))

    def start(self, descriptor=DESCRIPTOR):
        return self.action("start", control_interface=deepcopy(descriptor),
                           input_topics=[w["topic"] for w in self.wires], input_bindings=self.wires)

    def run(self):
        handshakes = self.cloud.gets.count("/capabilities")
        calls, commands = len(self.cloud.calls), len(self.commands)
        out = self.start()
        assert out["state"] in ("paused", "loading"), out
        assert out["execution_mode"] == "sync_chunk"
        assert out["capabilities"] == CAPS
        assert out["rate_hz"] == 14
        assert self.node.period == pytest.approx(1 / 14)
        assert self.node.subscriptions.keys() == {*CAMERAS.values(), STATE, READY, RECEIPT}
        self.until(lambda: self.action("info")["state"] == "paused")
        assert self.cloud.gets.count("/capabilities") == handshakes + 1
        assert "/healthz" in self.cloud.gets
        assert self.action("info")["task"] == ""
        self.quiet(calls=calls, commands=commands)
        # Restart must not reuse the prior task; only explicit execute arms it.
        started = self.action("execute", task="grasp the object")
        assert started["state"] == "running" and started["task"] == "grasp the object"

    def until(self, predicate, timeout=2):
        deadline = time.monotonic() + timeout
        while not predicate():
            assert time.monotonic() < deadline, self.action("info")
            self.node.timer()
            time.sleep(0.001)  # Yield to the real HTTP and inference threads.

    def quiet(self, *, calls, commands):
        self.node.timer()
        info = self.action("info")
        assert not info["inference_in_flight"], info
        assert len(self.cloud.calls) == calls and len(self.commands) == commands, info

    @staticmethod
    def after(stamp):
        deadline = time.monotonic() + 2
        while (now := wall_ms()) <= stamp:
            assert time.monotonic() < deadline, "sample wall clock did not advance"
            time.sleep(0.001)
        return now

    def emit(self, topic, **payload):
        return self.node.subscriptions[topic](SimpleNamespace(data=json.dumps(payload)))

    def ready(self, stamp=None, measured=MEASURED, **extra):
        payload = dict(schema=SYNC, kind="state", stamp_ms=stamp or wall_ms(),
                       values=measured, ready=True, stationary=True, holder=None)
        payload.update(extra)
        return self.emit(READY, **payload)

    def receipt(self, command, stamp, status="completed", **extra):
        return self.emit(RECEIPT, schema=SYNC, kind="terminal", stamp_ms=stamp,
                         stationary=True, status=status, **{k: command[k] for k in IDENTITY}, **extra)

    def camera(self, key, stamp, frame):
        sec, ms = divmod(stamp, 1000)
        header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=ms * 1_000_000))
        return self.node.subscriptions[self.cameras[key]](SimpleNamespace(header=header, data=frame, format="jpeg"))

    def state(self, stamp, measured=MEASURED, names=NAMES):
        return self.emit(STATE, stamp_ms=stamp, values=measured, joint_names=names)

    def feed(self, stamp, measured=MEASURED, frames=None):
        for key, frame in (frames or self.first_images).items():
            assert self.camera(key, stamp, frame)
        assert self.state(stamp, measured)
        assert self.ready(stamp, measured)

    def send_prefix(self, start=0, *, count=EXEC_STEPS):
        self.until(lambda: len(self.commands) > start)
        first = self.servo.apply_next()
        for index in range(start + 1, start + count):
            time.sleep(self.node.period)
            assert self.ready(measured=self.servo.measured, stationary=False, holder=first["source"])
            self.node.timer()
            assert len(self.commands) == index + 1, self.action("info")
            self.servo.apply_next()
        return self.commands[start:]

    def complete(self, block, stamp):
        assert self.servo.applied[-EXEC_STEPS:] == [cmd["values"] for cmd in block]
        if not self.servo.stationary:
            return False
        return self.receipt(block[-1], stamp)


@pytest.fixture
def rig(monkeypatch, cloud):
    session = Rig(cloud)

    class Node:
        def __init__(self, _):
            self.subscriptions = {}
            self.subscription_qos = {}

        def get_topic_names_and_types(self):
            return list(session.graph.items())

        def get_publishers_info_by_topic(self, topic):
            assert topic == RECEIPT
            if session.receipt_reliabilities is None:
                raise RuntimeError("simulated graph lookup failure")
            return [SimpleNamespace(qos_profile=SimpleNamespace(reliability=reliability))
                    for reliability in session.receipt_reliabilities]

        def create_subscription(self, _, topic, callback, qos):
            self.subscriptions[topic] = callback
            self.subscription_qos[topic] = qos

        def create_publisher(self, _, topic, qos):
            assert topic == "/actucore/vla/cmd"
            return SimpleNamespace(publish=session.servo.receive)

        def create_timer(self, period, callback):
            self.period, self.timer = period, callback
            return callback

        def destroy_timer(self, _):
            self.timer = None

        def destroy_node(self):
            self.subscriptions.clear()

    qos = SimpleNamespace(QoSProfile=SimpleNamespace,
                          DurabilityPolicy=SimpleNamespace(VOLATILE=0),
                          HistoryPolicy=SimpleNamespace(KEEP_LAST=0),
                          ReliabilityPolicy=SimpleNamespace(BEST_EFFORT="best-effort", RELIABLE="reliable"))
    for name, module in {"rclpy.node": SimpleNamespace(Node=Node), "rclpy.qos": qos,
                         "std_msgs.msg": SimpleNamespace(String=SimpleNamespace),
                         "sensor_msgs.msg": SimpleNamespace(CompressedImage=SimpleNamespace,
                                                            Image=SimpleNamespace)}.items():
        monkeypatch.setitem(sys.modules, name, module)
    yield session
    session.cloud.release.set()
    session.card.stop()


@pytest.mark.parametrize("mapped", [False, True], ids=["declared-keys", "mapped-opaque-ids"])
def test_continuous_three_views_two_full_18d_chunks(rig, cloud, monkeypatch, mapped):
    axes = ("proximal_pitch", "proximal_roll", "proximal_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")
    names = [*(f"{axis}_L_Joint" for axis in axes), "left_gripper",
             *(f"{axis}_R_Joint" for axis in axes), "right_gripper", "head_pitch_Joint", "head_yaw_Joint"]
    groups = [dict(name=name, resource=name, offset=offset, count=count, unit="normalized" if count == 1 else "rad")
              for name, offset, count in [("arm_l", 0, 7), ("gripper_l", 7, 1), ("arm_r", 8, 7),
                                          ("gripper_r", 15, 1), ("head", 16, 2)]]
    descriptor = dict(control_interface="motus.control/1", mode="joint_position", dof=18, joint_names=names,
                      groups=groups, rate=dict(expected_hz=30, max_hz=50, watchdog_ms=200, max_obs_age_ms=5000))
    shapes = {"camera": [480, 640, 3], "camera_left": [480, 848, 3], "camera_right": [480, 848, 3]}
    cloud.caps = dict(schema="motus.vla/1", model="m-" + "a" * 64, ready=True, control_mode="joint_position",
                      state_dim=18, action_dim=18, chunk_size=15, action_horizon=15, control_hz=15, supports_rtc=False,
                      needs_state=True, needs_eef_state=False, n_cameras=3, camera_keys=list(shapes),
                      image_size=0, image_shapes=shapes)
    if mapped:
        cloud.caps.update(state_names=names, action_names=names)
    roles = dict(camera="head", camera_left="left_wrist", camera_right="right_wrist")
    rig.cameras = {key: f"/fixture/{role}/compressed" for key, role in roles.items()}
    rig.wires = [dict(topic=STATE, format="state/joint")]
    mapping = {}
    for key in reversed(roles):  # Neither wiring order nor first arrival identifies a model slot.
        topic = rig.cameras[key]
        camera_id = f"limx/tron2/{roles[key]}" if mapped else key
        if mapped:
            mapping[topic] = dict(camera_id=camera_id, role=roles[key], cam_key=key)
        rig.graph[topic] = ["sensor_msgs/msg/CompressedImage"]
        rig.wires.append(dict(topic=topic, format="image/jpeg", camera_info=dict(
            schema="motus.camera/1", id=camera_id, topic=topic)))
    rig.action("config", execution_mode="continuous", cloud_model_name="", timeout_ms=2000, camera_map=mapping)
    started = rig.start(descriptor)
    assert started["state"] in ("paused", "loading"), started
    assert started["execution_mode"] == "continuous" and started["capabilities"] == cloud.caps
    assert started["rate_hz"] == 15 and rig.node.period == pytest.approx(1 / 15)
    assert rig.card._request_timeout_ms == 2000 and rig.card._provider._infer_timeout == 2.0
    assert rig.node.subscriptions.keys() == {*rig.cameras.values(), STATE}
    rig.until(lambda: rig.action("info")["state"] == "paused")
    info = rig.action("info")
    assert "/healthz" in cloud.gets and info["format"] == "control/joint"
    assert info["control_interface"]["rate"] == descriptor["rate"]

    task = "拿起桌上的蓝色方块放进盒子"
    for block in range(2):
        colors = ("red", "green", "blue") if not block else ("yellow", "cyan", "magenta")
        frames = {key: jpeg(color, (shape[1], shape[0])) for (key, shape), color in zip(shapes.items(), colors)}
        measured = [(axis + block) / 100 for axis in range(18)]
        cloud.actions = [[v + step / 1000 for v in measured] for step in range(15)]
        capture = wall_ms() - 800  # Older than a local policy budget; inside the negotiated 5 s.
        for key in ("camera_left", "camera", "camera_right"):
            assert rig.camera(key, capture, frames[key])
        assert rig.state(capture, measured, names)
        if not block:
            rig.quiet(calls=0, commands=0)
            assert rig.action("execute", task=task)["state"] == "running"
        rig.until(lambda: len(rig.commands) == block * 15 + 1)
        assert len(cloud.calls) == block + 1
        session = cloud.calls[0]["session_id"]
        assert session and cloud.calls[-1] == dict(
            schema="motus.vla/1", model=cloud.caps["model"], session_id=session, seq=block + 1,
            t_capture_ms=capture, prompt=task, state=measured, inference_delay=0,
            images={key: base64.b64encode(frame).decode() for key, frame in frames.items()})
        for step, values in enumerate(cloud.actions):
            if step:
                time.sleep(rig.node.period)
                rig.node.timer()
            command = rig.commands[-1]
            assert command["schema"] == "motus.control/1" and command["mode"] == "joint_position"
            assert command["dof"] == 18 and command["values"] == values and "gripper" not in command
            assert command["seq"] == block * 15 + step + 1 and command["chunk"] == dict(index=step, size=15)
            assert command["ttl_ms"] == 133 and command["obs_stamp_ms"] == capture
            assert "execution_mode" not in command and "chunk_deadline_ms" not in command

    # No new observation: once the original capture expires it cannot start a third request.
    monkeypatch.setattr(rig.card, "_wall_ms", lambda: capture + 5001)
    rig.quiet(calls=2, commands=30)
    assert cloud.gets.count("/capabilities") == 1


@pytest.mark.parametrize(("publishers", "reliability"), [
    (("reliable", "reliable"), "reliable"),
    (("reliable", "best-effort"), "best-effort"),
    ((), "best-effort"),
    (None, "best-effort"),
])
def test_sync_receipt_qos_matches_discovered_publishers(rig, publishers, reliability):
    rig.receipt_reliabilities = publishers
    rig.run()
    receipt = rig.node.subscription_qos[RECEIPT]
    ready = rig.node.subscription_qos[READY]
    assert (receipt.reliability, receipt.depth, receipt.durability) == (reliability, 10, 0)
    assert (ready.reliability, ready.depth, ready.durability) == ("best-effort", 1, 0)


@pytest.mark.parametrize(("bad", "message"), [
    ("7D model", "7 维动作"), ("wrong state name", "state_names and action_names"),
    ("wrong action order", "state_names and action_names"),
    ("undeclared model groups", "action groups on both sides"),
    ("one model group", "分段不同"),
    ("undeclared camera keys", "requires explicit model camera_keys"),
    ("wrong camera key", "camera keys differ"), ("raw image", "expected a compressed image"),
    ("duplicate camera id", "duplicate camera_id"),
    ("extra control wire", "expected a declared state/joint port"),
])
def test_sync_start_refuses_incompatible_model_or_wiring(rig, bad, message):
    if bad == "7D model":
        rig.cloud.caps.update(action_dim=7, action_names=NAMES[:-1])
    elif bad == "wrong state name":
        rig.cloud.caps["state_names"][-1] = "other_gripper"
    elif bad == "wrong action order":
        rig.cloud.caps["action_names"].reverse()
    elif bad == "undeclared model groups":
        rig.cloud.caps.pop("control_groups")
    elif bad == "one model group":
        rig.cloud.caps["control_groups"] = [dict(name="arm", mode="joint_position", offset=0, count=8)]
    elif bad == "undeclared camera keys":
        rig.cloud.caps.pop("camera_keys")
    elif bad == "wrong camera key":
        rig.cloud.caps["camera_keys"][-1] = "overhead_rgb"
    elif bad == "raw image":
        rig.graph[CAMERAS["wrist_rgb"]] = ["sensor_msgs/msg/Image"]
    elif bad == "duplicate camera id":
        rig.wires[1]["camera_info"]["id"] = CAMERA_IDS["top_rgb"]
        rig.camera_map[CAMERAS["wrist_rgb"]]["camera_id"] = CAMERA_IDS["top_rgb"]
    else:
        topic = "/fixture/extra_control"
        rig.graph[topic] = ["std_msgs/msg/String"]
        rig.wires.append(dict(topic=topic, format="control/joint"))
    out = rig.start()
    assert out["state"] == "error" and message in out["message"], out
    assert rig.cloud.gets == ["/capabilities"]
    assert not rig.cloud.calls and not rig.commands and rig.node is None


def assert_block(block, capture, measured):
    assert [cmd["chunk"] for cmd in block] == [dict(index=i, size=EXEC_STEPS) for i in range(EXEC_STEPS)]
    first = block[0]
    assert first["chunk_deadline_ms"] - first["stamp_ms"] == BUDGET["chunk_deadline_ms"]
    for i, cmd in enumerate(block):
        assert cmd["schema"] == "motus.control/1" and cmd["execution_mode"] == "sync_chunk"
        assert cmd["mode"] == "joint_position" and cmd["dof"] == 8
        assert cmd["values"] == ACTIONS[i] and "gripper" not in cmd
        assert cmd["obs_state"] == measured
        assert cmd["obs_stamp_ms"] == capture
        assert cmd["obs_stamps_ns"] == dict(state=capture * 10**6,
                                            images={key: capture * 10**6 for key in CAMERAS})
        assert capture <= cmd["stamp_ms"] < first["chunk_deadline_ms"]
        assert 0 < cmd["ttl_ms"] <= DESCRIPTOR["rate"]["watchdog_ms"]
        assert all(cmd[k] == first[k] for k in (*IDENTITY, "chunk_deadline_ms"))
        assert cmd["seq"] == first["seq"] + i
    assert first["values"][-1] == 1.0 and first["obs_state"][-1] == 0.52
    assert block[-1]["values"][-1] == 0.0


@pytest.mark.parametrize("stale", [*CAMERAS, STATE, READY])
def test_sync_two_chunks_need_terminal_and_strictly_new_samples(rig, stale):
    rig.run()
    first_stamp = wall_ms()
    for key, frame in rig.first_images.items():
        assert rig.camera(key, first_stamp, frame)
    assert rig.ready(first_stamp)
    assert not rig.state(first_stamp, MEASURED[:-1])
    assert not rig.state(first_stamp, names=NAMES[:-1] + ["wrong_gripper"])
    rig.quiet(calls=0, commands=0)
    assert rig.state(first_stamp)
    first = rig.send_prefix()
    assert_block(first, first_stamp, MEASURED)
    rig.quiet(calls=1, commands=10)

    pre_receipt = rig.after(first[-1]["stamp_ms"])
    assert not rig.complete(first, pre_receipt)  # Applying the last target does not settle the plant.
    rig.servo.measure(MEASURED_NEXT, stationary=True)
    measured = rig.servo.measured
    assert measured != rig.servo.applied[-1]
    rig.feed(pre_receipt, measured, rig.next_images)
    rig.quiet(calls=1, commands=10)  # Fresh data is not a terminal receipt.
    terminal_stamp = rig.after(pre_receipt)
    assert rig.complete(first, terminal_stamp)
    next_stamp = rig.after(terminal_stamp)
    # Advance every other modality; this one arrived later but is not strictly newer.
    for key, frame in rig.next_images.items():
        assert rig.camera(key, terminal_stamp if key == stale else next_stamp, frame)
    assert rig.state(terminal_stamp if stale == STATE else next_stamp, MEASURED_NEXT)
    assert rig.ready(terminal_stamp if stale == READY else next_stamp, MEASURED_NEXT)
    rig.quiet(calls=1, commands=10)
    if stale in CAMERAS:
        assert rig.camera(stale, next_stamp, rig.next_images[stale])
    elif stale == STATE:
        assert rig.state(next_stamp, MEASURED_NEXT)
    else:
        assert rig.ready(next_stamp, MEASURED_NEXT)
    second = rig.send_prefix(start=10)
    assert_block(second, next_stamp, measured)
    assert len(rig.servo.applied) == 2 * EXEC_STEPS
    assert rig.servo.measured[-1] == 0.52
    assert second[0]["chunk_id"] > first[-1]["chunk_id"]
    assert second[0]["seq"] > first[-1]["seq"]
    assert len(rig.cloud.calls) == 2
    for seq, (request, stamp, measured, frames) in enumerate(zip(
            rig.cloud.calls, (first_stamp, next_stamp), (MEASURED, MEASURED_NEXT),
            (rig.first_images, rig.next_images)), 1):
        assert request["schema"] == "motus.vla/1" and request["model"] == MODEL
        assert request["seq"] == seq and request["session_id"] == rig.cloud.calls[0]["session_id"]
        assert request["prompt"] == "grasp the object" and request["t_capture_ms"] == stamp
        assert request["state"] == measured and "eef_state" not in request
        assert request["inference_delay"] == 0
        assert {key: base64.b64decode(data) for key, data in request["images"].items()} == frames


def test_sync_accepts_delayed_mid_chunk_abort_and_preserves_clean_reason(rig):
    rig.run()
    rig.feed(wall_ms())
    first, second = rig.send_prefix(count=2)
    assert first["chunk"]["size"] >= 3
    assert first["stamp_ms"] < second["stamp_ms"]
    assert not rig.receipt(first, first["stamp_ms"] - 1, status="aborted", reason="too early")
    assert "too early" not in rig.action("info")["error"]

    reason = " \tservo\r\nstopped \x1b\u202e  " + "x" * 200
    assert rig.receipt(first, first["stamp_ms"], status="aborted", reason=reason)
    info = rig.action("info")
    assert info["sync_phase"] == "blocked" and not info["sync_lease_pending"]
    error = info["error"]
    cleaned = "servo stopped "
    cleaned += "x" * (160 - len(cleaned))
    assert error == f"sync_chunk stopped: downstream aborted ({cleaned})"
    assert error.splitlines() == [error] and "\x1b" not in error and "\u202e" not in error
    rig.feed(rig.after(second["stamp_ms"]), MEASURED_NEXT, rig.next_images)
    assert not rig.receipt(first, first["stamp_ms"], status="aborted", reason="duplicate")
    assert rig.action("resume")["state"] == "error"
    rig.quiet(calls=1, commands=2)
    assert rig.action("info")["error"] == error


@pytest.mark.parametrize("count", [2, EXEC_STEPS], ids=["incomplete", "not-newer"])
def test_sync_completed_requires_all_steps_and_a_newer_stamp(rig, count):
    rig.run()
    rig.feed(wall_ms())
    last = rig.send_prefix(count=count)[-1]
    stamp = rig.after(last["stamp_ms"]) if count == 2 else last["stamp_ms"]
    assert not rig.receipt(last, stamp, reason="rejected completion")
    info = rig.action("info")
    assert info["sync_phase"] == ("executing" if count == 2 else "awaiting_terminal")
    assert info["sync_lease_pending"] and "rejected completion" not in info["error"]
    assert len(rig.commands) == count and len(rig.cloud.calls) == 1
    if count == EXEC_STEPS:
        assert rig.receipt(last, rig.after(stamp))
        assert not rig.action("info")["sync_lease_pending"]


@pytest.mark.parametrize("action", ["pause", "interrupt"])
def test_sync_halt_retires_wire_block_and_aborted_requires_restart(rig, action):
    rig.run()
    rig.feed(wall_ms())
    rig.until(lambda: len(rig.commands) == 1)
    first = rig.commands[0]
    halted = rig.action(action)
    assert halted["state"] == {"pause": "paused", "interrupt": "interrupted"}[action]
    assert halted["chunk_pending"] == 0
    assert rig.action("info")["sync_lease_pending"]
    rig.feed(rig.after(first["stamp_ms"]), MEASURED_NEXT, rig.next_images)
    rig.quiet(calls=1, commands=1)
    assert rig.action("resume")["state"] == "running"
    rig.quiet(calls=1, commands=1)
    assert not rig.receipt(first, wall_ms())  # an incomplete block cannot be completed
    assert rig.receipt(first, wall_ms(), status="aborted")
    assert rig.action("info")["error"] == "sync_chunk stopped: downstream abort or unconfirmed lease"
    assert rig.action("info")["sync_phase"] == "blocked"
    assert not rig.action("info")["sync_lease_pending"]
    assert rig.action("resume")["state"] == "error"
    rig.quiet(calls=1, commands=1)
    assert rig.action("stop")["state"] == "idle" and rig.node is None
    rig.run()
    rig.feed(rig.after(first["stamp_ms"]), MEASURED_NEXT, rig.next_images)
    rig.until(lambda: len(rig.commands) == 2)
    newest = rig.commands[-1]
    assert newest["session_id"] != first["session_id"] and newest["chunk"]["index"] == 0


@pytest.mark.parametrize("state_now,ready_now,admitted", [
    (0.56, 0.56, True), (0.58, 0.58, False), (0.58, 0.52, False),
])
def test_sync_inflight_anchor_checks_gripper_drift_against_measurement(rig, state_now, ready_now, admitted):
    rig.cloud.release.clear()
    rig.run()
    capture = wall_ms()
    rig.feed(capture)
    rig.until(rig.cloud.arrived.is_set)
    now = rig.after(capture)
    assert rig.state(now, [*MEASURED[:7], state_now])
    assert rig.ready(now, [*MEASURED[:7], ready_now])
    rig.cloud.release.set()
    if admitted:
        rig.until(lambda: len(rig.commands) == 1)
        assert rig.commands[0]["obs_state"] == MEASURED
        assert rig.commands[0]["obs_stamp_ms"] == capture
        assert rig.commands[0]["values"] == ACTIONS[0]
    else:
        rig.until(lambda: rig.commands or rig.action("info")["error"])
        assert not rig.commands, "published a chunk despite measured gripper drift"
        assert "drift" in rig.action("info")["error"]


@pytest.mark.parametrize("first_lane", ["state", "ready"])
def test_sync_split_feedback_drops_inflight_chunk_then_recovers(rig, first_lane):
    rig.cloud.release.clear()
    rig.run()
    capture = wall_ms()
    rig.feed(capture)
    rig.until(rig.cloud.arrived.is_set)

    # Same measurement, arriving on one DDS lane before the other. Even this
    # sub-budget difference is not a match between current state and ready.
    measured = [*MEASURED[:7], 0.54]
    fresh = rig.after(capture)
    early, late = (rig.state, rig.ready) if first_lane == "state" else (rig.ready, rig.state)
    assert early(fresh, measured)
    for key, frame in rig.next_images.items():
        assert rig.camera(key, fresh, frame)
    rig.cloud.release.set()
    rig.until(lambda: rig.commands or rig.action("info")["error"])
    assert not rig.commands
    assert "state/joint, ready" in rig.action("info")["error"]
    rig.quiet(calls=1, commands=0)

    assert late(fresh, measured)
    rig.until(lambda: len(rig.commands) == 1)
    assert len(rig.cloud.calls) == 2
    old_request, new_request = rig.cloud.calls
    assert (old_request["t_capture_ms"], old_request["state"]) == (capture, MEASURED)
    assert (new_request["t_capture_ms"], new_request["state"]) == (fresh, measured)
    assert new_request["seq"] == old_request["seq"] + 1
    first = rig.commands[0]
    assert first["chunk"]["index"] == 0
    assert (first["obs_stamp_ms"], first["obs_state"]) == (fresh, measured)
    assert first["values"][-1] == 1.0


def test_sync_rejects_http_chunk_without_gripper_axis(rig):
    rig.cloud.actions = [row[:-1] for row in ACTIONS]
    rig.run()
    rig.feed(wall_ms())
    rig.until(lambda: "wrong width" in rig.action("info")["error"])
    assert rig.cloud.arrived.is_set() and not rig.commands


def test_sync_missing_terminal_at_chunk_deadline_latches_block(rig, monkeypatch):
    rig.run()
    rig.feed(wall_ms())
    block = rig.send_prefix()
    last = block[-1]
    assert rig.action("info")["sync_phase"] == "awaiting_terminal"
    # Advance only the card's clock; the HTTP client and server stay real-time.
    expired = last["chunk_deadline_ms"] + 1
    mono = time.monotonic() + BUDGET["chunk_deadline_ms"] / 1000
    monkeypatch.setattr(vla, "time", SimpleNamespace(time=lambda: (expired + 0.25) / 1000,
                                                     monotonic=lambda: mono))
    # execute, not a timer tick or info(), must detect the expired lease.
    out = rig.action("execute", task="move to a new target")
    assert out["state"] == "error" and out["sync_phase"] == "blocked", out
    assert out["task"] == "move to a new target" and out["topic"] == "/actucore/vla/cmd"
    assert out["message"] == (
        "sync_chunk is blocked; require verified terminal and explicit restart or reset_sync(confirm_stopped=true)"
    )
    info = rig.action("info")
    assert info["state"] == "paused" and info["task"] == "grasp the object"
    assert info["sync_phase"] == "blocked" and info["sync_lease_pending"]
    rig.feed(expired, MEASURED_NEXT, rig.next_images)
    rig.quiet(calls=1, commands=EXEC_STEPS)
    assert not rig.receipt(last, last["stamp_ms"] + 1)  # Already late, despite its wire stamp.
    assert rig.action("resume")["state"] == "error"
    rig.quiet(calls=1, commands=EXEC_STEPS)


def test_sync_http_timeout_drops_late_action_chunk(rig):
    rig.cloud.release.clear()
    rig.run()
    started = time.monotonic()
    rig.feed(wall_ms())
    rig.until(rig.cloud.arrived.is_set)
    assert rig.action("info")["inference_in_flight"] and not rig.commands
    rig.until(lambda: (info := rig.action("info"))["error"] and not info["inference_in_flight"], timeout=7)
    error = rig.action("info")["error"].lower()
    assert "timeout" in error or "budget" in error, error
    assert time.monotonic() - started >= 4.9
    rig.cloud.release.set()
    assert rig.cloud.response_attempted.wait(2)
    rig.quiet(calls=1, commands=0)
