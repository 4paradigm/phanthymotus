"""Visible speaker events from JPEG, mono PCM and optional playback telemetry."""
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from uuid import uuid4

TOPIC = "/perception/avspeaker/events"
SCHEMA = "motus.visible_speaker/1"
PLAYBACK_SCHEMA = "motus.playback_level/1"
PLAYBACK_THRESHOLD_S16 = 50  # raw RMS sample counts, not dBFS
FORMATS = {"image/jpeg": "video", "audio/pcm-16k": "audio", "data/json": "reference"}


def resolve(args, graph):
    topics = list(args.get("input_topics") or [])
    if args.get("input_topic"):
        topics.append(args["input_topic"])
    bindings = args.get("input_bindings") or {}
    if isinstance(bindings, dict):
        bindings = bindings.get("bindings") or bindings.get("inputs") or bindings
    if isinstance(bindings, list):
        bindings = {b["topic"]: b for b in bindings}
    types = {"sensor_msgs/msg/CompressedImage": "video", "audio_msgs/msg/AudioChunk": "audio",
             "std_msgs/msg/String": "reference"}
    roles = {}
    for topic in dict.fromkeys(topics):
        entry = bindings.get(topic, {})
        fmt = entry if isinstance(entry, str) else entry.get("format")
        if fmt == "data/json" and isinstance(entry, dict) and entry.get("schema") not in (None, PLAYBACK_SCHEMA):
            role = None
        else:
            role = FORMATS.get(fmt)
        available = graph.get(topic, [])
        if not role and fmt != "data/json" and len(available) == 1:
            role = types.get(available[0])
        if not role or role in roles or topic == TOPIC:
            raise ValueError("Connect one JPEG, one mono PCM and optionally one playback level")
        roles[role] = topic
    if not {"audio", "video"} <= roles.keys():
        raise ValueError("JPEG and mono 16 kHz PCM are required")
    return roles


class Inputs:
    def __init__(self, reference):
        self.reference = reference
        self.audio = deque(maxlen=16)
        self.levels = deque(maxlen=24)
        self.video = None
        self.lock = threading.Lock()

    def receive(self, role, msg):
        with self.lock:
            try:
                if role == "reference":
                    obj = json.loads(msg.data)
                    stamp, value = obj["timestamp"], obj["rms_s16"]
                    if (obj["schema"] != PLAYBACK_SCHEMA or obj.get("unit", "s16") != "s16"
                            or type(value) not in (int, float)
                            or type(stamp) not in (int, float) or not 0 <= value <= 32768
                            # .05 earliness: a producer clock 30 ms fast must
                            # not drop 100% of frames (0 tolerance rejects any
                            # positive offset).
                            or not -.05 <= time.time() - stamp <= .3):
                        raise ValueError()
                    self.levels.append((stamp, value))
                    return
                ts = msg.header.stamp
                stamp = ts.sec + ts.nanosec * 1e-9
                if not -.05 <= time.time() - stamp <= .3:
                    raise ValueError()
                if role == "audio":
                    if msg.format != "audio/pcm-16k" or not 0 < len(msg.data) <= 6400 or len(msg.data) % 2:
                        raise ValueError()
                    if self.audio and not 0 < stamp - self.audio[-1][0] <= .10:
                        self.audio.clear()
                    self.audio.append((stamp, bytes(msg.data)))
                elif 0 < len(msg.data) <= 4194304:
                    self.video = (stamp, bytes(msg.data))
                else:
                    raise ValueError()
            except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
                if role == "audio":
                    self.audio.clear()
                elif role == "reference":
                    self.levels.clear()
                else:
                    self.video = None

    def pair(self, now):
        with self.lock:
            if not self.video or not self.audio:
                return None
            stamp, jpeg = self.video
            end = self.audio[-1][0]
            if not (-.05 <= now - stamp < .20 and -.05 <= now - end < .11 and abs(end-stamp) < .1):
                return None
            if self.reference and (not self.levels or abs(end-self.levels[-1][0]) > .07):
                return None
            pcm = b"".join(chunk for t, chunk in self.audio if end - t <= .15)
            if len(pcm) < 3200:
                return None
            playback = any(v >= PLAYBACK_THRESHOLD_S16 for t, v in self.levels if now-t <= .3)
            return stamp, jpeg, pcm[-3200:], playback, min(end, stamp)


class AVSpeakerPlugin:
    PREFIX = "avspeaker"

    def __init__(self, cfg, executor):
        self.executor = executor
        self.lock = threading.Lock()
        self.node = None
        self.proc = None
        self.worker = None
        self.state = {"state": "idle"}

    def get_tools(self):
        return [{"name": self.PREFIX, "type": "processor", "multiInstance": False,
                 "description": "结合人声、唇动及可选回放电平，输出当前可见发言人横坐标",
                 "inputSchema": {"type": "object", "required": ["action"], "properties": {
                     "action": {"type": "string", "enum": ["start", "info", "stop"]}}},
                 "topic_in": [
                     {"format": "image/jpeg", "desc": "video"},
                     {"format": "audio/pcm-16k", "desc": "audio"},
                     {"format": "data/json", "schema": PLAYBACK_SCHEMA, "desc": PLAYBACK_SCHEMA},
                 ],
                 "topic_out": [{"topic": TOPIC, "format": "data/json", "schema": SCHEMA, "desc": SCHEMA}]}]

    def dispatch(self, name, args):
        with self.lock:
            if args.get("action") == "stop":
                self._close()
            elif args.get("action") == "start" and self.state.get("state") == "error":
                self._close()
            if args.get("action") == "start" and self.node is None:
                try:
                    self._start(args)
                except Exception as exc:
                    self._close()
                    self.state = {"state": "error", "error": str(exc)}
            return dict(self.state, topic_out=self.get_tools()[0]["topic_out"])

    def _start(self, args):
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from std_msgs.msg import String
        from audio_msgs.msg import AudioChunk
        from sensor_msgs.msg import CompressedImage

        self.node = node = Node("avspeaker")
        deadline = time.monotonic() + 1.
        while True:
            try:
                roles = resolve(args, dict(node.get_topic_names_and_types()))
                break
            except ValueError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.05)
        inputs = Inputs("reference" in roles)
        pub = node.create_publisher(String, TOPIC, 1)
        for role, topic in roles.items():
            cls = {"audio": AudioChunk, "video": CompressedImage, "reference": String}[role]
            node.create_subscription(cls, topic, lambda m, r=role: inputs.receive(r, m),
                                     qos_profile_sensor_data)
        # Uses the Jetson image's CPython 3.10 paired with isolated wheels in /opt/avspeaker.
        self.proc = subprocess.Popen(
            ["/usr/bin/python3", "-S", "-u", str(Path(__file__).with_name("worker.py"))],
            env={**os.environ, "PYTHONPATH": "/opt/avspeaker", "GLOG_minloglevel": "2"},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.executor.add_node(node)
        self.done = threading.Event()
        self.state = {"state": "starting", "reference": inputs.reference}
        self.worker = threading.Thread(target=self._loop, args=(inputs, pub, String), daemon=True)
        self.worker.start()

    def _loop(self, inputs, pub, message):
        proc, done = self.proc, self.done
        try:
            if proc.stdout.readline() != b"ready\n":
                raise RuntimeError("AV inference unavailable")
            last, previous = 0., 0.
            epoch = uuid4().hex
            self.state = {"state": "running", "reference": inputs.reference}
            while not done.wait(.02):
                pair = inputs.pair(time.time())
                if pair is None:
                    continue
                stamp, jpeg, pcm, playback, observed = pair
                if stamp <= last or observed <= previous:
                    continue
                last, previous = stamp, observed
                proc.stdin.write(json.dumps([stamp, len(jpeg), playback]).encode()+b"\n"+pcm+jpeg)
                proc.stdin.flush()
                result = json.loads(proc.stdout.readline())
                if done.is_set() or not -.05 <= time.time() - observed <= .25:
                    continue
                event = dict(result, schema=SCHEMA, timestamp=observed, reference=inputs.reference,
                             track_epoch=epoch)
                pub.publish(message(data=json.dumps(event, allow_nan=False)))
                self.state = dict(event, state="running")
        except Exception as exc:
            if not done.is_set():
                self.state = {"state": "error", "error": str(exc)}

    def stop(self):
        with self.lock:
            self._close()

    shutdown = stop

    def _close(self):
        if self.proc:
            if self.worker:
                self.done.set()
            if self.proc.poll() is None:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            if self.worker and self.worker.ident is not None:
                self.worker.join()
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc = self.worker = None
        if self.node:
            self.executor.remove_node(self.node)
            self.node.destroy_node()
            self.node = None
        self.state = {"state": "idle"}
