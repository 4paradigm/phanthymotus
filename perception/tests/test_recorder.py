"""Unit tests for the v2 recorder card (storage, ROS discovery, plugin lifecycle).

To also run the real ROS 2 rosbag2 (sqlite3) round-trip test on a ROS host:
    python3 -m pytest --noconftest perception/tests/test_recorder.py
"""

from __future__ import annotations

import asyncio
import errno
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import threading
import types
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.recorder import RecorderPlugin, ros_sub, storage


# ── Fake rosbag2 writer for ROS-free unit tests ───────────────────────────────


class _FakeBagWriter:
    def __init__(self, bag_dir: Path):
        self.bag_dir = bag_dir
        self.bag_dir.mkdir(parents=True, exist_ok=True)
        self.topics: dict[str, tuple[str, str]] = {}
        self.messages: list[tuple[str, bytes, int]] = []
        self.closed = False

    def create_topic(self, topic: str, ros_type: str, qos_yaml: str = "") -> None:
        self.topics[topic] = (ros_type, qos_yaml)

    def write(self, topic: str, raw: bytes, ts: int) -> None:
        self.messages.append((topic, raw, ts))

    def close(self) -> None:
        self.closed = True
        (self.bag_dir / "metadata.yaml").write_text(
            f"storage_identifier: sqlite3\nmessage_count: {len(self.messages)}\n",
            encoding="utf-8",
        )
        db_path = self.bag_dir / "bag_0.db3"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT)")
        conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)")
        id_by_name = {}
        for idx, (name, (ros_type, _)) in enumerate(self.topics.items(), start=1):
            conn.execute("INSERT INTO topics VALUES (?, ?, ?)", (idx, name, ros_type))
            id_by_name[name] = idx
        for idx, (name, raw, ts) in enumerate(self.messages, start=1):
            conn.execute("INSERT INTO messages VALUES (?, ?, ?, ?)", (idx, id_by_name[name], ts, raw))
        conn.commit()
        conn.close()


@pytest.fixture
def fake_bag(monkeypatch):
    writers: list[_FakeBagWriter] = []

    def _open(bag_dir: Path):
        w = _FakeBagWriter(bag_dir)
        writers.append(w)
        return w

    def _reg(writer: _FakeBagWriter, topic: str, ros_type: str, qos_yaml: str = ""):
        writer.create_topic(topic, ros_type, qos_yaml)

    monkeypatch.setattr(storage, "_open_bag_writer", _open)
    monkeypatch.setattr(storage, "_register_bag_topic", _reg)
    return writers


class _FakeExecutor:
    def __init__(self):
        self.nodes = []

    def add_node(self, node):
        self.nodes.append(node)

    def remove_node(self, node):
        if node in self.nodes:
            self.nodes.remove(node)


class _FakeRecorderNode:
    def __init__(self, topics, on_message, on_status, initial=None):
        self.topics = list(topics)
        self.on_message = on_message
        self.on_status = on_status
        self.closed = False
        self.destroyed = False
        self._statuses = dict(initial or {})

    def statuses(self):
        return {t: dict(st) for t, st in self._statuses.items()}

    def emit_status(self, topic: str, status: dict):
        self._statuses[topic] = dict(status)
        self.on_status(self, topic, status)

    def emit_message(self, topic: str, raw: bytes, ts: int):
        self.on_message(self, topic, raw, ts)

    def close(self):
        self.closed = True

    def destroy_node(self):
        self.destroyed = True


# ── Storage tests ─────────────────────────────────────────────────────────────


def test_episode_save_packages_zip_with_manifest_and_bag(fake_bag, tmp_path):
    cam_info = {
        "/cam/head": {
            "schema": "motus.camera/1",
            "topic": "/cam/head",
            "id": "head_rgb",
            "width": 640,
            "height": 480,
        }
    }
    ep = storage.Episode(
        tmp_path,
        "pick up the cube",
        ["/cam/head", "/cam/wrist", "/joints", "/silent"],
        camera_info=cam_info,
    )
    ep.bind_topic("/cam/head", "sensor_msgs/msg/CompressedImage")
    ep.bind_topic("/cam/wrist", "sensor_msgs/msg/CompressedImage")
    ep.bind_topic("/joints", "std_msgs/msg/String")

    assert ep.write("/cam/head", b"\xff\xd8head1", 1000)
    assert ep.write("/cam/wrist", b"\xff\xd8wrist1", 1010)
    assert ep.write("/joints", b"joints-cdr", 1020)

    zip_path = Path(ep.save())
    assert zip_path.exists()
    assert zip_path.name == f"record-{ep.episode_id}.zip"
    assert list(tmp_path.glob(".staging-*")) == []

    with zipfile.ZipFile(zip_path) as zf:
        assert set(zf.namelist()) == {"manifest.json", "metadata.yaml", "bag_0.db3"}
        assert zf.getinfo("bag_0.db3").compress_type == zipfile.ZIP_STORED
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["schema_version"] == 1
        assert manifest["task"] == "pick up the cube"
        assert manifest["storage_format"] == "rosbag2-sqlite3"
        assert manifest["total_written"] == 3
        assert manifest["total_dropped"] == 0

        by_topic = {row["topic"]: row for row in manifest["topics"]}
        assert by_topic["/cam/head"]["ros_type"] == "sensor_msgs/msg/CompressedImage"
        assert by_topic["/cam/head"]["camera_info"]["id"] == "head_rgb"
        assert by_topic["/cam/head"]["written"] == 1
        assert by_topic["/cam/wrist"]["written"] == 1
        assert by_topic["/joints"]["written"] == 1
        assert by_topic["/silent"]["ros_type"] is None
        assert by_topic["/silent"]["written"] == 0


def test_episode_discard_cleans_staging_without_zip(fake_bag, tmp_path):
    ep = storage.Episode(tmp_path, "", ["/joints"])
    ep.bind_topic("/joints", "std_msgs/msg/String")
    ep.write("/joints", b"abc", 100)
    ep.discard()
    assert list(tmp_path.iterdir()) == []


def test_episode_queue_backpressure_counts_drops(fake_bag, tmp_path):
    ep = storage.Episode(tmp_path, "", ["/cam"], queue_size=2, queue_bytes=8)
    ep.bind_topic("/cam", "sensor_msgs/msg/CompressedImage")
    # Oversized payload exceeds queue_bytes immediately without blocking
    assert ep.write("/cam", b"0123456789", 100) is False
    assert ep.write("/cam", b"1234", 200) is True
    ep.save()
    stats = ep.stats()
    assert stats["topics"]["/cam"]["received"] == 2
    assert stats["topics"]["/cam"]["written"] == 1
    assert stats["topics"]["/cam"]["dropped"] == 1


def test_same_second_episodes_get_distinct_zip_names(fake_bag, tmp_path, monkeypatch):
    monkeypatch.setattr(storage.time, "time_ns", lambda: 1_700_000_000_000_000_000)
    ep1 = storage.Episode(tmp_path, "first", ["/a"])
    p1 = Path(ep1.save())
    ep2 = storage.Episode(tmp_path, "second", ["/a"])
    p2 = Path(ep2.save())
    assert p1 != p2
    assert p1.exists() and p2.exists()


def test_cleanup_orphans_removes_staging_and_tmp_preserves_completed_zips(fake_bag, tmp_path):
    orphan_staging = tmp_path / ".staging-20260101T000000Z"
    (orphan_staging / "bag").mkdir(parents=True)
    (orphan_staging / "bag" / "bag_0.db3").write_bytes(b"partial-db")
    orphan_tmp = tmp_path / ".record-20260101T000000Z-abc123.zip.tmp"
    orphan_tmp.write_bytes(b"partial-zip")
    non_plugin_staging = tmp_path / ".staging-custom-user-dir"
    non_plugin_staging.mkdir()
    recovery_dir = tmp_path / "unsaved-20260101T000001Z"
    recovery_dir.mkdir()
    completed_zip = tmp_path / "record-20260101T000000Z.zip"
    completed_zip.write_bytes(b"completed-zip")
    unrelated = tmp_path / "notes.txt"
    unrelated.write_text("keep me", encoding="utf-8")

    # Active episode holds an exclusive flock on its staging dir (.lock).
    active_ep = storage.Episode(tmp_path, "active recording", ["/cam"])
    active_ep.bind_topic("/cam", "std_msgs/msg/String")
    assert active_ep.write("/cam", b"live-frame", 1000)

    # Another RecorderPlugin startup sharing the same data_dir must clean unlocked
    # stale staging/tmp entries while leaving the active locked staging dir intact.
    RecorderPlugin({"data_dir": str(tmp_path)}, _FakeExecutor())

    assert not orphan_staging.exists()
    assert not orphan_tmp.exists()
    assert active_ep._staging.is_dir()
    assert non_plugin_staging.is_dir()
    assert recovery_dir.is_dir()
    assert completed_zip.exists() and completed_zip.read_bytes() == b"completed-zip"
    assert unrelated.exists() and unrelated.read_text(encoding="utf-8") == "keep me"

    # Active episode can still save cleanly afterwards.
    saved = Path(active_ep.save())
    assert saved.exists()


@pytest.mark.parametrize("fail_point", ["manifest", "mkstemp"])
def test_episode_save_enospc_during_manifest_or_mkstemp_preserves_across_restart(
    fake_bag, tmp_path, monkeypatch, fail_point
):
    ep = storage.Episode(tmp_path, f"enospc-{fail_point}", ["/cam"])
    ep.bind_topic("/cam", "std_msgs/msg/String")
    assert ep.write("/cam", b"payload-bytes", 1000)

    if fail_point == "manifest":
        orig_write_bytes = Path.write_bytes

        def _enospc_manifest(self, data):
            if self.name == "manifest.json":
                raise OSError(errno.ENOSPC, "No space left on device")
            return orig_write_bytes(self, data)

        monkeypatch.setattr(Path, "write_bytes", _enospc_manifest)
    else:
        def _enospc_mkstemp(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(storage.tempfile, "mkstemp", _enospc_mkstemp)

    with pytest.raises(OSError) as exc_info:
        ep.save()
    assert exc_info.value.errno == errno.ENOSPC

    recovery_dir = tmp_path / f"unsaved-{ep.episode_id}"
    assert ep.stats()["state"] == "error"
    assert ep._staging == recovery_dir
    assert recovery_dir.is_dir()
    assert (recovery_dir / "bag" / "bag_0.db3").is_file()
    assert list(tmp_path.glob(".staging-*")) == []
    assert list(tmp_path.glob("record-*.zip")) == []
    assert list(tmp_path.glob(".record-*.zip.tmp")) == []

    # Cross-restart survival: startup cleanup must NOT remove recovery dir.
    RecorderPlugin({"data_dir": str(tmp_path)}, _FakeExecutor())
    assert recovery_dir.is_dir()
    assert (recovery_dir / "bag" / "bag_0.db3").is_file()


def test_cancel_during_blocked_fsync_aborts_before_replace(fake_bag, tmp_path, monkeypatch):
    ep = storage.Episode(tmp_path, "cancel in fsync", ["/cam"])
    ep.bind_topic("/cam", "std_msgs/msg/String")
    assert ep.write("/cam", b"payload-bytes", 1000)

    entered_fsync = threading.Event()
    allow_fsync_return = threading.Event()
    orig_fsync = os.fsync

    def _blocking_fsync(fd):
        entered_fsync.set()
        assert allow_fsync_return.wait(timeout=5)
        return orig_fsync(fd)

    monkeypatch.setattr(storage.os, "fsync", _blocking_fsync)

    outcome = {}

    def _run_save():
        try:
            outcome["path"] = ep.save()
        except Exception as exc:
            outcome["error"] = exc

    t = threading.Thread(target=_run_save)
    t.start()
    assert entered_fsync.wait(timeout=5)

    # Cancel arrives while fsync() is blocked; publish must abort before os.replace().
    ep.cancel()
    allow_fsync_return.set()
    t.join(timeout=5)
    assert not t.is_alive()
    assert isinstance(outcome.get("error"), RuntimeError)
    assert "取消" in str(outcome["error"])
    assert ep.stats()["state"] == "cancelled"
    assert list(tmp_path.glob("record-*.zip")) == []
    assert list(tmp_path.glob(".record-*.zip.tmp")) == []
    assert list(tmp_path.glob(".staging-*")) == []


def test_second_plugin_startup_during_blocked_fsync_does_not_break_save(
    fake_bag, tmp_path, monkeypatch
):
    ep = storage.Episode(tmp_path, "concurrent startup during fsync", ["/cam"])
    ep.bind_topic("/cam", "std_msgs/msg/String")
    assert ep.write("/cam", b"payload-bytes", 1000)

    entered_fsync = threading.Event()
    allow_fsync_return = threading.Event()
    orig_fsync = os.fsync

    def _blocking_fsync(fd):
        entered_fsync.set()
        assert allow_fsync_return.wait(timeout=5)
        return orig_fsync(fd)

    monkeypatch.setattr(storage.os, "fsync", _blocking_fsync)

    outcome = {}

    def _run_save():
        try:
            outcome["path"] = ep.save()
        except Exception as exc:
            outcome["error"] = exc

    t = threading.Thread(target=_run_save)
    t.start()
    assert entered_fsync.wait(timeout=5)

    # Temp ZIP lives inside the locked staging dir, NOT top-level output_dir.
    assert list(tmp_path.glob(".record-*.zip.tmp")) == []
    assert len(list(ep._staging.glob(".record-*.zip.tmp"))) == 1

    # Starting a second RecorderPlugin sharing tmp_path must NOT delete the temp ZIP or staging dir.
    RecorderPlugin({"data_dir": str(tmp_path)}, _FakeExecutor())
    assert len(list(ep._staging.glob(".record-*.zip.tmp"))) == 1

    allow_fsync_return.set()
    t.join(timeout=5)
    assert not t.is_alive()
    assert "error" not in outcome
    saved = Path(outcome["path"])
    assert saved.exists()
    with zipfile.ZipFile(saved) as zf:
        assert set(zf.namelist()) == {"manifest.json", "metadata.yaml", "bag_0.db3"}


def test_episode_save_insufficient_disk_space_preserves_staging_across_restart(
    fake_bag, tmp_path, monkeypatch
):
    ep = storage.Episode(tmp_path, "low disk check", ["/cam"])
    ep.bind_topic("/cam", "std_msgs/msg/String")
    assert ep.write("/cam", b"payload-bytes", 1000)

    # Free space smaller than 64 MiB safety margin must abort before zipping.
    low_free = storage._DISK_SAFETY_MARGIN_BYTES - 1024
    monkeypatch.setattr(
        storage.shutil,
        "disk_usage",
        lambda _path: shutil._ntuple_diskusage(1024**3, 1024**3 - low_free, low_free),
    )

    with pytest.raises(RuntimeError, match="磁盘剩余空间不足"):
        ep.save()

    assert ep.stats()["state"] == "error"
    recovery_dir = tmp_path / f"unsaved-{ep.episode_id}"
    assert ep._staging == recovery_dir
    assert recovery_dir.is_dir()
    assert (recovery_dir / "bag" / "bag_0.db3").is_file()
    assert list(tmp_path.glob(".staging-*")) == []
    assert list(tmp_path.glob("record-*.zip")) == []
    assert list(tmp_path.glob(".record-*.zip.tmp")) == []

    # Cross-restart safety: a fresh RecorderPlugin startup must NOT delete recovery data.
    RecorderPlugin({"data_dir": str(tmp_path)}, _FakeExecutor())
    assert recovery_dir.is_dir()
    assert (recovery_dir / "bag" / "bag_0.db3").is_file()


def test_record_waits_for_concurrent_start_rebind_and_uses_new_topology(
    fake_bag, tmp_path, monkeypatch
):
    rebind_entered = threading.Event()
    allow_rebind_finish = threading.Event()
    nodes = []

    def _open_node(topics, on_msg, on_st):
        if topics == ["/new"]:
            rebind_entered.set()
            assert allow_rebind_finish.wait(timeout=5)
        initial = {t: {"subscription_status": "subscribed", "ros_type": "std_msgs/msg/String"} for t in topics}
        node = _FakeRecorderNode(topics, on_msg, on_st, initial=initial)
        nodes.append(node)
        return node

    monkeypatch.setattr("plugins.recorder.plugin.open_recorder_node", _open_node)
    plugin = RecorderPlugin({"data_dir": str(tmp_path)}, _FakeExecutor())
    plugin.dispatch("recorder", {"action": "start", "input_topic": "/old"})

    rebind_res = {}
    record_res = {}

    def _run_rebind():
        rebind_res["info"] = plugin.dispatch("recorder", {"action": "start", "input_topic": "/new"})

    def _run_record():
        record_res["rec"] = plugin.dispatch("recorder", {"action": "record", "task": "after rebind"})

    t_rebind = threading.Thread(target=_run_rebind)
    t_rebind.start()
    assert rebind_entered.wait(timeout=5)

    t_record = threading.Thread(target=_run_record)
    t_record.start()
    # Give _record a moment to block on _node_lock before releasing _start.
    threading.Event().wait(0.05)
    assert t_record.is_alive()

    allow_rebind_finish.set()
    t_rebind.join(timeout=5)
    t_record.join(timeout=5)
    assert not t_rebind.is_alive() and not t_record.is_alive()
    assert [row["topic"] for row in rebind_res["info"]["topic_in"]] == ["/new"]
    assert record_res["rec"]["state"] == "recording"
    assert record_res["rec"]["topics"] == ["/new"]
    plugin.dispatch("recorder", {"action": "discard"})


def test_save_async_does_not_block_event_loop(fake_bag, tmp_path, monkeypatch):
    nodes = []
    entered_zip = threading.Event()
    allow_zip_continue = threading.Event()

    def _open_node(topics, on_msg, on_st):
        initial = {"/cam": {"subscription_status": "subscribed", "ros_type": "std_msgs/msg/String"}}
        node = _FakeRecorderNode(topics, on_msg, on_st, initial=initial)
        nodes.append(node)
        return node

    orig_write_zip = storage._write_zip_cancellable

    def _slow_zip(zf, src, arcname, cancelled):
        entered_zip.set()
        assert allow_zip_continue.wait(timeout=5)
        return orig_write_zip(zf, src, arcname, cancelled)

    monkeypatch.setattr("plugins.recorder.plugin.open_recorder_node", _open_node)
    monkeypatch.setattr(storage, "_write_zip_cancellable", _slow_zip)

    plugin = RecorderPlugin({"data_dir": str(tmp_path)}, _FakeExecutor())
    plugin.dispatch("recorder", {"action": "start", "input_topic": "/cam"})
    plugin.dispatch("recorder", {"action": "record", "task": "async save"})
    nodes[-1].emit_message("/cam", b"frame-1", 1000)

    async def _run():
        save_task = asyncio.create_task(plugin.save_async())
        ticks = 0
        while not entered_zip.is_set():
            await asyncio.sleep(0.01)
            ticks += 1
        # Event loop remains responsive while ZIP packaging is blocked in worker thread.
        await asyncio.sleep(0.01)
        ticks += 1
        allow_zip_continue.set()
        res = await save_task
        return res, ticks

    result, ticks = asyncio.run(_run())
    assert ticks >= 1
    assert result["state"] == "saved"
    assert Path(result["path"]).exists()


# ── ROS discovery tests ───────────────────────────────────────────────────────


def test_ros_sub_discovers_late_publisher_conflicts_and_qos(monkeypatch):
    class _Policy:
        RELIABLE = "RELIABLE"
        BEST_EFFORT = "BEST_EFFORT"
        TRANSIENT_LOCAL = "TRANSIENT_LOCAL"
        VOLATILE = "VOLATILE"
        KEEP_LAST = "KEEP_LAST"

    class _QoSProfile:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class _Timer:
        def __init__(self, cb):
            self.cb = cb
            self.canceled = False

        def cancel(self):
            self.canceled = True

    graph = {
        "/cam": ["sensor_msgs/msg/CompressedImage"],
        "/conflict": ["std_msgs/msg/String", "std_msgs/msg/Int32"],
        "/missing_pkg": ["custom_msgs/msg/Unknown"],
    }
    pubs = {
        "/cam": [types.SimpleNamespace(qos_profile=types.SimpleNamespace(
            reliability=_Policy.BEST_EFFORT, durability=_Policy.VOLATILE
        ))],
        "/late": [types.SimpleNamespace(qos_profile=types.SimpleNamespace(
            reliability=_Policy.RELIABLE, durability=_Policy.TRANSIENT_LOCAL
        ))],
    }

    class _BaseNode:
        def __init__(self, name):
            self.name = name
            self.created_subs = {}
            self.timers = []

        def create_timer(self, period, cb):
            t = _Timer(cb)
            self.timers.append(t)
            return t

        def get_topic_names_and_types(self):
            return list(graph.items())

        def get_publishers_info_by_topic(self, topic):
            return pubs.get(topic, [])

        def create_subscription(self, msg_cls, topic, cb, qos, raw=False):
            self.created_subs[topic] = (msg_cls, cb, qos, raw)
            return (topic, cb)

    fake_rclpy_node = types.ModuleType("rclpy.node")
    fake_rclpy_node.Node = _BaseNode
    fake_rclpy_qos = types.ModuleType("rclpy.qos")
    fake_rclpy_qos.QoSProfile = _QoSProfile
    fake_rclpy_qos.ReliabilityPolicy = _Policy
    fake_rclpy_qos.DurabilityPolicy = _Policy
    fake_rclpy_qos.HistoryPolicy = _Policy
    fake_rosidl = types.ModuleType("rosidl_runtime_py.utilities")

    get_message_calls: list[str] = []

    def _get_message(ros_type: str):
        get_message_calls.append(ros_type)
        if ros_type.startswith("custom_msgs/"):
            raise ModuleNotFoundError("no custom_msgs")
        return f"MSG<{ros_type}>"

    fake_rosidl.get_message = _get_message

    monkeypatch.setitem(sys.modules, "rclpy.node", fake_rclpy_node)
    monkeypatch.setitem(sys.modules, "rclpy.qos", fake_rclpy_qos)
    monkeypatch.setitem(sys.modules, "rosidl_runtime_py.utilities", fake_rosidl)

    received = []
    statuses = {}
    node = ros_sub.open_recorder_node(
        ["/cam", "/late", "/conflict", "/missing_pkg"],
        lambda _n, t, raw, ts: received.append((t, raw, ts)),
        lambda _n, t, st: statuses.__setitem__(t, st),
    )

    assert statuses["/cam"]["subscription_status"] == "subscribed"
    assert node.created_subs["/cam"][3] is True
    assert node.created_subs["/cam"][2].reliability == _Policy.BEST_EFFORT
    assert statuses["/late"]["subscription_status"] == "waiting"
    assert statuses["/conflict"]["subscription_status"] == "type_conflict"
    assert statuses["/missing_pkg"]["subscription_status"] == "unsupported_type"
    # /late is still waiting, so the timer remains active; terminal topics must not be retried.
    assert node.timers[0].canceled is False
    assert get_message_calls.count("custom_msgs/msg/Unknown") == 1

    # Retrying while /late is still absent does not re-probe terminal topics.
    node.timers[0].cb()
    assert node.timers[0].canceled is False
    assert get_message_calls.count("custom_msgs/msg/Unknown") == 1

    # Trigger raw callback on /cam
    node.created_subs["/cam"][1](bytearray(b"jpeg-bytes"))
    assert received[0][0] == "/cam" and received[0][1] == b"jpeg-bytes"

    # Late publisher appears and timer discovers it with RELIABLE + TRANSIENT_LOCAL,
    # then cancels because all remaining topics are subscribed or terminal.
    graph["/late"] = ["std_msgs/msg/String"]
    node.timers[0].cb()
    assert statuses["/late"]["subscription_status"] == "subscribed"
    assert node.created_subs["/late"][2].reliability == _Policy.RELIABLE
    assert node.created_subs["/late"][2].durability == _Policy.TRANSIENT_LOCAL
    assert node.timers[0].canceled is True
    assert get_message_calls.count("custom_msgs/msg/Unknown") == 1


def test_ros_sub_cancels_timer_immediately_when_only_terminal_topics(monkeypatch):
    class _Timer:
        def __init__(self, cb):
            self.cb = cb
            self.canceled = False

        def cancel(self):
            self.canceled = True

    class _BaseNode:
        def __init__(self, name):
            self.name = name
            self.timers = []

        def create_timer(self, period, cb):
            t = _Timer(cb)
            self.timers.append(t)
            return t

        def get_topic_names_and_types(self):
            return [
                ("/conflict", ["std_msgs/msg/String", "std_msgs/msg/Int32"]),
                ("/missing_pkg", ["custom_msgs/msg/Unknown"]),
            ]

    get_message_calls: list[str] = []

    def _get_message(ros_type: str):
        get_message_calls.append(ros_type)
        raise ModuleNotFoundError("no custom_msgs")

    fake_rclpy_node = types.ModuleType("rclpy.node")
    fake_rclpy_node.Node = _BaseNode
    fake_rosidl = types.ModuleType("rosidl_runtime_py.utilities")
    fake_rosidl.get_message = _get_message

    monkeypatch.setitem(sys.modules, "rclpy.node", fake_rclpy_node)
    monkeypatch.setitem(sys.modules, "rosidl_runtime_py.utilities", fake_rosidl)

    statuses = {}
    node = ros_sub.open_recorder_node(
        ["/conflict", "/missing_pkg"],
        lambda *_args: None,
        lambda _n, t, st: statuses.__setitem__(t, st),
    )

    assert statuses["/conflict"]["subscription_status"] == "type_conflict"
    assert statuses["/missing_pkg"]["subscription_status"] == "unsupported_type"
    assert node.timers[0].canceled is True
    assert get_message_calls == ["custom_msgs/msg/Unknown"]

    # Even if triggered manually afterwards, terminal topics are never probed again.
    node.timers[0].cb()
    assert get_message_calls == ["custom_msgs/msg/Unknown"]


# ── Plugin lifecycle tests ────────────────────────────────────────────────────


def test_plugin_full_lifecycle_and_camera_info(fake_bag, tmp_path, monkeypatch):
    nodes = []

    def _open_node(topics, on_msg, on_st):
        initial = {
            "/cam/head": {"subscription_status": "subscribed", "ros_type": "sensor_msgs/msg/CompressedImage"},
            "/cam/wrist": {"subscription_status": "subscribed", "ros_type": "sensor_msgs/msg/CompressedImage"},
            "/joints": {"subscription_status": "waiting", "ros_type": None},
        }
        node = _FakeRecorderNode(topics, on_msg, on_st, initial={t: initial[t] for t in topics if t in initial})
        nodes.append(node)
        return node

    monkeypatch.setattr("plugins.recorder.plugin.open_recorder_node", _open_node)
    ex = _FakeExecutor()
    plugin = RecorderPlugin({"data_dir": str(tmp_path), "host_data_dir": "/host/rec"}, ex)

    # Tool contract: single wildcard input, processor type, record/save/discard
    tool = plugin.get_tools()[0]
    assert tool["type"] == "processor"
    assert len(tool["topic_in"]) == 1 and tool["topic_in"][0]["format"] == "*"
    assert tool["topic_out"] == []
    assert set(tool["inputSchema"]["x-action-params"]) == {"record", "save", "discard"}

    # Start without topics returns clean error state
    err = plugin.dispatch("recorder", {"action": "start"})
    assert err["state"] == "error"

    # Start with duplicate topics + camera_info
    cam_decl = {
        "/cam/head": {"schema": "motus.camera/1", "topic": "/cam/head", "id": "head_cam", "width": 640, "height": 480}
    }
    info = plugin.dispatch("recorder", {
        "action": "start",
        "input_topics": ["/cam/head", "/cam/wrist", "/cam/head", "/joints"],
        "input_topic": "/cam/head",
        "camera_info": cam_decl,
    })
    assert info["state"] == "running"
    assert info["available_actions"] == ["record"]
    assert [t["topic"] for t in info["topic_in"]] == ["/cam/head", "/cam/wrist", "/joints"]

    # Record (tolerating canvas-injected instance_id & input_topic)
    rec = plugin.dispatch("recorder", {
        "action": "record",
        "task": "grasp bottle",
        "instance_id": "card-1",
        "input_topic": "/cam/head",
    })
    assert rec["state"] == "recording"
    assert rec["available_actions"] == ["save", "discard"]

    # Duplicate record is rejected
    with pytest.raises(ValueError):
        plugin.dispatch("recorder", {"action": "record"})

    # Messages arrive, including late-joining /joints
    node = nodes[-1]
    node.emit_message("/cam/head", b"frame-h", 1000)
    node.emit_message("/cam/wrist", b"frame-w", 1010)
    node.emit_status("/joints", {"subscription_status": "subscribed", "ros_type": "std_msgs/msg/String"})
    node.emit_message("/joints", b"j-state", 1020)

    # Save (tolerating hidden task + canvas-injected fields)
    saved = plugin.dispatch("recorder", {
        "action": "save",
        "task": "grasp bottle",
        "instance_id": "card-1",
        "input_topic": "/joints",
    })
    assert saved["state"] == "saved"
    assert saved["total_written"] == 3
    assert saved["written_by_topic"] == {"/cam/head": 1, "/cam/wrist": 1, "/joints": 1}
    assert saved["host_path"] == f"/host/rec/{saved['filename']}"
    assert Path(saved["path"]).exists()

    # Second recording discarded cleanly
    plugin.dispatch("recorder", {"action": "record"})
    node.emit_message("/cam/head", b"discard-me", 2000)
    disc = plugin.dispatch("recorder", {"action": "discard"})
    assert disc["state"] == "discarded"

    # Stop while recording interrupts cleanly and disposes node
    plugin.dispatch("recorder", {"action": "record"})
    stopped = plugin.dispatch("recorder", {"action": "stop"})
    assert stopped["state"] == "idle"
    assert stopped["last_episode"]["state"] == "interrupted"
    assert node.closed and node.destroyed
    assert ex.nodes == []


def test_unsupported_custom_topic_recorded_in_manifest_without_blocking_others(
    fake_bag, tmp_path, monkeypatch
):
    nodes = []

    def _open_node(topics, on_msg, on_st):
        initial = {
            "/cam/head": {
                "subscription_status": "subscribed",
                "ros_type": "sensor_msgs/msg/CompressedImage",
            },
            "/vendor/custom": {
                "subscription_status": "unsupported_type",
                "ros_type": "vendor_msgs/msg/Proprietary",
                "error": "无法加载消息类型 vendor_msgs/msg/Proprietary: No module named 'vendor_msgs'",
            },
        }
        node = _FakeRecorderNode(topics, on_msg, on_st, initial=initial)
        nodes.append(node)
        return node

    monkeypatch.setattr("plugins.recorder.plugin.open_recorder_node", _open_node)
    plugin = RecorderPlugin({"data_dir": str(tmp_path)}, _FakeExecutor())

    info = plugin.dispatch("recorder", {"action": "start", "input_topics": ["/cam/head", "/vendor/custom"]})
    by_topic = {row["topic"]: row for row in info["topic_in"]}
    assert by_topic["/vendor/custom"]["subscription_status"] == "unsupported_type"
    assert "vendor_msgs" in by_topic["/vendor/custom"]["error"]

    plugin.dispatch("recorder", {"action": "record", "task": "mixed boundary check"})
    nodes[-1].emit_message("/cam/head", b"frame-1", 1000)
    saved = plugin.dispatch("recorder", {"action": "save"})
    assert saved["written_by_topic"] == {"/cam/head": 1, "/vendor/custom": 0}

    with zipfile.ZipFile(saved["path"]) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    m_by_topic = {row["topic"]: row for row in manifest["topics"]}
    assert m_by_topic["/cam/head"]["written"] == 1
    assert m_by_topic["/vendor/custom"]["subscription_status"] == "unsupported_type"
    assert m_by_topic["/vendor/custom"]["ros_type"] == "vendor_msgs/msg/Proprietary"
    assert "vendor_msgs" in m_by_topic["/vendor/custom"]["error"]
    assert m_by_topic["/vendor/custom"]["written"] == 0


def test_stop_completes_promptly_and_cancels_in_flight_save(fake_bag, tmp_path, monkeypatch):
    nodes = []
    entered_zip = threading.Event()
    allow_zip_continue = threading.Event()

    def _open_node(topics, on_msg, on_st):
        initial = {"/cam": {"subscription_status": "subscribed", "ros_type": "std_msgs/msg/String"}}
        node = _FakeRecorderNode(topics, on_msg, on_st, initial=initial)
        nodes.append(node)
        return node

    orig_write_zip = storage._write_zip_cancellable

    def _slow_zip(zf, src, arcname, cancelled):
        entered_zip.set()
        assert allow_zip_continue.wait(timeout=5)
        return orig_write_zip(zf, src, arcname, cancelled)

    monkeypatch.setattr("plugins.recorder.plugin.open_recorder_node", _open_node)
    monkeypatch.setattr(storage, "_write_zip_cancellable", _slow_zip)

    ex = _FakeExecutor()
    plugin = RecorderPlugin({"data_dir": str(tmp_path)}, ex)
    plugin.dispatch("recorder", {"action": "start", "input_topic": "/cam"})
    plugin.dispatch("recorder", {"action": "record", "task": "cancel save on stop"})
    nodes[-1].emit_message("/cam", b"payload", 1000)

    save_outcome = {}

    def _run_save():
        try:
            save_outcome["result"] = plugin.dispatch("recorder", {"action": "save"})
        except Exception as exc:
            save_outcome["error"] = exc

    t_save = threading.Thread(target=_run_save)
    t_save.start()
    assert entered_zip.wait(timeout=5)

    # stop() must return promptly while save() is still blocked inside ZIP packaging.
    stop_res = plugin.dispatch("recorder", {"action": "stop"})
    assert stop_res["state"] == "idle"
    assert stop_res["recording_state"] == "idle"
    assert stop_res["last_episode"]["state"] == "interrupted"
    assert nodes[-1].closed and nodes[-1].destroyed
    assert ex.nodes == []
    assert fake_bag[0].closed is True

    # Release the blocked save; it must observe cancellation and leave no partial artifacts.
    allow_zip_continue.set()
    t_save.join(timeout=5)
    assert not t_save.is_alive()
    assert isinstance(save_outcome.get("error"), RuntimeError)
    assert list(tmp_path.glob("*.zip")) == []
    assert list(tmp_path.glob(".*.tmp")) == []
    assert list(tmp_path.glob(".staging-*")) == []


def test_idempotent_start_returns_info_and_reuses_node(fake_bag, tmp_path, monkeypatch):
    nodes = []

    def _open_node(topics, on_msg, on_st):
        initial = {
            "/cam/head": {"subscription_status": "subscribed", "ros_type": "sensor_msgs/msg/CompressedImage"},
            "/joints": {"subscription_status": "subscribed", "ros_type": "sensor_msgs/msg/JointState"},
        }
        node = _FakeRecorderNode(topics, on_msg, on_st, initial={t: initial[t] for t in topics})
        nodes.append(node)
        return node

    monkeypatch.setattr("plugins.recorder.plugin.open_recorder_node", _open_node)
    ex = _FakeExecutor()
    plugin = RecorderPlugin({"data_dir": str(tmp_path)}, ex)

    args = {
        "action": "start",
        "input_topics": ["/cam/head", "/joints"],
        "camera_info": {
            "/cam/head": {
                "schema": "motus.camera/1",
                "role": "overhead",
                "transport": "ros/compressed",
                "format": "image/jpeg",
            }
        },
    }
    first = plugin.dispatch("recorder", args)
    assert first["state"] == "running"
    assert len(nodes) == 1

    # Calling start again with the exact same topology must not deadlock and must reuse the node.
    second_outcome = {}

    def _second_start():
        second_outcome["result"] = plugin.dispatch("recorder", args)

    t = threading.Thread(target=_second_start, daemon=True)
    t.start()
    t.join(timeout=5)
    assert not t.is_alive(), "idempotent start deadlocked"
    assert second_outcome["result"]["state"] == "running"
    assert len(nodes) == 1
    assert not nodes[0].closed
    assert ex.nodes == [nodes[0]]
    assert [row["topic"] for row in second_outcome["result"]["topic_in"]] == ["/cam/head", "/joints"]


# ── Real ROS 2 rosbag2 sqlite3 round-trip (runs on ROS hosts with --noconftest) ──


def test_real_rosbag2_sqlite3_roundtrip(tmp_path):
    try:
        import rosbag2_py as bag
        from rclpy.serialization import deserialize_message, serialize_message
        from std_msgs.msg import String
    except Exception:
        pytest.skip("requires real ROS 2 Humble runtime (--noconftest)")

    if not hasattr(bag, "SequentialWriter"):
        pytest.skip("rosbag2_py is stubbed")

    ep = storage.Episode(tmp_path, "real ros test", ["/chatter", "/cam"])
    ep.bind_topic("/chatter", "std_msgs/msg/String")
    ep.bind_topic("/cam", "std_msgs/msg/String")

    raw1 = serialize_message(String(data="hello-vla"))
    raw2 = serialize_message(String(data="cam-meta"))
    assert ep.write("/chatter", raw1, 1_700_000_001_000_000_000)
    assert ep.write("/cam", raw2, 1_700_000_002_000_000_000)
    zip_path = Path(ep.save())

    out_dir = tmp_path / "unzipped"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)

    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "metadata.yaml").exists()
    db_files = list(out_dir.glob("*.db3"))
    assert len(db_files) == 1

    # 1) Read via ROS 2 SequentialReader
    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(out_dir), storage_id="sqlite3"), bag.ConverterOptions("", ""))
    rows = []
    while reader.has_next():
        rows.append(reader.read_next())
    assert len(rows) == 2
    assert rows[0][0] == "/chatter" and deserialize_message(rows[0][1], String).data == "hello-vla"
    assert rows[1][0] == "/cam" and deserialize_message(rows[1][1], String).data == "cam-meta"

    # 2) Read directly via stdlib sqlite3 (ROS-free training pipeline check)
    conn = sqlite3.connect(db_files[0])
    topics = dict(conn.execute("SELECT name, type FROM topics").fetchall())
    msg_count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    conn.close()
    assert topics == {"/chatter": "std_msgs/msg/String", "/cam": "std_msgs/msg/String"}
    assert msg_count == 2
