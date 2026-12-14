"""ROS 2 bag (sqlite3) + manifest.json storage packaged as a portable ZIP."""

from __future__ import annotations

from copy import deepcopy
import asyncio
import errno
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import threading
import time
import zipfile

log = logging.getLogger(__name__)

_STOP = object()
_DEFAULT_QUEUE_SIZE = 512
_DEFAULT_QUEUE_BYTES = 128 * 1024 * 1024
_ZIP_CHUNK_BYTES = 1024 * 1024
_DISK_SAFETY_MARGIN_BYTES = 64 * 1024 * 1024


def cleanup_orphans(data_dir: str | Path) -> dict[str, int]:
    """Remove leftover staging dirs and tmp ZIPs from previous crashes.

    Never touches completed ``record-*.zip`` archives or unrelated entries.
    """
    removed = {"staging_dirs": 0, "tmp_zips": 0}
    root = Path(data_dir).expanduser()
    if not root.is_dir():
        return removed

    for entry in root.iterdir():
        if entry.is_symlink():
            continue
        name = entry.name
        try:
            if name.startswith(".staging-") and entry.is_dir():
                shutil.rmtree(entry)
                removed["staging_dirs"] += 1
            elif name.startswith(".record-") and name.endswith(".zip.tmp") and entry.is_file():
                entry.unlink(missing_ok=True)
                removed["tmp_zips"] += 1
        except OSError as exc:
            log.warning("[recorder] failed to clean orphan %s: %s", entry, exc)

    if removed["staging_dirs"] or removed["tmp_zips"]:
        log.info(
            "[recorder] cleaned startup orphans in %s: %d staging dir(s), %d tmp zip(s)",
            root,
            removed["staging_dirs"],
            removed["tmp_zips"],
        )
    return removed


class _SaveCancelled(Exception):
    """Internal signal raised when save() is cancelled by a concurrent stop."""


def _write_zip_cancellable(
    zf: zipfile.ZipFile, src: Path, arcname: str, cancelled: threading.Event
) -> None:
    info = zipfile.ZipInfo.from_file(src, arcname)
    info.compress_type = zipfile.ZIP_STORED
    with src.open("rb") as inp, zf.open(info, "w", force_zip64=True) as out:
        while True:
            if cancelled.is_set():
                raise _SaveCancelled()
            chunk = inp.read(_ZIP_CHUNK_BYTES)
            if not chunk:
                break
            out.write(chunk)


def _open_bag_writer(bag_dir: Path):
    """Open a standard ROS 2 Humble sqlite3 rosbag2 writer."""
    import rosbag2_py as bag

    writer = bag.SequentialWriter()
    writer.open(
        bag.StorageOptions(uri=str(bag_dir), storage_id="sqlite3"),
        bag.ConverterOptions("", ""),
    )
    return writer


def _register_bag_topic(writer, topic: str, ros_type: str, qos_yaml: str = "") -> None:
    import rosbag2_py as bag

    writer.create_topic(
        bag.TopicMetadata(
            name=topic,
            type=ros_type,
            serialization_format="cdr",
            offered_qos_profiles=qos_yaml,
        )
    )


def _reserve_episode(data_dir: Path) -> tuple[str, int, Path, Path]:
    """Allocate a unique UTC episode_id and staging directory without collisions."""
    started_ns = time.time_ns()
    base_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(started_ns // 1_000_000_000))
    for suffix in range(100):
        episode_id = base_id if suffix == 0 else f"{base_id}-{suffix}"
        final_zip = data_dir / f"record-{episode_id}.zip"
        staging = data_dir / f".staging-{episode_id}"
        if final_zip.exists():
            continue
        try:
            staging.mkdir(exist_ok=False)
            return episode_id, started_ns, staging, final_zip
        except FileExistsError:
            continue
    raise RuntimeError(f"无法为时间戳 {base_id} 分配唯一的录制目录")


class Episode:
    """Single recording session with an async writer thread and ZIP packaging."""

    def __init__(
        self,
        data_dir: str | Path,
        task: str,
        topics: list[str],
        *,
        camera_info: dict | None = None,
        queue_size: int = _DEFAULT_QUEUE_SIZE,
        queue_bytes: int = _DEFAULT_QUEUE_BYTES,
    ):
        self._dir = Path(data_dir).expanduser().resolve()
        self._dir.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.topics = list(topics)
        self._camera_info = deepcopy(camera_info or {})

        self.episode_id, self.started_at_ns, self._staging, self._final = _reserve_episode(self._dir)
        self.ended_at_ns: int | None = None
        self._bag_dir = self._staging / "bag"

        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._cancelled = threading.Event()
        self._state = "recording"
        self._error = ""
        self._pending_bytes = 0
        self._queue_bytes = queue_bytes
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)

        self._topic_meta: dict[str, dict] = {
            t: {"ros_type": None, "offered_qos_profiles": ""} for t in self.topics
        }
        self._counts: dict[str, dict] = {
            t: {
                "received": 0,
                "written": 0,
                "dropped": 0,
                "first_recv_ns": None,
                "last_recv_ns": None,
            }
            for t in self.topics
        }
        self._registered: set[str] = set()

        try:
            self._writer = _open_bag_writer(self._bag_dir)
            self._thread = threading.Thread(
                target=self._run, name=f"recorder-writer-{self.episode_id}", daemon=True
            )
            self._thread.start()
        except BaseException:
            self._writer = None
            shutil.rmtree(self._staging, ignore_errors=True)
            raise

    def bind_topic(self, topic: str, ros_type: str, offered_qos_profiles: str = "") -> None:
        """Record a topic's discovered ROS type and QoS for bag registration."""
        if not ros_type:
            return
        with self._lock:
            meta = self._topic_meta.get(topic)
            if meta is None or self._state != "recording":
                return
            if meta["ros_type"] is None:
                meta["ros_type"] = ros_type
                meta["offered_qos_profiles"] = offered_qos_profiles or ""

    def cancel(self) -> None:
        """Signal an active recording or in-flight save() to abort promptly."""
        self._cancelled.set()

    def write(self, topic: str, raw_bytes: bytes, recv_ns: int) -> bool:
        """Enqueue a raw CDR message without blocking the ROS callback thread."""
        size = len(raw_bytes)
        with self._lock:
            if self._state != "recording" or self._cancelled.is_set() or topic not in self._counts:
                return False
            c = self._counts[topic]
            c["received"] += 1
            if c["first_recv_ns"] is None:
                c["first_recv_ns"] = recv_ns
            c["last_recv_ns"] = recv_ns

            if self._error or not self._topic_meta[topic]["ros_type"]:
                c["dropped"] += 1
                return False
            if self._pending_bytes + size > self._queue_bytes:
                c["dropped"] += 1
                return False
            try:
                self._queue.put_nowait((topic, bytes(raw_bytes), recv_ns))
            except queue.Full:
                c["dropped"] += 1
                return False
            self._pending_bytes += size
            return True

    def stats(self) -> dict:
        with self._lock:
            return {
                "state": self._state,
                "error": self._error,
                "episode_id": self.episode_id,
                "started_at_ns": self.started_at_ns,
                "ended_at_ns": self.ended_at_ns,
                "duration_ns": None if self.ended_at_ns is None else self.ended_at_ns - self.started_at_ns,
                "total_written": sum(c["written"] for c in self._counts.values()),
                "total_dropped": sum(c["dropped"] for c in self._counts.values()),
                "topics": deepcopy(self._counts),
            }

    def _ensure_registered(self, topic: str) -> None:
        if topic in self._registered:
            return
        with self._lock:
            meta = dict(self._topic_meta[topic])
        if meta["ros_type"]:
            _register_bag_topic(self._writer, topic, meta["ros_type"], meta["offered_qos_profiles"])
            self._registered.add(topic)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                if not self._error and not self._cancelled.is_set():
                    for topic in self.topics:
                        try:
                            self._ensure_registered(topic)
                        except Exception as exc:
                            with self._lock:
                                self._error = f"注册话题 {topic} 失败: {exc}"
                            break
                return

            topic, raw, recv_ns = item
            try:
                if not self._error and not self._cancelled.is_set():
                    self._ensure_registered(topic)
                    self._writer.write(topic, raw, recv_ns)
                    with self._lock:
                        self._counts[topic]["written"] += 1
            except Exception as exc:
                with self._lock:
                    self._error = f"写入话题 {topic} 失败: {exc}"
            finally:
                with self._lock:
                    self._pending_bytes -= len(raw)

    def _close_writer(self) -> None:
        with self._close_lock:
            with self._lock:
                if self._state != "recording":
                    return
                self._state = "closing"
                self.ended_at_ns = time.time_ns()

            self._queue.put(_STOP)
            self._thread.join()

            try:
                close = getattr(self._writer, "close", None)
                if callable(close):
                    close()
            except Exception as exc:
                with self._lock:
                    self._error = self._error or f"关闭 rosbag2 失败: {exc}"
            finally:
                self._writer = None

    def _build_manifest(self, statuses: dict[str, dict] | None) -> dict:
        snap = self.stats()
        statuses = statuses or {}
        topic_rows = []
        for topic in self.topics:
            c = snap["topics"][topic]
            st = statuses.get(topic, {})
            meta = self._topic_meta[topic]
            row = {
                "topic": topic,
                "ros_type": meta["ros_type"] or st.get("ros_type"),
                "subscription_status": st.get("subscription_status", "subscribed" if meta["ros_type"] else "waiting"),
                "received": c["received"],
                "written": c["written"],
                "dropped": c["dropped"],
                "first_recv_ns": c["first_recv_ns"],
                "last_recv_ns": c["last_recv_ns"],
            }
            if st.get("error"):
                row["error"] = st["error"]
            if topic in self._camera_info:
                row["camera_info"] = deepcopy(self._camera_info[topic])
            topic_rows.append(row)

        return {
            "schema_version": 1,
            "episode_id": self.episode_id,
            "task": self.task,
            "state": "saved",
            "storage_format": "rosbag2-sqlite3",
            "serialization_format": "cdr",
            "timestamp_clock": "recorder_receive_unix_ns",
            "started_at_ns": snap["started_at_ns"],
            "ended_at_ns": snap["ended_at_ns"],
            "duration_ns": snap["duration_ns"],
            "total_written": snap["total_written"],
            "total_dropped": snap["total_dropped"],
            "topics": topic_rows,
        }

    def save(self, statuses: dict[str, dict] | None = None) -> str:
        """Finalize the rosbag2 sqlite3 store and publish a flat ZIP archive."""
        self._close_writer()
        if self._cancelled.is_set():
            self._state = "cancelled"
            shutil.rmtree(self._staging, ignore_errors=True)
            raise RuntimeError("录制保存已被停止操作取消")
        if self._error:
            self._state = "error"
            shutil.rmtree(self._staging, ignore_errors=True)
            raise RuntimeError(self._error)

        manifest = self._build_manifest(statuses)
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

        bag_bytes = (
            sum(p.stat().st_size for p in self._bag_dir.iterdir() if p.is_file())
            if self._bag_dir.is_dir()
            else 0
        )
        required_bytes = bag_bytes + len(manifest_bytes) + _DISK_SAFETY_MARGIN_BYTES
        free_bytes = shutil.disk_usage(self._dir).free
        if free_bytes < required_bytes:
            err_msg = (
                f"磁盘剩余空间不足，无法打包录制归档："
                f"可用 {free_bytes / (1024 * 1024):.1f} MiB，"
                f"至少需要 {required_bytes / (1024 * 1024):.1f} MiB（含 64 MiB 安全余量）；"
                f"原始录制数据已保留在 {self._staging}"
            )
            with self._lock:
                self._state = "error"
                self._error = err_msg
            raise RuntimeError(err_msg)

        manifest_path = self._staging / "manifest.json"
        manifest_path.write_bytes(manifest_bytes)

        tmp_zip = self._dir / f".record-{self.episode_id}.zip.tmp"
        try:
            with zipfile.ZipFile(
                tmp_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True
            ) as zf:
                _write_zip_cancellable(zf, manifest_path, "manifest.json", self._cancelled)
                if self._bag_dir.is_dir():
                    for path in sorted(self._bag_dir.iterdir()):
                        if path.is_file():
                            _write_zip_cancellable(zf, path, path.name, self._cancelled)
            if self._cancelled.is_set():
                raise _SaveCancelled()
            os.replace(tmp_zip, self._final)
        except _SaveCancelled:
            tmp_zip.unlink(missing_ok=True)
            self._state = "cancelled"
            shutil.rmtree(self._staging, ignore_errors=True)
            raise RuntimeError("录制保存已被停止操作取消") from None
        except OSError as exc:
            tmp_zip.unlink(missing_ok=True)
            self._state = "error"
            if exc.errno != errno.ENOSPC:
                shutil.rmtree(self._staging, ignore_errors=True)
            raise
        except BaseException:
            tmp_zip.unlink(missing_ok=True)
            self._state = "error"
            shutil.rmtree(self._staging, ignore_errors=True)
            raise

        self._state = "saved"
        shutil.rmtree(self._staging, ignore_errors=True)
        return str(self._final)

    async def save_async(self, statuses: dict[str, dict] | None = None) -> str:
        """Offload blocking ZIP packaging to a worker thread when called from asyncio."""
        return await asyncio.to_thread(self.save, statuses)

    def discard(self) -> None:
        """Stop recording and remove all uncommitted staging files."""
        self._cancelled.set()
        self._close_writer()
        self._state = "discarded"
        shutil.rmtree(self._staging, ignore_errors=True)
