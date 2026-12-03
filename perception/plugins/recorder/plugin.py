"""Perception MCP recorder card: record any connected ROS 2 topics to ZIP."""

from __future__ import annotations

from copy import deepcopy
import logging
from pathlib import Path
import threading

from plugins.camera_info import SCHEMA as CAMERA_SCHEMA, for_topic as camera_for_topic
from utils.ros_lifecycle import dispose_node

from .ros_sub import open_recorder_node
from .storage import Episode

log = logging.getLogger(__name__)

PREFIX = "recorder"
DEFAULT_DATA_DIR = "/models/recorder"

_ACTIONS = {
    "record": {
        "params": ["task"],
        "required": [],
        "readOnly": False,
        "description": "开始录制所有已连接的 ROS 2 话题，可附带可选任务文本。",
    },
    "save": {
        "params": [],
        "required": [],
        "readOnly": False,
        "description": "停止并保存当前录制为本地 ZIP 归档，返回归档路径与统计。",
    },
    "discard": {
        "params": [],
        "required": [],
        "readOnly": False,
        "description": "停止并丢弃当前录制数据。",
    },
}

TOOL = {
    "name": PREFIX,
    "type": "processor",
    "multiInstance": False,
    "description": "录制已连接的 ROS 2 话题（单端口多路混合输入；支持 Perception 镜像 ROS 2 环境中已安装的标准与自定义消息类型），保存为包含标准 rosbag2 (sqlite3) 与 manifest.json 的 ZIP 归档。",
    "topic_in": [{"format": "*", "desc": "ROS 2 话题（需 Perception 已安装对应消息类型），可接多路"}],
    "topic_out": [],
    "inputSchema": {
        "type": "object",
        "required": ["action"],
        "properties": {
            "action": {"type": "string", "enum": ["start", "stop", "info", *_ACTIONS]},
            "task": {"type": "string", "description": "可选任务描述文本（用于 VLA 训练标注或归档备注）"},
            "input_topic": {"type": "string"},
            "input_topics": {"type": "array"},
        },
        "x-action-params": _ACTIONS,
    },
}


def _extract_topics(args: dict) -> list[str]:
    """Collect deduplicated absolute ROS topic names in insertion order."""
    raw: list = []
    if isinstance(args.get("input_topics"), list):
        raw.extend(args["input_topics"])
    if isinstance(args.get("input_topic"), str) and args["input_topic"]:
        raw.append(args["input_topic"])

    seen: set[str] = set()
    topics: list[str] = []
    for item in raw:
        if isinstance(item, str):
            topic = item.strip()
            if topic.startswith("/") and topic not in seen:
                seen.add(topic)
                topics.append(topic)
    return topics


def _extract_camera_info(args: dict, topics: list[str]) -> dict[str, dict]:
    """Keep valid upstream motus.camera/1 declarations keyed by topic."""
    raw = args.get("camera_info")
    if not raw:
        return {}
    result: dict[str, dict] = {}
    for topic in topics:
        entry = camera_for_topic(raw, topic)
        if entry.get("schema") == CAMERA_SCHEMA:
            result[topic] = entry
    return result


class RecorderPlugin:
    PREFIX = PREFIX

    def __init__(self, plugin_cfg: dict | None, executor):
        self._cfg = dict(plugin_cfg or {})
        self._executor = executor
        self._op_lock = threading.Lock()
        self._lock = threading.Lock()

        self._node = None
        self._topics: list[str] = []
        self._camera_info: dict[str, dict] = {}
        self._statuses: dict[str, dict] = {}
        self._live: dict[str, dict] = {}
        self._episode: Episode | None = None
        self._last_episode: dict | None = None

    def get_tools(self) -> list[dict]:
        return [TOOL]

    def _on_status(self, node, topic: str, status: dict) -> None:
        with self._lock:
            if node is not self._node:
                return
            self._statuses[topic] = dict(status)
            episode = self._episode
        if episode is not None and status.get("subscription_status") == "subscribed":
            episode.bind_topic(
                topic,
                status.get("ros_type", ""),
                status.get("offered_qos_profiles", ""),
            )

    def _on_message(self, node, topic: str, raw_bytes: bytes, recv_ns: int) -> None:
        with self._lock:
            if node is not self._node:
                return
            live = self._live[topic]
            live["received"] += 1
            live["last_recv_ns"] = recv_ns
            episode = self._episode
        if episode is not None:
            episode.write(topic, raw_bytes, recv_ns)

    def _info(self) -> dict:
        with self._lock:
            running = self._node is not None
            episode = self._episode
            topics = list(self._topics)
            statuses = deepcopy(self._statuses)
            live = deepcopy(self._live)
            camera_info = deepcopy(self._camera_info)
            last_episode = deepcopy(self._last_episode)

        stats = episode.stats() if episode is not None else {}
        if not running:
            available = []
        elif episode is not None:
            available = ["save", "discard"]
        else:
            available = ["record"]

        topic_in = []
        for topic in topics:
            st = statuses.get(topic, {})
            lv = live.get(topic, {})
            row = {
                "topic": topic,
                "ros_type": st.get("ros_type"),
                "subscription_status": st.get("subscription_status", "waiting"),
                "received": lv.get("received", 0),
                "last_recv_ns": lv.get("last_recv_ns"),
            }
            if st.get("error"):
                row["error"] = st["error"]
            if topic in camera_info:
                row["camera_info"] = camera_info[topic]
            topic_in.append(row)

        return {
            "state": "running" if running else "idle",
            "recording_state": "recording" if episode is not None else "idle",
            "episode_id": episode.episode_id if episode is not None else None,
            "available_actions": available,
            "topic_in": topic_in,
            "topic_out": [],
            "stats": stats,
            "last_episode": last_episode,
        }

    def _start(self, args: dict) -> dict:
        topics = _extract_topics(args)
        if not topics:
            return {"state": "error", "error": "请先连接至少一个 ROS 2 话题"}
        camera_info = _extract_camera_info(args, topics)

        with self._lock:
            if self._node is not None and self._topics == topics and self._camera_info == camera_info:
                return self._info()
            if self._episode is not None:
                raise ValueError("当前正在录制，请先保存或丢弃再修改输入话题")

        node = open_recorder_node(topics, self._on_message, self._on_status)
        initial_statuses = node.statuses() if hasattr(node, "statuses") else {}
        with self._lock:
            prev = (self._node, self._topics, self._camera_info, self._live, self._statuses)
            self._node = node
            self._topics = topics
            self._camera_info = camera_info
            self._live = {t: {"received": 0, "last_recv_ns": None} for t in topics}
            self._statuses = {
                t: dict(initial_statuses.get(t, {"subscription_status": "waiting", "ros_type": None}))
                for t in topics
            }
        try:
            self._executor.add_node(node)
        except BaseException:
            with self._lock:
                self._node, self._topics, self._camera_info, self._live, self._statuses = prev
            node.close()
            node.destroy_node()
            raise

        old_node = prev[0]
        if old_node is not None:
            old_node.close()
            dispose_node(self._executor, old_node, label=PREFIX)
        return self._info()

    def _record(self, task: str) -> dict:
        with self._lock:
            if self._node is None:
                raise ValueError("请先启动项目与 recorder 卡片")
            if self._episode is not None:
                raise ValueError("已有进行中的录制，请先 save 或 discard")
            topics = list(self._topics)
            camera_info = deepcopy(self._camera_info)

        data_dir = self._cfg.get("data_dir", DEFAULT_DATA_DIR)
        episode = Episode(data_dir, task, topics, camera_info=camera_info)
        with self._lock:
            for topic, st in self._statuses.items():
                if st.get("subscription_status") == "subscribed":
                    episode.bind_topic(
                        topic,
                        st.get("ros_type", ""),
                        st.get("offered_qos_profiles", ""),
                    )
            self._episode = episode

        return {
            "state": "recording",
            "episode_id": episode.episode_id,
            "task": task,
            "topics": topics,
            "available_actions": ["save", "discard"],
        }

    def _host_path(self, container_path: Path) -> str | None:
        host_dir = self._cfg.get("host_data_dir")
        if not isinstance(host_dir, str) or not host_dir:
            return None
        data_dir = Path(self._cfg.get("data_dir", DEFAULT_DATA_DIR)).expanduser().resolve()
        try:
            rel = container_path.resolve().relative_to(data_dir)
        except ValueError:
            return None
        return str(Path(host_dir) / rel)

    def _save(self) -> dict:
        with self._lock:
            episode = self._episode
            if episode is None:
                raise ValueError("当前没有进行中的录制可保存")
            self._episode = None
            statuses = deepcopy(self._statuses)

        saved_path = Path(episode.save(statuses=statuses))
        stats = episode.stats()
        result = {
            "state": "saved",
            "episode_id": episode.episode_id,
            "filename": saved_path.name,
            "path": str(saved_path),
            "duration_ns": stats["duration_ns"],
            "total_written": stats["total_written"],
            "total_dropped": stats["total_dropped"],
            "written_by_topic": {t: c["written"] for t, c in stats["topics"].items()},
            "available_actions": ["record"],
        }
        host_path = self._host_path(saved_path)
        if host_path:
            result["host_path"] = host_path

        with self._lock:
            self._last_episode = dict(result)
        return result

    def _discard(self) -> dict:
        with self._lock:
            episode = self._episode
            if episode is None:
                raise ValueError("当前没有进行中的录制可丢弃")
            self._episode = None

        episode.discard()
        result = {
            "state": "discarded",
            "episode_id": episode.episode_id,
            "available_actions": ["record"],
        }
        with self._lock:
            self._last_episode = dict(result)
        return result

    def _stop(self) -> dict:
        with self._lock:
            node = self._node
            episode = self._episode
            self._node = None
            self._episode = None
            self._topics = []
            self._camera_info = {}
            self._statuses = {}
            self._live = {}

        if episode is not None:
            episode.discard()
            with self._lock:
                self._last_episode = {
                    "episode_id": episode.episode_id,
                    "state": "interrupted",
                }
        if node is not None:
            node.close()
            dispose_node(self._executor, node, label=PREFIX)
        return self._info()

    def dispatch(self, name: str, args: dict | None) -> dict | None:
        args = args or {}
        action = args.get("action", "info") if name == PREFIX else name
        if action == "info":
            return self._info()

        with self._op_lock:
            if action == "start":
                return self._start(args)
            if action == "stop":
                return self._stop()
            if action == "record":
                raw_task = args.get("task")
                task = "" if raw_task is None else str(raw_task)
                return self._record(task)
            if action == "save":
                return self._save()
            if action == "discard":
                return self._discard()
            return None

    def shutdown(self) -> None:
        with self._op_lock:
            self._stop()
