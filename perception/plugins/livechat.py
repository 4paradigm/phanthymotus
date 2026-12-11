"""livechat — 读取直播间弹幕、礼物与互动事件，送入画布与对话闭环。

与 `stream` 卡片对称：`stream` 把机器人的画面和声音推出画布，`livechat` 把直播间
观众的弹幕、礼物、醒目留言（SC）等实时事件读回机器人，供 `agent-core`、`tts` 或
动作卡片响应。

属于感知层（`type: sensor`）通用能力：只依赖网络直播间协议，与机器人本体无关。
支持 B 站（Bilibili）、Twitch、斗鱼（Douyu）、虎牙（Huya）公开弹幕协议及离线
`mock` 源，根据房间链接域名自动识别平台并提取房间号，无需在设置页维护预设表或 Cookie。

提供两种消费方式：
1. 持续事件流：`topic_out` 发布标准化 `data/json` 事件（支持进房消息过滤）。
2. 主动拉取：`action: "read"` 返回缓冲区内的最新弹幕/礼物与计数摘要，方便
   `agent-core` 在说话间隙统一阅读并回复，避免刷屏打断对话。
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import json
import logging
import os
import struct
import threading
import time

from plugins.livechat_protocols import (
    SimpleWebSocket,
    _BILI_HEADERS,
    _DOUYU_HEADERS,
    _DOUYU_TLS_CIPHERS,
    _DOUYU_WS_URLS,
    _HUYA_WS_HEADERS,
    _HUYA_WS_URL,
    _OP_AUTH_REPLY,
    _OP_HEARTBEAT,
    _OP_HEARTBEAT_REPLY,
    _OP_MESSAGE,
    _TWITCH_WS_URL,
    bounded_event,
    fetch_bili_room_meta,
    fetch_douyu_room_meta,
    fetch_huya_room_meta,
    format_twitch_join_commands,
    pack_bili_auth,
    pack_bili_frame,
    pack_douyu_frame,
    pack_huya_heartbeat,
    pack_huya_register,
    parse_bili_command,
    parse_douyu_message,
    parse_douyu_stt,
    parse_huya_push_events,
    parse_live_room,
    parse_twitch_irc_line,
    unpack_bili_frames,
    unpack_douyu_frames,
)

log = logging.getLogger(__name__)

CARD = "livechat"
PREFIX = "livechat"
TOPIC_FORMAT = "data/json"
OUTPUT_TOPIC = "/perception/livechat/events"

EVENT_TYPES = ("danmaku", "gift", "superchat", "guard", "enter")
DEFAULT_BUFFER_SIZE = 100
DEFAULT_READ_LIMIT = 20
HEARTBEAT_INTERVAL_S = 30.0
DOUYU_HEARTBEAT_INTERVAL_S = 45.0
TWITCH_HEARTBEAT_INTERVAL_S = 60.0
RECONNECT_BACKOFF_S = (1.0, 2.0, 5.0, 10.0)


def normalize_buffer_size(value, default: int = DEFAULT_BUFFER_SIZE) -> int:
    """Validate and coerce card-level buffer_size (10..1000)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, (bool, float)):
        raise ValueError("buffer_size 必须是 10 到 1000 之间的整数")
    try:
        size = int(value)
    except (TypeError, ValueError):
        raise ValueError("buffer_size 必须是 10 到 1000 之间的整数") from None
    if not 10 <= size <= 1000:
        raise ValueError("buffer_size 必须在 10 到 1000 之间")
    return size


def normalize_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value)


def summarize_events(events: list[dict]) -> dict:
    """Count events by type for agent-core read summary."""
    counts = {kind: 0 for kind in EVENT_TYPES}
    for ev in events:
        kind = ev.get("event")
        if kind in counts:
            counts[kind] += 1
    return counts


TOOLS = [{
    "name": CARD,
    "type": "sensor",
    "multiInstance": False,
    "annotations": {"readOnlyHint": False},
    "description": (
        "Read real-time danmaku, gifts, superchats and guard events from a live stream room "
        "(Bilibili, Twitch, Douyu, Huya, or mock — auto-detected from URL) "
        "as a ROS topic stream and via on-demand `read` polling."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "stop", "read", "disconnect", "info"],
                "default": "read",
                "description": (
                    "start: prepare publisher; "
                    "read: auto-connect or switch room if specified and fetch buffered danmaku/gifts; "
                    "disconnect: disconnect from the current live room; "
                    "stop: disconnect and stop card; info: inspect status"
                ),
            },
            "room": {
                "type": "string",
                "description": "直播间链接（B站/Twitch/斗鱼/虎牙）、B站房间号或 mock",
            },
            "include_enter": {
                "type": "boolean",
                "enum": [False, True],
                "oneOf": [
                    {"const": False, "title": "Chat & gifts only"},
                    {"const": True, "title": "Include join notices"},
                ],
                "default": False,
                "description": "Whether to include viewer join notices",
            },
            "buffer_size": {
                "type": "integer",
                "minimum": 10,
                "maximum": 1000,
                "default": DEFAULT_BUFFER_SIZE,
                "description": "缓存条数（10-1000，留空默认 100）",
            },
        },
        "required": ["action"],
        "x-action-params": {
            "start": {
                "params": ["room", "include_enter", "buffer_size"],
                "readOnly": False,
                "description": "Prepare publisher and connect when room is provided.",
            },
            "stop": {
                "params": [],
                "readOnly": False,
                "description": "Disconnect and stop the card.",
            },
            "read": {
                "params": ["room", "include_enter", "buffer_size"],
                "readOnly": False,
                "description": "Connect or switch room if needed and return buffered danmaku/gifts.",
            },
            "disconnect": {
                "params": [],
                "readOnly": False,
                "description": "Disconnect from the current live room and stop receiving events.",
            },
            "info": {
                "params": [],
                "readOnly": True,
                "description": "Inspect livechat status and buffer counters.",
            },
        },
    },
    "topic_in": [],
    "topic_out": [{"topic": OUTPUT_TOPIC, "format": TOPIC_FORMAT,
                   "desc": "Live room danmaku, gift and superchat JSON events"}],
}]


class LivechatPlugin:
    """Sensor plugin bridging live stream chat rooms into ROS2 and MCP."""

    PREFIX = PREFIX

    def __init__(
        self,
        config: dict,
        executor,
        *,
        ws_factory=None,
        meta_fetcher=None,
        douyu_meta_fetcher=None,
        huya_meta_fetcher=None,
    ):
        self.executor = executor
        self._ws_factory = ws_factory
        self._meta_fetcher = meta_fetcher or fetch_bili_room_meta
        self._douyu_meta_fetcher = douyu_meta_fetcher or fetch_douyu_room_meta
        self._huya_meta_fetcher = huya_meta_fetcher or fetch_huya_room_meta
        self._lifecycle_lock = threading.Lock()
        self._lock = threading.RLock()
        self._buffer_size = normalize_buffer_size((config or {}).get("buffer_size"), DEFAULT_BUFFER_SIZE)

        self._state = "idle"  # idle | connecting | running | error
        self._error: str | None = None
        self._active_platform: str | None = None
        self._active_room_id: str | None = None
        self._active_include_enter: bool = False
        self._room_title: str = ""
        self._popularity: int | None = None

        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._ws: SimpleWebSocket | None = None
        self._node = None
        self._pub = None

        self._seq = 0
        self._events: deque[dict] = deque(maxlen=self._buffer_size)

    def _open_ws(self, url: str, headers: dict[str, str], *, tls_ciphers: str | None = None):
        if self._ws_factory is not None:
            return self._ws_factory(url, headers)
        return SimpleWebSocket(url, headers=headers, tls_ciphers=tls_ciphers)

    def get_tools(self) -> list[dict]:
        return deepcopy(TOOLS)

    def _info(self) -> dict:
        with self._lock:
            out = {
                "state": self._state,
                "topic_out": [{"topic": OUTPUT_TOPIC, "format": TOPIC_FORMAT}],
                "buffer_size": self._buffer_size,
                "buffered_count": len(self._events),
                "last_seq": self._seq,
            }
            if self._active_room_id:
                out["room_id"] = self._active_room_id
                out["platform"] = self._active_platform
                out["include_enter"] = self._active_include_enter
            if self._room_title:
                out["room_title"] = self._room_title
            if self._popularity is not None:
                out["popularity"] = self._popularity
            if self._error:
                out["error"] = self._error
            return out

    def _ensure_publisher(self):
        if self._pub is not None:
            return
        from rclpy.node import Node
        from std_msgs.msg import String
        node = Node("livechat_sensor")
        pub = node.create_publisher(String, OUTPUT_TOPIC, 10)
        self.executor.add_node(node)
        self._node = node
        self._pub = pub

    def _dispose_publisher(self):
        with self._lock:
            node = self._node
            self._node = None
            self._pub = None
        if node is not None:
            try:
                self.executor.remove_node(node)
            except Exception:
                pass
            try:
                node.destroy_node()
            except Exception:
                pass

    def _emit_event(self, event: dict, *, session: threading.Event | None = None):
        bounded = bounded_event(event)
        with self._lock:
            if session is not None and self._stop_event is not session:
                return
            self._seq += 1
            enriched = {**bounded, "seq": self._seq}
            self._events.append(enriched)
            pub = self._pub
        if pub is not None:
            try:
                from std_msgs.msg import String
                msg = String()
                msg.data = json.dumps(enriched, ensure_ascii=False)
                pub.publish(msg)
            except Exception:
                log.debug("Failed to publish livechat event", exc_info=True)

    def _connect_resolved(
        self, platform: str, room_id: str, include_enter: bool, buffer_size: int
    ) -> dict:
        workers = {
            "mock": self._run_mock,
            "bilibili": self._run_bilibili,
            "douyu": self._run_douyu,
            "huya": self._run_huya,
            "twitch": self._run_twitch,
        }
        target = workers.get(platform)
        if target is None:
            return {"state": "error", "message": f"不支持的平台: {platform}"}

        with self._lock:
            if self._state in ("connecting", "running"):
                return {
                    "state": self._state,
                    "message": f"livechat 已在监听房间 {self._active_room_id}，请先 stop",
                    **self._info(),
                }
            try:
                self._ensure_publisher()
            except Exception as exc:
                return {"state": "error", "message": f"ROS 发布器初始化失败: {exc}"}

            old_stop = self._stop_event
            old_ws = self._ws
            old_thread = self._thread

            stop_event = threading.Event()
            self._stop_event = stop_event
            self._ws = None
            self._active_platform = platform
            self._active_room_id = room_id or "mock"
            self._active_include_enter = include_enter
            self._buffer_size = buffer_size
            self._room_title = ""
            self._popularity = None
            self._error = None
            self._events = deque(maxlen=buffer_size)
            self._state = "connecting"

            thread = threading.Thread(
                target=target,
                args=(self._active_room_id, stop_event),
                daemon=True,
                name=f"livechat-{platform}",
            )
            self._thread = thread

        # Stop any lingering worker (e.g. retrying from error state) outside the lock
        if old_stop is not None:
            old_stop.set()
        if old_ws is not None:
            old_ws.close()
        if old_thread is not None and old_thread is not threading.current_thread():
            old_thread.join(timeout=2.0)

        with self._lock:
            if self._stop_event is stop_event and not stop_event.is_set():
                thread.start()
            return {
                "state": self._state,
                "platform": platform,
                "room_id": self._active_room_id,
                "include_enter": self._active_include_enter,
                "buffer_size": self._buffer_size,
                "topic_out": [{"topic": OUTPUT_TOPIC, "format": TOPIC_FORMAT}],
            }

    def _start(self, args: dict) -> dict:
        with self._lifecycle_lock:
            try:
                buf_size = normalize_buffer_size(args.get("buffer_size"), default=self._buffer_size)
            except ValueError as exc:
                return {"state": "error", "message": str(exc)}

            want_room = str(args.get("room") or "").strip()
            if not want_room:
                with self._lock:
                    if buf_size != self._buffer_size:
                        self._buffer_size = buf_size
                        self._events = deque(self._events, maxlen=buf_size)
                    if self._state in ("connecting", "running"):
                        return {
                            "state": self._state,
                            "message": f"livechat 已在监听房间 {self._active_room_id}，请先 stop",
                            **self._info(),
                        }
                    try:
                        self._ensure_publisher()
                    except Exception as exc:
                        return {"state": "error", "message": f"ROS 发布器初始化失败: {exc}"}
                    return {
                        "state": self._state,
                        "buffer_size": self._buffer_size,
                        "message": "已就绪，请填写直播间链接（B站/Twitch/斗鱼/虎牙）或房间号后执行 read",
                        "topic_out": [{"topic": OUTPUT_TOPIC, "format": TOPIC_FORMAT}],
                    }

            try:
                platform, room_id = parse_live_room(want_room)
            except ValueError as exc:
                return {"state": "error", "message": str(exc)}
            include_enter = normalize_bool(args.get("include_enter"), default=False)
            return self._connect_resolved(platform, room_id, include_enter, buf_size)

    def _disconnect_locked(self) -> dict:
        with self._lock:
            stop_event = self._stop_event
            ws = self._ws
            thread = self._thread
            self._stop_event = None
            self._ws = None
            self._thread = None
            self._state = "idle"
            self._active_room_id = None
            self._active_platform = None
            self._room_title = ""
            self._popularity = None
            self._error = None
        if stop_event is not None:
            stop_event.set()
        if ws is not None:
            ws.close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        return {"state": "idle"}

    def _disconnect(self) -> dict:
        with self._lifecycle_lock:
            return self._disconnect_locked()

    def _stop(self) -> dict:
        with self._lifecycle_lock:
            self._disconnect_locked()
            self._dispose_publisher()
            return {"state": "idle"}

    def _read(self, args: dict) -> dict:
        with self._lifecycle_lock:
            try:
                buf_size = normalize_buffer_size(args.get("buffer_size"), default=self._buffer_size)
            except ValueError as exc:
                return {"state": "error", "message": str(exc)}

            want_room = str(args.get("room") or "").strip()
            platform: str | None = None
            room_id: str | None = None
            if want_room:
                try:
                    platform, room_id = parse_live_room(want_room)
                except ValueError as exc:
                    return {"state": "error", "message": str(exc)}

            has_explicit_enter = ("include_enter" in args and args["include_enter"] is not None)
            with self._lock:
                has_active_room = self._active_room_id is not None
                if want_room:
                    need_switch = (
                        not has_active_room
                        or self._active_platform != platform
                        or self._active_room_id != room_id
                    )
                elif not has_active_room:
                    return {"state": "error", "message": "请填写直播间链接（B站/Twitch/斗鱼/虎牙）、房间号或 mock"}
                else:
                    need_switch = False
                default_enter = self._active_include_enter if has_active_room else False

            if need_switch:
                assert platform is not None and room_id is not None
                include_enter = (
                    normalize_bool(args["include_enter"], default=default_enter)
                    if has_explicit_enter
                    else default_enter
                )
                self._disconnect_locked()
                conn_res = self._connect_resolved(platform, room_id, include_enter, buf_size)
                if conn_res.get("state") == "error":
                    return conn_res
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    with self._lock:
                        if self._state == "error" or (self._state == "running" and self._events):
                            break
                    time.sleep(0.05)
            else:
                with self._lock:
                    if has_explicit_enter:
                        self._active_include_enter = normalize_bool(
                            args["include_enter"], default=self._active_include_enter
                        )
                    if buf_size != self._buffer_size:
                        self._buffer_size = buf_size
                        self._events = deque(self._events, maxlen=buf_size)

            with self._lock:
                selected = list(self._events)[-DEFAULT_READ_LIMIT:]
                out = {
                    "state": self._state,
                    "platform": self._active_platform,
                    "room_id": self._active_room_id,
                    "events": selected,
                    "count": len(selected),
                    "total_matched": len(self._events),
                    "buffer_size": self._buffer_size,
                    "last_seq": self._seq,
                    "summary": summarize_events(selected),
                }
                if self._error:
                    out["error"] = self._error
                return out

    def _attach_ws(self, ws, stop_event: threading.Event) -> bool:
        with self._lock:
            if self._stop_event is not stop_event:
                ws.close()
                return False
            self._ws = ws
        return True

    def _mark_running(self, stop_event: threading.Event):
        with self._lock:
            if self._stop_event is stop_event:
                self._state = "running"
                self._error = None

    def _record_error_and_wait(self, exc: Exception, attempt: int, stop_event: threading.Event) -> bool:
        if stop_event.is_set():
            return False
        with self._lock:
            if self._stop_event is not stop_event:
                return False
            self._state = "error"
            self._error = f"连接异常: {exc}"
        delay = RECONNECT_BACKOFF_S[min(attempt, len(RECONNECT_BACKOFF_S) - 1)]
        stop_event.wait(delay)
        return not stop_event.is_set()

    def _detach_ws(self, ws):
        with self._lock:
            if self._ws is ws:
                self._ws = None
        if ws is not None:
            ws.close()

    def _run_mock(self, room_id: str, stop_event: threading.Event):
        with self._lock:
            if self._stop_event is not stop_event:
                return
            self._state = "running"
            self._room_title = "Mock Live Room"
            self._popularity = 100
        self._emit_event({
            "platform": "mock",
            "room_id": room_id,
            "event": "danmaku",
            "user": "测试观众",
            "uid": "10001",
            "text": "你好机器人",
            "ts": round(time.time(), 3),
        }, session=stop_event)
        while not stop_event.wait(0.5):
            pass

    def _run_bilibili(self, room_id: str, stop_event: threading.Event):
        attempt = 0
        while not stop_event.is_set():
            ws = None
            try:
                meta = self._meta_fetcher(room_id)
                real_room_id = int(meta["real_room_id"])
                ws_url = meta["ws_urls"][attempt % len(meta["ws_urls"])]
                with self._lock:
                    if self._stop_event is not stop_event:
                        return
                    if meta.get("title"):
                        self._room_title = meta["title"]

                ws = self._open_ws(ws_url, dict(_BILI_HEADERS))
                if not self._attach_ws(ws, stop_event):
                    return
                ws.connect()
                ws.send_binary(pack_bili_auth(
                    real_room_id,
                    token=meta.get("token", ""),
                    uid=int(meta.get("uid") or 0),
                    buvid=meta.get("buvid3", ""),
                ))

                last_hb = time.monotonic()
                self._mark_running(stop_event)
                attempt = 0

                while not stop_event.is_set():
                    now = time.monotonic()
                    if now - last_hb >= HEARTBEAT_INTERVAL_S:
                        ws.send_binary(pack_bili_frame(_OP_HEARTBEAT, b"[object Object]"))
                        last_hb = now

                    frame = ws.recv()
                    if frame is None:
                        continue
                    _opcode, raw_payload = frame
                    for op, body in unpack_bili_frames(raw_payload):
                        if op == _OP_AUTH_REPLY:
                            try:
                                auth_resp = json.loads(body.decode("utf-8", errors="replace")) if body else {}
                            except Exception:
                                auth_resp = {}
                            code = auth_resp.get("code", 0) if isinstance(auth_resp, dict) else 0
                            if code != 0:
                                raise ConnectionError(f"B 站认证失败: code={code}")
                        elif op == _OP_HEARTBEAT_REPLY and len(body) >= 4:
                            pop = struct.unpack_from(">I", body, 0)[0]
                            with self._lock:
                                if self._stop_event is stop_event:
                                    self._popularity = pop
                        elif op == _OP_MESSAGE:
                            try:
                                msg_json = json.loads(body.decode("utf-8", errors="replace"))
                                with self._lock:
                                    inc_enter = self._active_include_enter
                                ev = parse_bili_command(
                                    msg_json,
                                    room_id=str(real_room_id),
                                    include_enter=inc_enter,
                                )
                            except Exception:
                                continue
                            if ev is not None:
                                self._emit_event(ev, session=stop_event)
            except Exception as exc:
                if not self._record_error_and_wait(exc, attempt, stop_event):
                    break
                attempt += 1
            finally:
                self._detach_ws(ws)

    def _run_douyu(self, room_id: str, stop_event: threading.Event):
        attempt = 0
        while not stop_event.is_set():
            ws = None
            try:
                meta = self._douyu_meta_fetcher(room_id)
                real_rid = str(meta["real_room_id"])
                with self._lock:
                    if self._stop_event is not stop_event:
                        return
                    if meta.get("title"):
                        self._room_title = meta["title"]

                ws_url = _DOUYU_WS_URLS[attempt % len(_DOUYU_WS_URLS)]
                ws = self._open_ws(ws_url, dict(_DOUYU_HEADERS), tls_ciphers=_DOUYU_TLS_CIPHERS)
                if not self._attach_ws(ws, stop_event):
                    return
                ws.connect()
                ws.send_binary(pack_douyu_frame(f"type@=loginreq/roomid@={real_rid}/"))
                ws.send_binary(pack_douyu_frame(f"type@=joingroup/rid@={real_rid}/gid@=-9999/"))

                last_hb = time.monotonic()
                self._mark_running(stop_event)
                attempt = 0

                while not stop_event.is_set():
                    now = time.monotonic()
                    if now - last_hb >= DOUYU_HEARTBEAT_INTERVAL_S:
                        ws.send_binary(pack_douyu_frame("type@=mrkl/"))
                        last_hb = now

                    frame = ws.recv()
                    if frame is None:
                        continue
                    _opcode, raw_payload = frame
                    with self._lock:
                        inc_enter = self._active_include_enter
                    for stt_raw in unpack_douyu_frames(raw_payload):
                        ev = parse_douyu_message(
                            parse_douyu_stt(stt_raw),
                            room_id=real_rid,
                            include_enter=inc_enter,
                        )
                        if ev is not None:
                            self._emit_event(ev, session=stop_event)
            except Exception as exc:
                if not self._record_error_and_wait(exc, attempt, stop_event):
                    break
                attempt += 1
            finally:
                self._detach_ws(ws)

    def _run_huya(self, room_id: str, stop_event: threading.Event):
        attempt = 0
        while not stop_event.is_set():
            ws = None
            try:
                meta = self._huya_meta_fetcher(room_id)
                uid = str(meta["uid"])
                with self._lock:
                    if self._stop_event is not stop_event:
                        return
                    if meta.get("title"):
                        self._room_title = meta["title"]

                ws = self._open_ws(_HUYA_WS_URL, dict(_HUYA_WS_HEADERS))
                if not self._attach_ws(ws, stop_event):
                    return
                ws.connect()
                ws.send_binary(pack_huya_register(uid))

                last_hb = time.monotonic()
                self._mark_running(stop_event)
                attempt = 0

                while not stop_event.is_set():
                    now = time.monotonic()
                    if now - last_hb >= HEARTBEAT_INTERVAL_S:
                        ws.send_binary(pack_huya_heartbeat())
                        ws.send_ping(b"hb")
                        last_hb = now

                    frame = ws.recv()
                    if frame is None:
                        continue
                    _opcode, raw_payload = frame
                    for ev in parse_huya_push_events(raw_payload, room_id=str(room_id)):
                        self._emit_event(ev, session=stop_event)
            except Exception as exc:
                if not self._record_error_and_wait(exc, attempt, stop_event):
                    break
                attempt += 1
            finally:
                self._detach_ws(ws)

    def _run_twitch(self, channel: str, stop_event: threading.Event):
        attempt = 0
        while not stop_event.is_set():
            ws = None
            try:
                nick = f"justinfan{10000 + (int.from_bytes(os.urandom(2), 'big') % 89999)}"
                ws = self._open_ws(_TWITCH_WS_URL, {})
                if not self._attach_ws(ws, stop_event):
                    return
                ws.connect()
                for line in format_twitch_join_commands(channel, nick):
                    ws.send_text(line)

                with self._lock:
                    if self._stop_event is stop_event:
                        self._room_title = f"twitch.tv/{channel}"
                last_hb = time.monotonic()
                self._mark_running(stop_event)
                attempt = 0

                while not stop_event.is_set():
                    now = time.monotonic()
                    if now - last_hb >= TWITCH_HEARTBEAT_INTERVAL_S:
                        ws.send_text("PING :tmi.twitch.tv")
                        last_hb = now

                    frame = ws.recv()
                    if frame is None:
                        continue
                    _opcode, raw_payload = frame
                    text = raw_payload.decode("utf-8", errors="replace") if isinstance(raw_payload, (bytes, bytearray)) else str(raw_payload)
                    with self._lock:
                        inc_enter = self._active_include_enter
                    for irc_line in text.splitlines():
                        pong, ev = parse_twitch_irc_line(
                            irc_line,
                            room_id=channel,
                            self_nick=nick,
                            include_enter=inc_enter,
                        )
                        if pong:
                            ws.send_text(pong)
                        if ev is not None:
                            self._emit_event(ev, session=stop_event)
            except Exception as exc:
                if not self._record_error_and_wait(exc, attempt, stop_event):
                    break
                attempt += 1
            finally:
                self._detach_ws(ws)

    def dispatch(self, name: str, args: dict):
        if name != CARD:
            return None
        action = (args or {}).get("action") or "read"
        if action == "start":
            return self._start(args or {})
        if action == "stop":
            return self._stop()
        if action == "read":
            return self._read(args or {})
        if action == "disconnect":
            return self._disconnect()
        if action == "info":
            return self._info()
        return None

    def shutdown(self):
        self._stop()
