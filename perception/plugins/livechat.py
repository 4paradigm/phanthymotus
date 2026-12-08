"""livechat — 读取直播间弹幕、礼物与互动事件，送入画布与对话闭环。

与 `stream` 卡片对称：`stream` 把机器人的画面和声音推出画布，`livechat` 把直播间
观众的弹幕、礼物、醒目留言（SC）等实时事件读回机器人，供 `agent-core`、`tts` 或
动作卡片响应。

属于感知层（`type: sensor`）通用能力：只依赖网络直播间协议，与机器人本体无关。
V1 优先支持 B 站（Bilibili）公开直播间协议（WebSocket + zlib 解包，无需额外第三方
依赖），并预留 `platform` 适配器扩展点与离线 `mock` 源。

提供两种消费方式：
1. 持续事件流：`topic_out` 发布标准化 `data/json` 事件（支持进房消息过滤）。
2. 主动拉取：`action: "recent"` 返回缓冲区内的最新弹幕/礼物与计数摘要，方便
   `agent-core` 在说话间隙统一阅读并回复，避免刷屏打断对话。
"""

from __future__ import annotations

import base64
from collections import deque
import hashlib
import json
import logging
import os
import socket
import ssl
import struct
import threading
import time
from urllib.parse import urlencode, urlsplit
import zlib

import requests

log = logging.getLogger(__name__)

CARD = "livechat"
PREFIX = "livechat"
TOPIC_FORMAT = "data/json"
OUTPUT_TOPIC = "/perception/livechat/events"

PLATFORMS = ("bilibili", "mock")
EVENT_TYPES = ("danmaku", "gift", "superchat", "guard", "enter")
DEFAULT_BUFFER_SIZE = 100
DEFAULT_RECENT_LIMIT = 20
MAX_USER_LEN = 64
MAX_CONTENT_LEN = 500
MAX_TEXT_LEN = 600
HEARTBEAT_INTERVAL_S = 30.0
RECONNECT_BACKOFF_S = (1.0, 2.0, 5.0, 10.0)
HTTP_TIMEOUT_S = 8.0
WS_RECV_TIMEOUT_S = 1.0
MAX_WS_HANDSHAKE_BYTES = 64 * 1024
MAX_WS_FRAME_BYTES = 8 * 1024 * 1024
MAX_ZLIB_BYTES = 16 * 1024 * 1024

_BILI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://live.bilibili.com/",
}
_BILI_FALLBACK_WS = "wss://broadcastlv.chat.bilibili.com:443/sub"
_OP_HEARTBEAT = 2
_OP_HEARTBEAT_REPLY = 3
_OP_MESSAGE = 5
_OP_AUTH = 7
_OP_AUTH_REPLY = 8

CONFIG_PARAMS = ("rooms", "cookie", "buffer_size")


# ── 纯逻辑与协议编解码（无 ROS 也可独立测试） ───────────────────────────────

def normalize_room_id(value) -> str:
    """Validate and normalize a live room identifier (accepts digits or live URL)."""
    text = str(value or "").strip()
    if not text:
        return ""
    if "://" in text:
        path = urlsplit(text).path.strip("/")
        seg = path.split("/")[-1] if path else ""
        if seg.isdigit() and int(seg) > 0:
            return str(int(seg))
    if not text.isdigit() or int(text) <= 0:
        raise ValueError(f"room_id 必须是正整数房间号或直播间链接，收到: {value!r}")
    return str(int(text))


def normalize_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value)


def validate_rooms(table) -> dict[str, dict[str, str]]:
    """Validate named room presets: name -> {platform, room_id}."""
    if table is None:
        return {}
    if not isinstance(table, dict):
        raise ValueError("rooms 必须是 {名字: {platform, room_id}} 映射表")
    out: dict[str, dict[str, str]] = {}
    for raw_name, entry in table.items():
        name = str(raw_name or "").strip()
        if not name:
            raise ValueError("rooms 中存在空房间名")
        if not isinstance(entry, dict):
            raise ValueError(f"rooms[{name!r}] 必须是包含 platform 和 room_id 的对象")
        platform = str(entry.get("platform", "bilibili")).strip().lower()
        if platform not in PLATFORMS:
            raise ValueError(f"rooms[{name!r}].platform 必须是 {', '.join(PLATFORMS)} 之一")
        room_id = normalize_room_id(entry.get("room_id", ""))
        if platform == "bilibili" and not room_id:
            raise ValueError(f"rooms[{name!r}].room_id 不能为空")
        out[name] = {"platform": platform, "room_id": room_id or "mock"}
    return out


def normalize_options(raw: dict) -> dict:
    """Validate and coerce livechat static config options."""
    opts = dict(raw or {})
    rooms = validate_rooms(opts.get("rooms"))
    cookie = str(opts.get("cookie") or "").strip()
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cookie):
        raise ValueError("cookie 不能包含换行或控制字符")
    try:
        buffer_size = int(opts.get("buffer_size", DEFAULT_BUFFER_SIZE))
    except (TypeError, ValueError):
        raise ValueError("buffer_size 必须是整数") from None
    if not 10 <= buffer_size <= 1000:
        raise ValueError("buffer_size 必须在 10 到 1000 之间")
    return {
        "rooms": rooms,
        "cookie": cookie,
        "buffer_size": buffer_size,
    }


def parse_cookie_fields(cookie: str) -> tuple[int, str]:
    """Extract (uid, buvid3) from a raw Cookie header string."""
    uid = 0
    buvid3 = ""
    for part in str(cookie or "").split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        key = k.strip()
        val = v.strip()
        if key == "DedeUserID" and val.isdigit():
            uid = int(val)
        elif key == "buvid3" and val:
            buvid3 = val
    return uid, buvid3


def pack_bili_frame(op: int, body: bytes, protover: int = 1, seq: int = 1) -> bytes:
    """Pack a single Bilibili live WebSocket binary packet."""
    header = struct.pack(">IHHII", 16 + len(body), 16, protover, op, seq)
    return header + body


def pack_bili_auth(room_id: int, token: str = "", uid: int = 0, buvid: str = "") -> bytes:
    """Build the Bilibili room authentication packet (op=7)."""
    payload = {
        "uid": int(uid),
        "roomid": int(room_id),
        "protover": 2,
        "platform": "web",
        "type": 2,
        "key": str(token or ""),
    }
    if buvid:
        payload["buvid"] = buvid
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return pack_bili_frame(_OP_AUTH, body, protover=1, seq=1)


def unpack_bili_frames(data: bytes) -> list[tuple[int, bytes]]:
    """Decode Bilibili live binary packets (handling stacked and zlib-compressed payloads)."""
    out: list[tuple[int, bytes]] = []
    offset = 0
    length = len(data)
    while offset + 16 <= length:
        total_len, header_len, protover, op, _seq = struct.unpack_from(">IHHII", data, offset)
        if total_len < header_len or header_len < 16 or offset + total_len > length:
            break
        body = data[offset + header_len : offset + total_len]
        offset += total_len
        if op == _OP_MESSAGE:
            if protover == 2:
                try:
                    decomp = zlib.decompressobj()
                    decompressed = decomp.decompress(body, MAX_ZLIB_BYTES)
                    if decomp.unconsumed_tail:
                        continue
                except zlib.error:
                    continue
                out.extend(unpack_bili_frames(decompressed))
            elif protover == 3:
                try:
                    import brotli  # optional runtime dependency
                    dec = brotli.Decompressor()
                    parts = []
                    total_out = 0
                    for i in range(0, len(body), 65536):
                        chunk = dec.process(body[i : i + 65536], MAX_ZLIB_BYTES - total_out)
                        total_out += len(chunk)
                        if total_out > MAX_ZLIB_BYTES or (not dec.is_finished() and total_out >= MAX_ZLIB_BYTES):
                            raise ValueError("brotli payload exceeds limit")
                        parts.append(chunk)
                    if not dec.is_finished():
                        continue
                    decompressed = b"".join(parts)
                except Exception:
                    continue
                out.extend(unpack_bili_frames(decompressed))
            else:
                out.append((op, body))
        else:
            out.append((op, body))
    return out


def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while idx < len(buf):
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7
        if shift >= 70:
            raise ValueError("overlong varint")
    raise ValueError("truncated varint")


def decode_proto_fields(data: bytes) -> dict[int, list]:
    """Minimal zero-dependency protobuf wire decoder for Bilibili *_V2 payloads."""
    fields: dict[int, list] = {}
    idx = 0
    length = len(data)
    while idx < length:
        try:
            key, idx = _read_varint(data, idx)
        except ValueError:
            break
        fn = key >> 3
        wt = key & 0x07
        if wt == 0:
            try:
                val, idx = _read_varint(data, idx)
            except ValueError:
                break
            fields.setdefault(fn, []).append(val)
        elif wt == 1:
            if idx + 8 > length:
                break
            fields.setdefault(fn, []).append(data[idx : idx + 8])
            idx += 8
        elif wt == 2:
            try:
                size, idx = _read_varint(data, idx)
            except ValueError:
                break
            if idx + size > length:
                break
            fields.setdefault(fn, []).append(data[idx : idx + size])
            idx += size
        elif wt == 5:
            if idx + 4 > length:
                break
            fields.setdefault(fn, []).append(data[idx : idx + 4])
            idx += 4
        else:
            break
    return fields


def _pb_str(fields: dict[int, list], fn: int, default: str = "") -> str:
    vals = fields.get(fn)
    if not vals:
        return default
    raw = vals[0]
    return raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)


def _pb_int(fields: dict[int, list], fn: int, default: int = 0) -> int:
    vals = fields.get(fn)
    if not vals:
        return default
    raw = vals[0]
    return int(raw) if isinstance(raw, int) else default


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clip(text: str, limit: int) -> str:
    s = str(text or "")
    return s if len(s) <= limit else s[:limit] + "…"


def _format_user_tag(user: str, uid: str) -> str:
    return f"{user}({uid})" if uid and uid != "0" else user


def _bounded_event(event: dict) -> dict:
    """Cap externally sourced string fields to prevent unbounded memory/MCP payloads."""
    out = dict(event)
    if "user" in out:
        out["user"] = _clip(out["user"], MAX_USER_LEN)
    if "content" in out:
        out["content"] = _clip(out["content"], MAX_CONTENT_LEN)
    if "gift_name" in out:
        out["gift_name"] = _clip(out["gift_name"], MAX_USER_LEN)
    if "text" in out:
        out["text"] = _clip(out["text"], MAX_TEXT_LEN)
    return out


def parse_bili_command(payload: dict, *, room_id: str, include_enter: bool = False) -> dict | None:
    """Normalize a Bilibili live JSON command into a unified livechat event dict."""
    if not isinstance(payload, dict):
        return None
    cmd = str(payload.get("cmd") or "")
    base_cmd = cmd.split(":", 1)[0]
    now = time.time()

    if base_cmd == "DANMU_MSG":
        info = payload.get("info")
        if not isinstance(info, list) or len(info) < 3:
            return None
        content = str(info[1] or "").strip()
        if not content:
            return None
        user_info = info[2] if isinstance(info[2], list) else []
        user = str(user_info[1] if len(user_info) > 1 else "未知用户")
        uid = str(user_info[0] if len(user_info) > 0 else "")
        meta = info[0] if isinstance(info[0], list) else []
        ts_ms = _safe_float(meta[4], now * 1000.0) if len(meta) > 4 else now * 1000.0
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "danmaku",
            "user": user,
            "uid": uid,
            "content": content,
            "text": f"{_format_user_tag(user, uid)}: {content}",
            "ts": round(ts_ms / 1000.0, 3),
        }

    if base_cmd == "SEND_GIFT":
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        user = str(data.get("uname") or "未知用户")
        uid = str(data.get("uid") or "")
        gift_name = str(data.get("giftName") or "礼物")
        count = _safe_int(data.get("num"), 1) or 1
        coin_type = str(data.get("coin_type") or "")
        total_coin = _safe_float(data.get("total_coin"), 0.0)
        price_rmb = round(total_coin / 1000.0, 2) if coin_type == "gold" else 0.0
        price_str = f" (¥{price_rmb})" if price_rmb > 0 else ""
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "gift",
            "user": user,
            "uid": uid,
            "gift_name": gift_name,
            "count": count,
            "coin_type": coin_type,
            "price_rmb": price_rmb,
            "text": f"[礼物] {_format_user_tag(user, uid)} 送出 {gift_name}×{count}{price_str}",
            "ts": round(_safe_float(data.get("timestamp"), now), 3),
        }

    if base_cmd == "SEND_GIFT_V2":
        data = payload.get("data")
        if not isinstance(data, dict) or not data.get("pb"):
            return None
        try:
            top = decode_proto_fields(base64.b64decode(data["pb"]))
        except Exception:
            return None
        detail_raw = (top.get(10) or [b""])[0]
        detail = decode_proto_fields(detail_raw) if isinstance(detail_raw, (bytes, bytearray)) else {}
        user = _pb_str(top, 2, "未知用户")
        uid = str(_pb_int(top, 1, 0) or "")
        gift_name = _pb_str(detail, 2, "礼物")
        count = _pb_int(detail, 3, 1) or 1
        coin_type = _pb_str(detail, 8, "")
        total_coin = float(_pb_int(detail, 7, 0) or _pb_int(detail, 6, 0))
        price_rmb = round(total_coin / 1000.0, 2) if coin_type == "gold" else 0.0
        price_str = f" (¥{price_rmb})" if price_rmb > 0 else ""
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "gift",
            "user": user,
            "uid": uid,
            "gift_name": gift_name,
            "count": count,
            "coin_type": coin_type,
            "price_rmb": price_rmb,
            "text": f"[礼物] {_format_user_tag(user, uid)} 送出 {gift_name}×{count}{price_str}",
            "ts": round(float(_pb_int(detail, 10, 0) or now), 3),
        }

    if base_cmd == "SUPER_CHAT_MESSAGE":
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        uinfo = data.get("user_info") if isinstance(data.get("user_info"), dict) else {}
        user = str(uinfo.get("uname") or "未知用户")
        uid = str(data.get("uid") or "")
        content = str(data.get("message") or "").strip()
        price_rmb = _safe_float(data.get("price"), 0.0)
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "superchat",
            "user": user,
            "uid": uid,
            "content": content,
            "text": f"[SC ¥{price_rmb}] {_format_user_tag(user, uid)}: {content}",
            "price_rmb": price_rmb,
            "ts": round(_safe_float(data.get("ts"), now), 3),
        }

    if base_cmd == "GUARD_BUY":
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        user = str(data.get("username") or "未知用户")
        uid = str(data.get("uid") or "")
        gift_name = str(data.get("gift_name") or "大航海")
        count = _safe_int(data.get("num"), 1) or 1
        price_rmb = round(_safe_float(data.get("price"), 0.0) / 1000.0, 2)
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "guard",
            "user": user,
            "uid": uid,
            "gift_name": gift_name,
            "count": count,
            "price_rmb": price_rmb,
            "text": f"[大航海] {_format_user_tag(user, uid)} 开通 {gift_name}×{count} (¥{price_rmb})",
            "ts": round(_safe_float(data.get("start_time"), now), 3),
        }

    if base_cmd == "INTERACT_WORD" and include_enter:
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        if _safe_int(data.get("msg_type"), 1) != 1:
            return None
        user = str(data.get("uname") or "未知用户")
        uid = str(data.get("uid") or "")
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "enter",
            "user": user,
            "uid": uid,
            "text": f"[进房] {_format_user_tag(user, uid)} 进入直播间",
            "ts": round(_safe_float(data.get("timestamp"), now), 3),
        }

    if base_cmd == "INTERACT_WORD_V2" and include_enter:
        data = payload.get("data")
        if not isinstance(data, dict) or not data.get("pb"):
            return None
        try:
            top = decode_proto_fields(base64.b64decode(data["pb"]))
        except Exception:
            return None
        if _pb_int(top, 5, 1) != 1:
            return None
        user = _pb_str(top, 2, "未知用户")
        uid = str(_pb_int(top, 1, 0) or "")
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "enter",
            "user": user,
            "uid": uid,
            "text": f"[进房] {_format_user_tag(user, uid)} 进入直播间",
            "ts": round(float(_pb_int(top, 7, 0) or now), 3),
        }

    return None


def summarize_events(events: list[dict]) -> dict:
    """Count events by type for agent-core recent summary."""
    counts = {kind: 0 for kind in EVENT_TYPES}
    for ev in events:
        kind = ev.get("event")
        if kind in counts:
            counts[kind] += 1
    return counts


# ── 轻量 RFC6455 客户端（纯标准库，无额外容器依赖） ───────────────────────────

class SimpleWebSocket:
    """Minimal RFC6455 client over socket/ssl for binary/text frames."""

    def __init__(self, url: str, headers: dict[str, str] | None = None,
                 timeout: float = HTTP_TIMEOUT_S):
        self.url = url
        self.headers = dict(headers or {})
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._rx = bytearray()

    def connect(self):
        parsed = urlsplit(self.url)
        scheme = parsed.scheme.lower()
        host = parsed.hostname
        if not host:
            raise ValueError(f"无效 WebSocket 地址: {self.url}")
        port = parsed.port or (443 if scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        raw = socket.create_connection((host, port), timeout=self.timeout)
        if scheme == "wss":
            ctx = ssl.create_default_context()
            sock: socket.socket = ctx.wrap_socket(raw, server_hostname=host)
        else:
            sock = raw
        sock.settimeout(self.timeout)
        self._sock = sock

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req_headers = {
            "Host": f"{host}:{port}" if parsed.port else host,
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Key": key,
            "Sec-WebSocket-Version": "13",
            **self.headers,
        }
        lines = [f"GET {path} HTTP/1.1"]
        for k, v in req_headers.items():
            ks, vs = str(k), str(v)
            if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in ks + vs):
                raise ValueError("WebSocket 请求头包含非法控制字符")
            lines.append(f"{ks}: {vs}")
        lines.append("\r\n")
        sock.sendall("\r\n".join(lines).encode("utf-8"))

        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket 握手连接意外关闭")
            buf.extend(chunk)
            if len(buf) > MAX_WS_HANDSHAKE_BYTES:
                raise ValueError("WebSocket 握手响应头过大")
        head, rest = buf.split(b"\r\n\r\n", 1)
        self._rx.extend(rest)
        status_line = head.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
        if " 101 " not in status_line:
            raise ConnectionError(f"WebSocket 握手失败: {status_line}")

        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept.encode("ascii") not in head:
            raise ConnectionError("WebSocket Sec-WebSocket-Accept 校验失败")
        sock.settimeout(WS_RECV_TIMEOUT_S)

    def _read_exact(self, n: int) -> bytes:
        assert self._sock is not None
        while len(self._rx) < n:
            chunk = self._sock.recv(max(4096, n - len(self._rx)))
            if not chunk:
                raise EOFError("WebSocket 连接已断开")
            self._rx.extend(chunk)
        data = bytes(self._rx[:n])
        del self._rx[:n]
        return data

    def send_frame(self, opcode: int, payload: bytes):
        if self._sock is None:
            raise ConnectionError("WebSocket 未连接")
        mask = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def send_binary(self, payload: bytes):
        self.send_frame(0x2, payload)

    def _read_one_frame(self) -> tuple[bool, int, bytes] | None:
        try:
            b1, b2 = self._read_exact(2)
        except socket.timeout:
            return None
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack(">H", self._read_exact(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self._read_exact(8))[0]
        if length > MAX_WS_FRAME_BYTES:
            raise ValueError(f"WebSocket 帧过大: {length} bytes")
        mask = self._read_exact(4) if masked else b""
        payload = self._read_exact(length)
        if masked:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return fin, opcode, payload

    def recv(self) -> tuple[int, bytes] | None:
        """Read one WebSocket message (reassembling fragmented frames), or None on timeout."""
        msg_opcode = None
        chunks: list[bytes] = []
        total = 0
        while True:
            frame = self._read_one_frame()
            if frame is None:
                if msg_opcode is None:
                    return None
                continue
            fin, opcode, payload = frame
            if opcode == 0x9:  # ping -> pong (may arrive mid-fragmentation)
                self.send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                raise EOFError("服务器关闭 WebSocket 连接")
            if opcode == 0x0:
                if msg_opcode is None:
                    raise ValueError("收到未预期的 WebSocket continuation 帧")
            else:
                if msg_opcode is not None:
                    raise ValueError("收到未完成分片前的新 WebSocket 数据帧")
                msg_opcode = opcode
            total += len(payload)
            if total > MAX_WS_FRAME_BYTES:
                raise ValueError(f"WebSocket 分片消息过大: {total} bytes")
            chunks.append(payload)
            if fin:
                return msg_opcode, b"".join(chunks)

    def close(self):
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


_WBI_MIXIN_TAB = (
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
)


def sign_bili_wbi_params(params: dict, img_key: str, sub_key: str, *, wts: int | None = None) -> dict:
    """Sign query parameters using Bilibili's WBI algorithm."""
    raw = img_key + sub_key
    mixin_key = "".join(raw[i] for i in _WBI_MIXIN_TAB if i < len(raw))[:32]
    signed = {
        k: "".join(ch for ch in str(v) if ch not in "!'()*")
        for k, v in params.items()
    }
    signed["wts"] = int(wts if wts is not None else time.time())
    ordered = dict(sorted(signed.items()))
    query = urlencode(ordered)
    ordered["w_rid"] = hashlib.md5((query + mixin_key).encode("utf-8")).hexdigest()
    return ordered


def _fetch_bili_wbi_keys(headers: dict) -> tuple[str, str]:
    resp = requests.get(
        "https://api.bilibili.com/x/web-interface/nav",
        headers=headers,
        timeout=HTTP_TIMEOUT_S,
    ).json()
    wbi = ((resp.get("data") or {}).get("wbi_img")) or {}
    img_url = str(wbi.get("img_url") or "")
    sub_url = str(wbi.get("sub_url") or "")
    img_key = img_url.rsplit("/", 1)[-1].split(".", 1)[0]
    sub_key = sub_url.rsplit("/", 1)[-1].split(".", 1)[0]
    return img_key, sub_key


def fetch_bili_room_meta(room_id: str, cookie: str = "") -> dict:
    """Fetch real room_id, room title, danmaku token and ws host list."""
    headers = dict(_BILI_HEADERS)
    if cookie:
        headers["Cookie"] = cookie

    real_room_id = int(room_id)
    title = ""
    live_status = None
    try:
        resp = requests.get(
            "https://api.live.bilibili.com/room/v1/Room/get_info",
            params={"room_id": room_id},
            headers=headers,
            timeout=HTTP_TIMEOUT_S,
        )
        data = resp.json()
        if data.get("code") == 0 and isinstance(data.get("data"), dict):
            info = data["data"]
            real_room_id = int(info.get("room_id") or real_room_id)
            title = str(info.get("title") or "")
            live_status = info.get("live_status")
    except Exception as exc:
        log.debug("get_info failed for room %s: %s", room_id, type(exc).__name__)

    uid, buvid3 = parse_cookie_fields(cookie)
    if not buvid3:
        try:
            spi = requests.get(
                "https://api.bilibili.com/x/frontend/finger/spi",
                headers=headers,
                timeout=HTTP_TIMEOUT_S,
            ).json()
            buvid3 = str((spi.get("data") or {}).get("b_3") or "")
        except Exception:
            pass

    token = ""
    ws_urls: list[str] = []
    try:
        req_headers = dict(headers)
        if buvid3 and "buvid3=" not in req_headers.get("Cookie", ""):
            existing = req_headers.get("Cookie", "")
            req_headers["Cookie"] = f"{existing}; buvid3={buvid3}".lstrip("; ")
        danmu_params: dict = {"id": real_room_id, "type": 0}
        try:
            img_key, sub_key = _fetch_bili_wbi_keys(req_headers)
            if img_key and sub_key:
                danmu_params = sign_bili_wbi_params(danmu_params, img_key, sub_key)
        except Exception as exc:
            log.debug("fetch wbi keys failed: %s", type(exc).__name__)
        resp = requests.get(
            "https://api.live.bilibili.com/xlive/web-room/v1/index/getDanmuInfo",
            params=danmu_params,
            headers=req_headers,
            timeout=HTTP_TIMEOUT_S,
        )
        data = resp.json()
        if data.get("code") == 0 and isinstance(data.get("data"), dict):
            d = data["data"]
            token = str(d.get("token") or "")
            for host_info in d.get("host_list") or []:
                host = host_info.get("host")
                wss_port = host_info.get("wss_port") or 443
                if host:
                    ws_urls.append(f"wss://{host}:{wss_port}/sub")
    except Exception as exc:
        log.debug("getDanmuInfo failed for room %s: %s", real_room_id, type(exc).__name__)

    if not ws_urls:
        ws_urls = [_BILI_FALLBACK_WS]

    return {
        "real_room_id": real_room_id,
        "title": title,
        "live_status": live_status,
        "uid": uid,
        "buvid3": buvid3,
        "token": token,
        "ws_urls": ws_urls,
    }


# ── 插件主体 ────────────────────────────────────────────────────────────────

TOOLS = [{
    "name": CARD,
    "type": "sensor",
    "multiInstance": False,
    "description": (
        "Read real-time danmaku, gifts, superchats and guard events from a live stream room "
        "(currently Bilibili) as a ROS topic stream and via on-demand `recent` polling."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "stop", "recent", "info", "config"],
                "default": "recent",
                "description": (
                    "start: prepare publisher; "
                    "recent: auto-connect if needed and fetch buffered danmaku/gifts; "
                    "stop: disconnect and stop card; info: inspect status; config: update settings"
                ),
            },
            "room": {
                "type": "string",
                "description": "预设名（配置保存并刷新后变为下拉选项）、房间号、直播间链接或 mock；留空自动选唯一预设",
            },
            "include_enter": {
                "type": "boolean",
                "enum": [False, True],
                "oneOf": [
                    {"const": False, "title": "仅弹幕与礼物（推荐）"},
                    {"const": True, "title": "包含进房通知"},
                ],
                "default": False,
                "description": "是否推送观众进房通知",
            },
        },
        "required": ["action"],
        "x-action-params": {
            "start": {"params": ["room", "include_enter"]},
            "stop": {"params": []},
            "recent": {"params": ["room", "include_enter"]},
            "info": {"params": []},
            "config": {"params": []},
        },
    },
    "configSchema": {
        "type": "object",
        "properties": {
            "rooms": {
                "type": "object",
                "default": {},
                "title": "预设直播间",
                "description": (
                    "填写 JSON 对象，格式为 {\"预设名称\": {\"platform\": \"bilibili\", \"room_id\": \"房间号或链接\"}}。\n"
                    "示例：\n"
                    "{\n"
                    "  \"company_bilibili\": {\"platform\": \"bilibili\", \"room_id\": \"22908869\"},\n"
                    "  \"test_room\": {\"platform\": \"bilibili\", \"room_id\": \"https://live.bilibili.com/84074\"}\n"
                    "}\n"
                    "保存后重连/刷新页面可在 room 栏直接下拉选择预设名称。"
                ),
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "platform": {"type": "string", "enum": list(PLATFORMS), "default": "bilibili"},
                        "room_id": {"type": "string"},
                    },
                    "required": ["room_id"],
                },
            },
            "cookie": {
                "type": "string",
                "format": "password",
                "x-sensitive": True,
                "default": "",
                "title": "Cookie（可选）",
                "description": "Optional platform cookie (e.g. SESSDATA/buvid3) to unlock full usernames",
            },
            "buffer_size": {
                "type": "integer",
                "minimum": 10,
                "maximum": 1000,
                "default": DEFAULT_BUFFER_SIZE,
                "advanced": True,
                "title": "缓存条数",
                "description": "Maximum number of recent events kept in memory for recent()",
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

    def __init__(self, config: dict, executor, *, ws_factory=None, meta_fetcher=None):
        self.executor = executor
        self._ws_factory = ws_factory or (
            lambda url, headers: SimpleWebSocket(url, headers=headers)
        )
        self._meta_fetcher = meta_fetcher or fetch_bili_room_meta
        self._lock = threading.RLock()
        self._config = normalize_options(config or {})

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
        self._events: deque[dict] = deque(maxlen=self._config["buffer_size"])

    def get_tools(self) -> list[dict]:
        from copy import deepcopy
        tool = deepcopy(TOOLS[0])
        with self._lock:
            names = sorted(self._config["rooms"].keys())
        if names:
            tool["inputSchema"]["properties"]["room"]["enum"] = names
        return [tool]

    def _public_config(self) -> dict:
        return {
            "rooms": dict(self._config["rooms"]),
            "has_cookie": bool(self._config["cookie"]),
            "buffer_size": self._config["buffer_size"],
        }

    def _info(self) -> dict:
        with self._lock:
            out = {
                "state": self._state,
                "topic_out": [{"topic": OUTPUT_TOPIC, "format": TOPIC_FORMAT}],
                "rooms": list(self._config["rooms"].keys()),
                "config": self._public_config(),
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
        bounded = _bounded_event(event)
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

    def _connect(self, args: dict) -> dict:
        with self._lock:
            if self._state in ("connecting", "running"):
                return {
                    "state": self._state,
                    "message": f"livechat 已在监听房间 {self._active_room_id}，请先 stop",
                    **self._info(),
                }
            room_name = str(args.get("room") or "").strip()
            rooms = self._config["rooms"]
            if room_name and room_name in rooms:
                platform = rooms[room_name]["platform"]
                room_id = rooms[room_name]["room_id"]
            elif room_name.lower() == "mock":
                platform = "mock"
                room_id = "mock"
            elif room_name:
                # Allow `room` to carry a direct room ID or live URL as well
                try:
                    room_id = normalize_room_id(room_name)
                    platform = "bilibili"
                except ValueError:
                    avail = ", ".join(rooms.keys()) if rooms else "（暂无预设）"
                    return {"state": "error",
                            "message": f"未知预设房间 {room_name!r}，可用预设: {avail}"}
            else:
                if len(rooms) == 1:
                    only_name, only_entry = next(iter(rooms.items()))
                    room_name = only_name
                    platform = only_entry["platform"]
                    room_id = only_entry["room_id"]
                elif rooms:
                    avail = ", ".join(rooms.keys())
                    return {"state": "error",
                            "message": f"请指定 room（可用预设: {avail}）或直接填写房间号"}
                else:
                    return {"state": "error",
                            "message": "请填写 room（预设名、房间号或链接）或先在设置中配置 rooms"}
            include_enter = normalize_bool(args.get("include_enter"), default=False)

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
            self._room_title = ""
            self._popularity = None
            self._error = None
            self._events.clear()
            self._state = "connecting"

            target = self._run_mock if platform == "mock" else self._run_bilibili
            thread = threading.Thread(
                target=target,
                args=(self._active_room_id, self._config["cookie"], stop_event),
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
            return {"state": self._state, "platform": platform,
                    "room_id": self._active_room_id,
                    "include_enter": self._active_include_enter,
                    "topic_out": [{"topic": OUTPUT_TOPIC, "format": TOPIC_FORMAT}]}

    def _start(self, args: dict) -> dict:
        with self._lock:
            has_target = bool(
                str(args.get("room") or "").strip()
                or len(self._config["rooms"]) == 1
            )
            if not has_target:
                try:
                    self._ensure_publisher()
                except Exception as exc:
                    return {"state": "error", "message": f"ROS 发布器初始化失败: {exc}"}
                return {"state": self._state, "rooms": list(self._config["rooms"].keys()),
                        "message": "已就绪，请调用 recent 或 start 并指定 room",
                        "topic_out": [{"topic": OUTPUT_TOPIC, "format": TOPIC_FORMAT}]}
        return self._connect(args)

    def _disconnect(self) -> dict:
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

    def _stop(self) -> dict:
        self._disconnect()
        self._dispose_publisher()
        return {"state": "idle"}

    def _recent(self, args: dict) -> dict:
        # Auto-connect when caller invokes recent() before connecting or switches room
        want_room = str(args.get("room") or "").strip()
        need_switch = False
        with self._lock:
            idle = self._state in ("idle", "error")
            if want_room and want_room in self._config["rooms"]:
                target = self._config["rooms"][want_room]
                if self._active_platform != target["platform"] or self._active_room_id != target["room_id"]:
                    need_switch = True
            elif want_room.lower() == "mock":
                if self._active_platform != "mock":
                    need_switch = True
            elif want_room:
                try:
                    norm = normalize_room_id(want_room)
                except ValueError:
                    norm = ""
                if not norm or self._active_room_id != norm or self._active_platform != "bilibili":
                    need_switch = True
            elif idle:
                need_switch = True

        if need_switch:
            self._disconnect()
            conn_res = self._connect(args)
            if conn_res.get("state") == "error":
                return conn_res
            # Brief settle window so first-time callers often get initial frames immediately
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                with self._lock:
                    if self._state == "running" and self._events:
                        break
                time.sleep(0.05)
        elif "include_enter" in args and args["include_enter"] is not None:
            with self._lock:
                self._active_include_enter = normalize_bool(args["include_enter"], default=self._active_include_enter)

        with self._lock:
            selected = list(self._events)[-DEFAULT_RECENT_LIMIT:]
            return {
                "state": self._state,
                "room_id": self._active_room_id,
                "events": selected,
                "count": len(selected),
                "total_matched": len(self._events),
                "last_seq": self._seq,
                "summary": summarize_events(selected),
            }

    def _configure(self, args: dict) -> dict:
        merged = {**self._config}
        for key in CONFIG_PARAMS:
            if key in args:
                merged[key] = args[key]
        try:
            validated = normalize_options(merged)
        except ValueError as exc:
            return {"state": "error", "message": str(exc)}

        with self._lock:
            old_buf = self._config["buffer_size"]
            self._config = validated
            if validated["buffer_size"] != old_buf:
                self._events = deque(self._events, maxlen=validated["buffer_size"])
            return {"state": self._state, "config": self._public_config()}

    def _run_mock(self, room_id: str, _cookie: str, stop_event: threading.Event):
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

    def _run_bilibili(self, room_id: str, cookie: str, stop_event: threading.Event):
        attempt = 0
        while not stop_event.is_set():
            ws = None
            try:
                meta = self._meta_fetcher(room_id, cookie)
                real_room_id = int(meta["real_room_id"])
                ws_url = meta["ws_urls"][attempt % len(meta["ws_urls"])]
                with self._lock:
                    if self._stop_event is not stop_event:
                        return
                    if meta.get("title"):
                        self._room_title = meta["title"]

                headers = dict(_BILI_HEADERS)
                if cookie:
                    headers["Cookie"] = cookie
                ws = self._ws_factory(ws_url, headers)
                with self._lock:
                    if self._stop_event is not stop_event:
                        ws.close()
                        return
                    self._ws = ws
                ws.connect()
                ws.send_binary(pack_bili_auth(
                    real_room_id,
                    token=meta.get("token", ""),
                    uid=int(meta.get("uid") or 0),
                    buvid=meta.get("buvid3", ""),
                ))

                last_hb = time.monotonic()
                with self._lock:
                    if self._stop_event is stop_event:
                        self._state = "running"
                        self._error = None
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
                        if op == _OP_HEARTBEAT_REPLY and len(body) >= 4:
                            pop = struct.unpack_from(">I", body, 0)[0]
                            with self._lock:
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
                if stop_event.is_set():
                    break
                with self._lock:
                    if self._stop_event is not stop_event:
                        break
                    self._state = "error"
                    self._error = f"连接异常: {exc}"
                delay = RECONNECT_BACKOFF_S[min(attempt, len(RECONNECT_BACKOFF_S) - 1)]
                attempt += 1
                stop_event.wait(delay)
            finally:
                with self._lock:
                    if self._ws is ws:
                        self._ws = None
                if ws is not None:
                    ws.close()

    def dispatch(self, name: str, args: dict):
        if name != CARD:
            return None
        action = (args or {}).get("action") or "recent"
        if action == "start":
            return self._start(args or {})
        if action == "stop":
            return self._stop()
        if action == "recent":
            return self._recent(args or {})
        if action == "info":
            return self._info()
        if action == "config":
            return self._configure(args or {})
        return None

    def shutdown(self):
        self._stop()
