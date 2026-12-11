"""livechat — 读取直播间弹幕、礼物与互动事件，送入画布与对话闭环。

与 `stream` 卡片对称：`stream` 把机器人的画面和声音推出画布，`livechat` 把直播间
观众的弹幕、礼物、醒目留言（SC）等实时事件读回机器人，供 `agent-core`、`tts` 或
动作卡片响应。

属于感知层（`type: sensor`）通用能力：只依赖网络直播间协议，与机器人本体无关。
V1 支持 B 站（Bilibili）公开直播间协议（WebSocket + zlib 解包，无需额外第三方
依赖）与离线 `mock` 源，根据房间链接域名自动识别平台并提取房间号，无需在设置页
维护预设表或 Cookie。

提供两种消费方式：
1. 持续事件流：`topic_out` 发布标准化 `data/json` 事件（支持进房消息过滤）。
2. 主动拉取：`action: "read"` 返回缓冲区内的最新弹幕/礼物与计数摘要，方便
   `agent-core` 在说话间隙统一阅读并回复，避免刷屏打断对话。
"""

from __future__ import annotations

import base64
from collections import deque
from copy import deepcopy
import hashlib
import json
import logging
import os
import re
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

EVENT_TYPES = ("danmaku", "gift", "superchat", "guard", "enter")
DEFAULT_BUFFER_SIZE = 100
DEFAULT_READ_LIMIT = 20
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

_URL_RE = re.compile(r"https?://[^\s<>\"'\]）】》]+")
_TRAILING_URL_PUNCT = ".,!?:;'\"）】》。，！？；："


# ── 纯逻辑与协议编解码（无 ROS 也可独立测试） ───────────────────────────────

def parse_live_room(value) -> tuple[str, str]:
    """Parse a live room URL, share text, numeric room ID, or 'mock' into (platform, room_id)."""
    text = str(value or "").strip()
    if not text:
        raise ValueError("请填写直播间链接、房间号或 mock")
    if text.lower() == "mock":
        return "mock", "mock"

    url_match = _URL_RE.search(text)
    if url_match:
        raw_url = url_match.group(0).rstrip(_TRAILING_URL_PUNCT)
        parsed = urlsplit(raw_url)
        host = (parsed.hostname or "").lower()
        if host == "live.bilibili.com":
            path = parsed.path.strip("/")
            seg = path.rsplit("/", 1)[-1] if path else ""
            if seg.isdigit() and int(seg) > 0:
                return "bilibili", str(int(seg))
            raise ValueError(f"B 站直播间链接缺少有效房间号: {raw_url}")
        raise ValueError(f"暂不支持的直播平台域名 {host or raw_url!r}；目前支持 B 站链接（live.bilibili.com）或 mock")

    if "://" in text:
        raise ValueError(f"不支持的直播间地址格式: {value!r}")

    if text.isdigit() and int(text) > 0:
        return "bilibili", str(int(text))

    raise ValueError(
        f"无法识别直播间 {value!r}：请填写直播间链接（如 https://live.bilibili.com/22908869）、房间号或 mock"
    )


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
    """Count events by type for agent-core read summary."""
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


def fetch_bili_room_meta(room_id: str) -> dict:
    """Fetch real room_id, room title, danmaku token and ws host list."""
    headers = dict(_BILI_HEADERS)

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

    buvid3 = ""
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
        if buvid3:
            req_headers["Cookie"] = f"buvid3={buvid3}"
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
        "uid": 0,
        "buvid3": buvid3,
        "token": token,
        "ws_urls": ws_urls,
    }


# ── 插件主体 ────────────────────────────────────────────────────────────────

TOOLS = [{
    "name": CARD,
    "type": "sensor",
    "multiInstance": False,
    "annotations": {"readOnlyHint": False},
    "description": (
        "Read real-time danmaku, gifts, superchats and guard events from a live stream room "
        "(V1: Bilibili) as a ROS topic stream and via on-demand `read` polling."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "stop", "read", "info"],
                "default": "read",
                "description": (
                    "start: prepare publisher; "
                    "read: auto-connect or switch room if specified and fetch buffered danmaku/gifts; "
                    "stop: disconnect and stop card; info: inspect status"
                ),
            },
            "room": {
                "type": "string",
                "description": "直播间链接（如 https://live.bilibili.com/22908869）、房间号或 mock",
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

    def __init__(self, config: dict, executor, *, ws_factory=None, meta_fetcher=None):
        self.executor = executor
        self._ws_factory = ws_factory or (
            lambda url, headers: SimpleWebSocket(url, headers=headers)
        )
        self._meta_fetcher = meta_fetcher or fetch_bili_room_meta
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

    def _connect_resolved(
        self, platform: str, room_id: str, include_enter: bool, buffer_size: int
    ) -> dict:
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

            target = self._run_mock if platform == "mock" else self._run_bilibili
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
                    "message": "已就绪，请填写直播间链接或房间号后执行 read",
                    "topic_out": [{"topic": OUTPUT_TOPIC, "format": TOPIC_FORMAT}],
                }

        try:
            platform, room_id = parse_live_room(want_room)
        except ValueError as exc:
            return {"state": "error", "message": str(exc)}
        include_enter = normalize_bool(args.get("include_enter"), default=False)
        return self._connect_resolved(platform, room_id, include_enter, buf_size)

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

    def _read(self, args: dict) -> dict:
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

        with self._lock:
            idle = self._state in ("idle", "error")
            if want_room:
                need_switch = (
                    idle
                    or self._active_platform != platform
                    or self._active_room_id != room_id
                )
            elif idle:
                return {"state": "error", "message": "请填写直播间链接、房间号或 mock"}
            else:
                need_switch = False

        if need_switch:
            assert platform is not None and room_id is not None
            include_enter = normalize_bool(args.get("include_enter"), default=False)
            self._disconnect()
            conn_res = self._connect_resolved(platform, room_id, include_enter, buf_size)
            if conn_res.get("state") == "error":
                return conn_res
            # Brief settle window so first-time callers often get initial frames immediately
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                with self._lock:
                    if self._state == "running" and self._events:
                        break
                time.sleep(0.05)
        else:
            with self._lock:
                if "include_enter" in args and args["include_enter"] is not None:
                    self._active_include_enter = normalize_bool(
                        args["include_enter"], default=self._active_include_enter
                    )
                if buf_size != self._buffer_size:
                    self._buffer_size = buf_size
                    self._events = deque(self._events, maxlen=buf_size)

        with self._lock:
            selected = list(self._events)[-DEFAULT_READ_LIMIT:]
            return {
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

                headers = dict(_BILI_HEADERS)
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
        action = (args or {}).get("action") or "read"
        if action == "start":
            return self._start(args or {})
        if action == "stop":
            return self._stop()
        if action == "read":
            return self._read(args or {})
        if action == "info":
            return self._info()
        return None

    def shutdown(self):
        self._stop()
