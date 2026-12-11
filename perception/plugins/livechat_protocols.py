"""Platform codecs, URL resolution, and WebSocket transport for `livechat`.

Supports Bilibili, Twitch, Douyu (斗鱼), Huya (虎牙), and offline `mock` using only
Python's standard library and `requests` (zero extra container dependencies).
"""

from __future__ import annotations

import base64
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
from urllib.parse import parse_qs, urlencode, urlsplit
import zlib

import requests

log = logging.getLogger(__name__)

MAX_USER_LEN = 64
MAX_UID_LEN = 64
MAX_CONTENT_LEN = 500
MAX_TEXT_LEN = 600
HTTP_TIMEOUT_S = 8.0
WS_RECV_TIMEOUT_S = 1.0
MAX_WS_HANDSHAKE_BYTES = 64 * 1024
MAX_WS_FRAME_BYTES = 8 * 1024 * 1024
MAX_FRAG_TIMEOUTS = 5
MAX_ZLIB_BYTES = 16 * 1024 * 1024
MAX_BILI_ZLIB_DEPTH = 4
MAX_TARS_DEPTH = 8
MAX_TARS_ITEMS = 4096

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

_DOUYU_HEADERS = {
    "User-Agent": _BILI_HEADERS["User-Agent"],
    "Referer": "https://www.douyu.com/",
}
_DOUYU_MOBILE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1"
    ),
    "Referer": "https://m.douyu.com/",
}
_DOUYU_WS_URLS = (
    "wss://danmuproxy.douyu.com:8506/",
    "wss://danmuproxy.douyu.com:8505/",
    "wss://danmuproxy.douyu.com:8504/",
)
_DOUYU_TLS_CIPHERS = "DEFAULT:@SECLEVEL=1"

_HUYA_MOBILE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1"
    ),
    "Referer": "https://m.huya.com/",
}
_HUYA_WS_HEADERS = {
    "Origin": "https://www.huya.com",
    "User-Agent": _BILI_HEADERS["User-Agent"],
}
_HUYA_WS_URL = "wss://cdnws.api.huya.com"

_TWITCH_WS_URL = "wss://irc-ws.chat.twitch.tv:443"

_URL_RE = re.compile(r"https?://[^\s<>\"'\]）】》]+")
_TRAILING_URL_PUNCT = ".,!?:;'\"）】》。，！？；："
_STT_UNESCAPE_RE = re.compile(r"@([AsS])")
_IRC_TAG_UNESCAPE_MAP = {":": ";", "s": " ", "r": "\r", "n": "\n", "\\": "\\"}
_IRC_TAG_UNESCAPE_RE = re.compile(r"\\([:srn\\])")
_SLUG_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_TWITCH_CHAN_RE = re.compile(r"^[a-zA-Z0-9_]{1,32}$")

_TWITCH_RESERVED = {
    "directory", "videos", "settings", "search", "login", "signup",
    "downloads", "jobs", "turbo", "prime", "subscriptions", "inventory",
    "wallet", "drops",
}
_DOUYU_RESERVED = {"directory", "cate", "special", "topic", "member", "cms"}
_HUYA_RESERVED = {"g", "l", "v", "download", "my", "search"}


# ── URL 解析与通用工具 ────────────────────────────────────────────────────────

def _parse_url_room(raw_url: str) -> tuple[str, str]:
    parsed = urlsplit(raw_url)
    host = (parsed.hostname or "").lower()
    parts = [p for p in parsed.path.strip("/").split("/") if p]

    if host == "live.bilibili.com":
        seg = parts[-1] if parts else ""
        if seg.isdigit() and int(seg) > 0:
            return "bilibili", str(int(seg))
        raise ValueError(f"B 站直播间链接缺少有效房间号: {raw_url}")

    if host in ("twitch.tv", "www.twitch.tv", "m.twitch.tv"):
        if len(parts) >= 2 and parts[0].lower() == "popout":
            chan = parts[1]
        elif len(parts) == 1:
            chan = parts[0]
        else:
            raise ValueError(f"无法从 Twitch 链接识别频道名: {raw_url}")
        chan_low = chan.lower()
        if chan_low in _TWITCH_RESERVED or not _TWITCH_CHAN_RE.match(chan_low):
            raise ValueError(f"无效 Twitch 频道链接: {raw_url}")
        return "twitch", chan_low

    if host in ("douyu.com", "www.douyu.com", "m.douyu.com"):
        qs_rid = (parse_qs(parsed.query).get("rid") or [""])[0].strip()
        if qs_rid.isdigit() and int(qs_rid) > 0:
            return "douyu", str(int(qs_rid))
        if not parts or parts[0].lower() in _DOUYU_RESERVED:
            raise ValueError(f"无法从斗鱼链接识别房间号: {raw_url}")
        seg = parts[-1]
        if seg.isdigit() and int(seg) > 0:
            return "douyu", str(int(seg))
        if _SLUG_RE.match(seg):
            return "douyu", seg
        raise ValueError(f"无效斗鱼直播间链接: {raw_url}")

    if host in ("huya.com", "www.huya.com", "m.huya.com"):
        if len(parts) == 1 and parts[0].lower() not in _HUYA_RESERVED and _SLUG_RE.match(parts[0]):
            return "huya", parts[0]
        raise ValueError(f"无效虎牙直播间链接: {raw_url}")

    raise ValueError(
        f"暂不支持的直播平台域名 {host or raw_url!r}；"
        "目前支持 B 站（live.bilibili.com）、Twitch（twitch.tv）、"
        "斗鱼（douyu.com）、虎牙（huya.com）或 mock"
    )


def parse_live_room(value) -> tuple[str, str]:
    """Parse a live room URL, share text, numeric Bilibili room ID, or 'mock' into (platform, room_id)."""
    text = str(value or "").strip()
    if not text:
        raise ValueError("请填写直播间链接（B站/Twitch/斗鱼/虎牙）、B站房间号或 mock")
    if text.lower() == "mock":
        return "mock", "mock"

    url_match = _URL_RE.search(text)
    if url_match:
        raw_url = url_match.group(0).rstrip(_TRAILING_URL_PUNCT)
        return _parse_url_room(raw_url)

    if "://" in text:
        raise ValueError(f"不支持的直播间地址格式: {value!r}")

    if text.isdigit() and int(text) > 0:
        return "bilibili", str(int(text))

    raise ValueError(
        f"无法识别直播间 {value!r}：请填写直播间链接（B站/Twitch/斗鱼/虎牙）、B站房间号或 mock"
    )


def safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clip(text: str, limit: int) -> str:
    s = str(text or "")
    return s if len(s) <= limit else s[:limit] + "…"


def format_user_tag(user: str, uid: str) -> str:
    return f"{user}({uid})" if uid and uid != "0" else user


def bounded_event(event: dict) -> dict:
    """Cap externally sourced string fields to prevent unbounded memory/MCP payloads."""
    out = dict(event)
    if "uid" in out:
        out["uid"] = _clip(out["uid"], MAX_UID_LEN)
    if "room_id" in out:
        out["room_id"] = _clip(out["room_id"], MAX_UID_LEN)
    if "coin_type" in out:
        out["coin_type"] = _clip(out["coin_type"], MAX_UID_LEN)
    if "user" in out:
        out["user"] = _clip(out["user"], MAX_USER_LEN)
    if "content" in out:
        out["content"] = _clip(out["content"], MAX_CONTENT_LEN)
    if "gift_name" in out:
        out["gift_name"] = _clip(out["gift_name"], MAX_USER_LEN)
    if "text" in out:
        out["text"] = _clip(out["text"], MAX_TEXT_LEN)
    return out


# ── 轻量 RFC6455 客户端（纯标准库，无额外容器依赖） ───────────────────────────

class SimpleWebSocket:
    """Minimal RFC6455 client over socket/ssl for binary/text frames."""

    def __init__(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        timeout: float = HTTP_TIMEOUT_S,
        tls_ciphers: str | None = None,
    ):
        self.url = url
        self.headers = dict(headers or {})
        self.timeout = timeout
        self.tls_ciphers = tls_ciphers
        self._sock_lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._closed = False
        self._rx = bytearray()

    def connect(self):
        with self._sock_lock:
            if self._closed:
                raise ConnectionError("WebSocket 已关闭")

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
        try:
            if scheme == "wss":
                ctx = ssl.create_default_context()
                if self.tls_ciphers:
                    try:
                        ctx.set_ciphers(self.tls_ciphers)
                    except ssl.SSLError:
                        pass
                sock: socket.socket = ctx.wrap_socket(raw, server_hostname=host)
            else:
                sock = raw
            sock.settimeout(self.timeout)
        except Exception:
            try:
                raw.close()
            except OSError:
                pass
            raise

        with self._sock_lock:
            if self._closed:
                try:
                    sock.close()
                except OSError:
                    pass
                raise ConnectionError("WebSocket 已关闭")
            self._sock = sock

        try:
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
        except Exception:
            self.close()
            raise

    def _current_sock(self) -> socket.socket:
        with self._sock_lock:
            sock = self._sock
        if sock is None:
            raise ConnectionError("WebSocket 未连接")
        return sock

    def _read_exact(self, n: int, *, allow_wait: bool = False) -> bytes:
        timeouts = 0
        while len(self._rx) < n:
            sock = self._current_sock()
            try:
                chunk = sock.recv(max(4096, n - len(self._rx)))
            except socket.timeout:
                if not allow_wait:
                    raise
                timeouts += 1
                if self._closed or timeouts >= MAX_FRAG_TIMEOUTS:
                    raise TimeoutError("WebSocket 帧读取超时")
                continue
            if not chunk:
                raise EOFError("WebSocket 连接已断开")
            self._rx.extend(chunk)
        data = bytes(self._rx[:n])
        del self._rx[:n]
        return data

    def send_frame(self, opcode: int, payload: bytes):
        sock = self._current_sock()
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
        sock.sendall(bytes(header) + masked)

    def send_binary(self, payload: bytes):
        self.send_frame(0x2, payload)

    def send_text(self, text: str):
        self.send_frame(0x1, str(text).encode("utf-8"))

    def send_ping(self, payload: bytes = b""):
        self.send_frame(0x9, payload)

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
            length = struct.unpack(">H", self._read_exact(2, allow_wait=True))[0]
        elif length == 127:
            length = struct.unpack(">Q", self._read_exact(8, allow_wait=True))[0]
        if length > MAX_WS_FRAME_BYTES:
            raise ValueError(f"WebSocket 帧过大: {length} bytes")
        mask = self._read_exact(4, allow_wait=True) if masked else b""
        payload = self._read_exact(length, allow_wait=True)
        if masked:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return fin, opcode, payload

    def recv(self) -> tuple[int, bytes] | None:
        """Read one WebSocket message (reassembling fragmented frames), or None on timeout."""
        msg_opcode = None
        chunks: list[bytes] = []
        total = 0
        frag_timeouts = 0
        while True:
            frame = self._read_one_frame()
            if frame is None:
                if msg_opcode is None:
                    return None
                frag_timeouts += 1
                if frag_timeouts >= MAX_FRAG_TIMEOUTS:
                    raise TimeoutError("WebSocket 分片消息超时")
                continue
            frag_timeouts = 0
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
        with self._sock_lock:
            self._closed = True
            sock = self._sock
            self._sock = None
        if sock is not None:
            shutdown = getattr(sock, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            try:
                sock.close()
            except OSError:
                pass


# ── B 站（Bilibili）协议 ────────────────────────────────────────────────────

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


def unpack_bili_frames(
    data: bytes,
    *,
    _depth: int = 0,
    _budget: list[int] | None = None,
) -> list[tuple[int, bytes]]:
    """Decode Bilibili live binary packets (handling stacked and bounded zlib payloads)."""
    if _depth > MAX_BILI_ZLIB_DEPTH:
        return []
    budget = _budget if _budget is not None else [MAX_ZLIB_BYTES]
    out: list[tuple[int, bytes]] = []
    offset = 0
    length = len(data)
    while offset + 16 <= length:
        total_len, header_len, protover, op, _seq = struct.unpack_from(">IHHII", data, offset)
        if total_len < header_len or header_len < 16 or offset + total_len > length:
            break
        body = data[offset + header_len : offset + total_len]
        offset += total_len
        if op == _OP_MESSAGE and protover == 2:
            remaining = budget[0]
            if remaining <= 0 or _depth >= MAX_BILI_ZLIB_DEPTH:
                continue
            try:
                decomp = zlib.decompressobj()
                decompressed = decomp.decompress(body, remaining)
                if decomp.unconsumed_tail:
                    budget[0] = 0
                    continue
            except zlib.error:
                continue
            budget[0] -= len(decompressed)
            out.extend(unpack_bili_frames(decompressed, _depth=_depth + 1, _budget=budget))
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
        ts_ms = safe_float(meta[4], now * 1000.0) if len(meta) > 4 else now * 1000.0
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "danmaku",
            "user": user,
            "uid": uid,
            "content": content,
            "text": f"{format_user_tag(user, uid)}: {content}",
            "ts": round(ts_ms / 1000.0, 3),
        }

    if base_cmd == "SEND_GIFT":
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        user = str(data.get("uname") or "未知用户")
        uid = str(data.get("uid") or "")
        gift_name = str(data.get("giftName") or "礼物")
        count = safe_int(data.get("num"), 1) or 1
        coin_type = str(data.get("coin_type") or "")
        total_coin = safe_float(data.get("total_coin"), 0.0)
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
            "text": f"[礼物] {format_user_tag(user, uid)} 送出 {gift_name}×{count}{price_str}",
            "ts": round(safe_float(data.get("timestamp"), now), 3),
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
            "text": f"[礼物] {format_user_tag(user, uid)} 送出 {gift_name}×{count}{price_str}",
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
        price_rmb = safe_float(data.get("price"), 0.0)
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "superchat",
            "user": user,
            "uid": uid,
            "content": content,
            "text": f"[SC ¥{price_rmb}] {format_user_tag(user, uid)}: {content}",
            "price_rmb": price_rmb,
            "ts": round(safe_float(data.get("ts"), now), 3),
        }

    if base_cmd == "GUARD_BUY":
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        user = str(data.get("username") or "未知用户")
        uid = str(data.get("uid") or "")
        gift_name = str(data.get("gift_name") or "大航海")
        count = safe_int(data.get("num"), 1) or 1
        price_rmb = round(safe_float(data.get("price"), 0.0) / 1000.0, 2)
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "guard",
            "user": user,
            "uid": uid,
            "gift_name": gift_name,
            "count": count,
            "price_rmb": price_rmb,
            "text": f"[大航海] {format_user_tag(user, uid)} 开通 {gift_name}×{count} (¥{price_rmb})",
            "ts": round(safe_float(data.get("start_time"), now), 3),
        }

    if base_cmd == "INTERACT_WORD" and include_enter:
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        if safe_int(data.get("msg_type"), 1) != 1:
            return None
        user = str(data.get("uname") or "未知用户")
        uid = str(data.get("uid") or "")
        return {
            "platform": "bilibili",
            "room_id": str(room_id),
            "event": "enter",
            "user": user,
            "uid": uid,
            "text": f"[进房] {format_user_tag(user, uid)} 进入直播间",
            "ts": round(safe_float(data.get("timestamp"), now), 3),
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
            "text": f"[进房] {format_user_tag(user, uid)} 进入直播间",
            "ts": round(float(_pb_int(top, 7, 0) or now), 3),
        }

    return None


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
                if not isinstance(host_info, dict):
                    continue
                host = str(host_info.get("host") or "").strip()
                wss_port = safe_int(host_info.get("wss_port") or 443, 443)
                if host and not any(ch.isspace() or ch in "/:@" for ch in host) and 1 <= wss_port <= 65535:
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


# ── 斗鱼（Douyu）协议 ───────────────────────────────────────────────────────

def pack_douyu_frame(msg: str) -> bytes:
    """Pack a single Douyu STT command into the 12-byte little-endian frame."""
    body = (str(msg) + "\0").encode("utf-8")
    pkt_len = len(body) + 8
    return struct.pack("<IIHBB", pkt_len, pkt_len, 689, 0, 0) + body


def unpack_douyu_frames(data: bytes) -> list[str]:
    """Decode one or more Douyu binary STT frames."""
    out: list[str] = []
    pos = 0
    length = len(data)
    while pos + 12 <= length:
        pkt_len = struct.unpack_from("<I", data, pos)[0]
        if pkt_len < 8 or pos + 4 + pkt_len > length:
            break
        body = data[pos + 12 : pos + 4 + pkt_len].rstrip(b"\x00")
        out.append(body.decode("utf-8", errors="replace"))
        pos += 4 + pkt_len
    return out


def parse_douyu_stt(raw: str) -> dict[str, str]:
    """Parse Douyu STT key@=val/ serialization with @A/@S unescaping."""
    out: dict[str, str] = {}
    for item in str(raw or "").split("/"):
        if "@=" not in item:
            continue
        k, v = item.split("@=", 1)
        k_unesc = _STT_UNESCAPE_RE.sub(lambda m: "@" if m.group(1) == "A" else "/", k)
        v_unesc = _STT_UNESCAPE_RE.sub(lambda m: "@" if m.group(1) == "A" else "/", v)
        out[k_unesc] = v_unesc
    return out


def parse_douyu_message(fields: dict[str, str], *, room_id: str, include_enter: bool = False) -> dict | None:
    """Normalize a parsed Douyu STT message dict into a unified livechat event."""
    if not isinstance(fields, dict):
        return None
    msg_type = fields.get("type")
    now = round(time.time(), 3)

    if msg_type == "chatmsg":
        content = str(fields.get("txt") or "").strip()
        if not content:
            return None
        user = str(fields.get("nn") or "未知用户")
        uid = str(fields.get("uid") or "")
        return {
            "platform": "douyu",
            "room_id": str(room_id),
            "event": "danmaku",
            "user": user,
            "uid": uid,
            "content": content,
            "text": f"{format_user_tag(user, uid)}: {content}",
            "ts": now,
        }

    if msg_type == "dgb":
        user = str(fields.get("nn") or "未知用户")
        uid = str(fields.get("uid") or "")
        gfid = str(fields.get("gfid") or "")
        gift_name = str(fields.get("gfsn") or (f"礼物#{gfid}" if gfid else "礼物"))
        count = max(1, safe_int(fields.get("gfcnt"), 1))
        return {
            "platform": "douyu",
            "room_id": str(room_id),
            "event": "gift",
            "user": user,
            "uid": uid,
            "gift_name": gift_name,
            "count": count,
            "price_rmb": 0.0,
            "text": f"[礼物] {format_user_tag(user, uid)} 送出 {gift_name}×{count}",
            "ts": now,
        }

    if msg_type == "uenter" and include_enter:
        user = str(fields.get("nn") or "未知用户")
        uid = str(fields.get("uid") or "")
        return {
            "platform": "douyu",
            "room_id": str(room_id),
            "event": "enter",
            "user": user,
            "uid": uid,
            "text": f"[进房] {format_user_tag(user, uid)} 进入直播间",
            "ts": now,
        }

    return None


def fetch_douyu_room_meta(room_id: str) -> dict:
    """Resolve Douyu short/vanity ID or numeric room_id into real_room_id and title.

    `www.douyu.com/betard/<id>` returns an HTML error page for Douyu short vanity IDs
    (e.g. `171717` -> `9263298`), so we query `m.douyu.com/<id>` first and fall back
    to `betard` when needed.
    """
    resolved_rid = ""
    title = ""
    try:
        resp = requests.get(
            f"https://m.douyu.com/{room_id}",
            headers=_DOUYU_MOBILE_HEADERS,
            timeout=HTTP_TIMEOUT_S,
        )
        html = resp.text
        m_rid = re.search(r'"rid"\s*:\s*(\d+)', html) or re.search(r'"room_id"\s*:\s*(\d+)', html)
        if m_rid and int(m_rid.group(1)) > 0:
            resolved_rid = str(int(m_rid.group(1)))
        m_title = re.search(r'"roomName"\s*:\s*("(?:\\.|[^"\\])*")', html)
        if m_title:
            try:
                title = str(json.loads(m_title.group(1)))
            except Exception:
                pass
    except Exception as exc:
        log.debug("douyu mobile lookup failed for %s: %s", room_id, type(exc).__name__)

    if not resolved_rid or not title:
        try:
            resp = requests.get(
                f"https://www.douyu.com/betard/{room_id}",
                headers=_DOUYU_HEADERS,
                timeout=HTTP_TIMEOUT_S,
            )
            data = resp.json()
            room = data.get("room") if isinstance(data.get("room"), dict) else {}
            if not resolved_rid and room.get("room_id"):
                resolved_rid = str(int(room["room_id"]))
            if not title and room.get("room_name"):
                title = str(room["room_name"])
        except Exception as exc:
            log.debug("douyu betard failed for %s: %s", room_id, type(exc).__name__)

    real_room_id = resolved_rid or str(room_id)
    if not real_room_id.isdigit() or int(real_room_id) <= 0:
        raise RuntimeError(f"无法解析斗鱼房间号: {room_id}")
    return {"real_room_id": real_room_id, "title": title}


# ── 虎牙（Huya）TARS 协议 ───────────────────────────────────────────────────

def _tars_head(tag: int, typ: int) -> bytes:
    if tag < 15:
        return bytes([(tag << 4) | typ])
    return bytes([(15 << 4) | typ, tag])


def tars_encode_int(tag: int, val: int) -> bytes:
    if val == 0:
        return _tars_head(tag, 12)
    if -128 <= val <= 127:
        return _tars_head(tag, 0) + struct.pack(">b", val)
    if -32768 <= val <= 32767:
        return _tars_head(tag, 1) + struct.pack(">h", val)
    if -2147483648 <= val <= 2147483647:
        return _tars_head(tag, 2) + struct.pack(">i", val)
    return _tars_head(tag, 3) + struct.pack(">q", val)


def tars_encode_str(tag: int, text: str) -> bytes:
    b = str(text).encode("utf-8")
    if len(b) < 256:
        return _tars_head(tag, 6) + bytes([len(b)]) + b
    return _tars_head(tag, 7) + struct.pack(">I", len(b)) + b


def tars_encode_bytes(tag: int, payload: bytes) -> bytes:
    return _tars_head(tag, 13) + _tars_head(0, 0) + tars_encode_int(0, len(payload)) + payload


def tars_encode_list_str(tag: int, items: list[str]) -> bytes:
    body = tars_encode_int(0, len(items)) + b"".join(tars_encode_str(0, x) for x in items)
    return _tars_head(tag, 9) + body


def _decode_tars_value(
    data: bytes, pos: int, end: int, typ: int, depth: int
) -> tuple[object, int]:
    if depth > MAX_TARS_DEPTH:
        raise ValueError("TARS struct nesting exceeds limit")
    if typ == 12:
        return 0, pos
    if typ == 0:
        if pos + 1 > end:
            raise ValueError("truncated tars int1")
        return struct.unpack_from(">b", data, pos)[0], pos + 1
    if typ == 1:
        if pos + 2 > end:
            raise ValueError("truncated tars int2")
        return struct.unpack_from(">h", data, pos)[0], pos + 2
    if typ == 2:
        if pos + 4 > end:
            raise ValueError("truncated tars int4")
        return struct.unpack_from(">i", data, pos)[0], pos + 4
    if typ == 3:
        if pos + 8 > end:
            raise ValueError("truncated tars int8")
        return struct.unpack_from(">q", data, pos)[0], pos + 8
    if typ == 4:
        if pos + 4 > end:
            raise ValueError("truncated tars float")
        return struct.unpack_from(">f", data, pos)[0], pos + 4
    if typ == 5:
        if pos + 8 > end:
            raise ValueError("truncated tars double")
        return struct.unpack_from(">d", data, pos)[0], pos + 8
    if typ == 6:
        if pos + 1 > end:
            raise ValueError("truncated tars string1 len")
        ln = data[pos]
        pos += 1
        if pos + ln > end:
            raise ValueError("truncated tars string1")
        return data[pos : pos + ln].decode("utf-8", errors="replace"), pos + ln
    if typ == 7:
        if pos + 4 > end:
            raise ValueError("truncated tars string4 len")
        ln = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        if pos + ln > end:
            raise ValueError("truncated tars string4")
        return data[pos : pos + ln].decode("utf-8", errors="replace"), pos + ln
    if typ == 8:
        cnt, pos = _decode_tars_single(data, pos, end, depth + 1)
        if not isinstance(cnt, int) or not 0 <= cnt <= MAX_TARS_ITEMS:
            raise ValueError("invalid tars map size")
        mp: dict = {}
        for _ in range(cnt):
            k, pos = _decode_tars_single(data, pos, end, depth + 1)
            v, pos = _decode_tars_single(data, pos, end, depth + 1)
            try:
                mp[k] = v
            except TypeError:
                raise ValueError("unhashable tars map key") from None
        return mp, pos
    if typ == 9:
        cnt, pos = _decode_tars_single(data, pos, end, depth + 1)
        if not isinstance(cnt, int) or not 0 <= cnt <= MAX_TARS_ITEMS:
            raise ValueError("invalid tars list size")
        lst: list = []
        for _ in range(cnt):
            item, pos = _decode_tars_single(data, pos, end, depth + 1)
            lst.append(item)
        return lst, pos
    if typ == 10:
        return decode_tars(data, pos, end, depth=depth + 1)
    if typ == 13:
        if pos + 1 > end:
            raise ValueError("truncated tars simple_list header")
        pos += 1  # element type (always byte=0 in Huya)
        ln, pos = _decode_tars_single(data, pos, end, depth)
        if not isinstance(ln, int) or ln < 0 or pos + ln > end:
            raise ValueError("invalid tars simple_list size")
        return data[pos : pos + ln], pos + ln
    raise ValueError(f"unsupported tars type: {typ}")


def _decode_tars_single(data: bytes, pos: int, end: int, depth: int) -> tuple[object, int]:
    if pos >= end:
        raise ValueError("truncated tars field")
    b = data[pos]
    pos += 1
    typ = b & 0x0F
    tag = (b >> 4) & 0x0F
    if tag == 15:
        if pos >= end:
            raise ValueError("truncated tars ext tag")
        pos += 1
    return _decode_tars_value(data, pos, end, typ, depth)


def decode_tars(
    data: bytes, pos: int = 0, end: int | None = None, *, depth: int = 0
) -> tuple[dict[int, object], int]:
    """Decode a bounded TARS struct into {tag: value}."""
    if depth > MAX_TARS_DEPTH:
        raise ValueError("TARS struct nesting exceeds limit")
    if end is None:
        end = len(data)
    fields: dict[int, object] = {}
    while pos < end:
        b = data[pos]
        pos += 1
        typ = b & 0x0F
        tag = (b >> 4) & 0x0F
        if tag == 15:
            if pos >= end:
                raise ValueError("truncated tars ext tag")
            tag = data[pos]
            pos += 1
        if typ == 11:
            return fields, pos
        val, pos = _decode_tars_value(data, pos, end, typ, depth)
        fields[tag] = val
    return fields, pos


def pack_huya_register(uid: str | int) -> bytes:
    """Build WebSocketCommand(EWSCmdC2S_RegisterGroupReq=16) for Huya live/chat groups."""
    reg_req = tars_encode_list_str(0, [f"live:{uid}", f"chat:{uid}"]) + tars_encode_str(1, "")
    return tars_encode_int(0, 16) + tars_encode_bytes(1, reg_req)


def pack_huya_heartbeat() -> bytes:
    """Build WebSocketCommand(EWSCmdC2S_HeartBeatReq=18) for Huya long-lived WS keepalive."""
    return tars_encode_int(0, 18)


def parse_huya_push_events(payload: bytes, *, room_id: str) -> list[dict]:
    """Decode a Huya TARS WebSocketCommand frame into normalized livechat events."""
    events: list[dict] = []
    try:
        cmd, _ = decode_tars(payload)
    except Exception:
        return events

    ctype = cmd.get(0)
    raw_items: list[tuple[int | None, bytes]] = []
    if ctype == 7 and isinstance(cmd.get(1), (bytes, bytearray)):
        try:
            push, _ = decode_tars(cmd[1])
            uri = push.get(1)
            msg_bytes = push.get(2)
            if isinstance(uri, int) and isinstance(msg_bytes, (bytes, bytearray)):
                raw_items.append((uri, bytes(msg_bytes)))
        except Exception:
            return events
    elif ctype == 22 and isinstance(cmd.get(1), (bytes, bytearray)):
        try:
            v2, _ = decode_tars(cmd[1])
            for item in v2.get(1) if isinstance(v2.get(1), list) else []:
                if isinstance(item, dict):
                    uri = item.get(0)
                    msg_bytes = item.get(1)
                    if isinstance(uri, int) and isinstance(msg_bytes, (bytes, bytearray)):
                        raw_items.append((uri, bytes(msg_bytes)))
        except Exception:
            return events

    now = round(time.time(), 3)
    for uri, msg_bytes in raw_items:
        if uri == 1400:  # MessageNotice
            try:
                mn, _ = decode_tars(msg_bytes)
            except Exception:
                continue
            sender = mn.get(0) if isinstance(mn.get(0), dict) else {}
            user = str(sender.get(2) or "未知用户")
            uid = str(sender.get(0) or "")
            content = str(mn.get(3) or "").strip()
            if not content:
                continue
            events.append({
                "platform": "huya",
                "room_id": str(room_id),
                "event": "danmaku",
                "user": user,
                "uid": uid,
                "content": content,
                "text": f"{format_user_tag(user, uid)}: {content}",
                "ts": now,
            })
        elif uri == 6501:  # SendItemSubBroadcastPacket
            try:
                gn, _ = decode_tars(msg_bytes)
            except Exception:
                continue
            user = str(gn.get(6) or "未知用户")
            uid = str(gn.get(4) or "")
            gift_name = str(gn.get(20) or f"礼物#{gn.get(0) or 0}")
            count = max(1, safe_int(gn.get(2), 1))
            events.append({
                "platform": "huya",
                "room_id": str(room_id),
                "event": "gift",
                "user": user,
                "uid": uid,
                "gift_name": gift_name,
                "count": count,
                "price_rmb": 0.0,
                "text": f"[礼物] {format_user_tag(user, uid)} 送出 {gift_name}×{count}",
                "ts": now,
            })
    return events


def fetch_huya_room_meta(room_id: str) -> dict:
    """Fetch Huya presenter UID and room title from m.huya.com/<room_id>."""
    resp = requests.get(
        f"https://m.huya.com/{room_id}",
        headers=_HUYA_MOBILE_HEADERS,
        timeout=HTTP_TIMEOUT_S,
    )
    resp.raise_for_status()
    html = resp.text
    uid = ""
    for pattern in (
        r'lPresenterUid["\']?\s*[:=]\s*["\']?(\d+)',
        r'lChannelId["\']?\s*[:=]\s*["\']?(\d+)',
        r'lSubChannelId["\']?\s*[:=]\s*["\']?(\d+)',
    ):
        m = re.search(pattern, html)
        if m and m.group(1) != "0":
            uid = m.group(1)
            break
    if not uid:
        raise RuntimeError(f"未找到虎牙直播间 {room_id} 的主播 UID")

    title = ""
    for pattern in (
        r'"sIntroduction"\s*:\s*("(?:\\.|[^"\\])*")',
        r'"sRoomName"\s*:\s*("(?:\\.|[^"\\])*")',
    ):
        m = re.search(pattern, html)
        if m:
            try:
                decoded = str(json.loads(m.group(1))).strip()
            except Exception:
                decoded = ""
            if decoded:
                title = decoded
                break
    return {"uid": uid, "title": title}


# ── Twitch IRCv3 over WebSocket ─────────────────────────────────────────────

def format_twitch_join_commands(channel: str, nick: str) -> list[str]:
    """Return IRCv3 login/join commands for anonymous Twitch chat reading."""
    chan = str(channel).lower().lstrip("#")
    return [
        "CAP REQ :twitch.tv/tags twitch.tv/commands twitch.tv/membership",
        "PASS SCHMOOPIIE",
        f"NICK {nick}",
        f"JOIN #{chan}",
    ]


def _unescape_irc_tag(val: str) -> str:
    return _IRC_TAG_UNESCAPE_RE.sub(lambda m: _IRC_TAG_UNESCAPE_MAP[m.group(1)], str(val))


def parse_twitch_irc_line(
    line: str,
    *,
    room_id: str,
    self_nick: str = "",
    include_enter: bool = False,
) -> tuple[str | None, dict | None]:
    """Parse one Twitch IRCv3 line into (optional PONG reply, optional livechat event)."""
    raw = str(line or "").strip("\r\n")
    if not raw:
        return None, None
    if raw.startswith("PING"):
        rest = raw[4:].strip() or ":tmi.twitch.tv"
        return f"PONG {rest}", None

    tags: dict[str, str] = {}
    rest = raw
    if rest.startswith("@"):
        if " " not in rest:
            return None, None
        tag_str, rest = rest[1:].split(" ", 1)
        for kv in tag_str.split(";"):
            if "=" in kv:
                k, v = kv.split("=", 1)
                tags[k] = _unescape_irc_tag(v)
        rest = rest.lstrip()

    prefix_nick = ""
    if rest.startswith(":"):
        if " " not in rest:
            return None, None
        prefix, rest = rest[1:].split(" ", 1)
        prefix_nick = prefix.split("!", 1)[0]
        rest = rest.lstrip()

    trailing = ""
    if " :" in rest:
        head, trailing = rest.split(" :", 1)
    elif rest.startswith(":"):
        head, trailing = "", rest[1:]
    else:
        head = rest

    cmd_parts = head.split()
    cmd = cmd_parts[0].upper() if cmd_parts else ""
    now = round(time.time(), 3)

    if cmd == "PRIVMSG":
        content = trailing.strip()
        if not content:
            return None, None
        user = tags.get("display-name") or prefix_nick or "Unknown"
        uid = tags.get("user-id") or ""
        bits = safe_int(tags.get("bits"), 0)
        if bits > 0:
            return None, {
                "platform": "twitch",
                "room_id": str(room_id),
                "event": "gift",
                "user": user,
                "uid": uid,
                "gift_name": "Bits",
                "count": bits,
                "price_rmb": 0.0,
                "content": content,
                "text": f"[Bits] {format_user_tag(user, uid)} ×{bits}: {content}",
                "ts": now,
            }
        return None, {
            "platform": "twitch",
            "room_id": str(room_id),
            "event": "danmaku",
            "user": user,
            "uid": uid,
            "content": content,
            "text": f"{format_user_tag(user, uid)}: {content}",
            "ts": now,
        }

    if cmd == "USERNOTICE":
        msg_id = tags.get("msg-id") or ""
        if msg_id in (
            "sub", "resub", "subgift", "submysterygift",
            "giftpaidupgrade", "anongiftpaidupgrade", "primepaidupgrade",
        ):
            user = tags.get("display-name") or tags.get("login") or "Unknown"
            uid = tags.get("user-id") or ""
            sys_msg = tags.get("system-msg") or msg_id
            content = trailing.strip()
            return None, {
                "platform": "twitch",
                "room_id": str(room_id),
                "event": "guard",
                "user": user,
                "uid": uid,
                "gift_name": msg_id,
                "count": 1,
                "price_rmb": 0.0,
                "text": f"[{msg_id}] {format_user_tag(user, uid)}: {content or sys_msg}",
                "ts": now,
            }
        return None, None

    if cmd == "JOIN" and include_enter:
        if self_nick and prefix_nick.lower() == self_nick.lower():
            return None, None
        user = prefix_nick or "Unknown"
        return None, {
            "platform": "twitch",
            "room_id": str(room_id),
            "event": "enter",
            "user": user,
            "uid": "",
            "text": f"[Join] {user} joined",
            "ts": now,
        }

    return None, None
