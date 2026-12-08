"""Unit tests for LivechatPlugin: Bilibili binary protocol, sanitization and lifecycle."""

import json
import struct
import zlib

import pytest

from plugins.livechat import (
    CARD,
    OUTPUT_TOPIC,
    LivechatPlugin,
    normalize_options,
    normalize_room_id,
    pack_bili_auth,
    pack_bili_frame,
    parse_bili_command,
    parse_cookie_fields,
    unpack_bili_frames,
)
from vision_stubs import _FakeExecutor, _wait_until


def test_option_validation_and_cookie_parsing():
    opts = normalize_options({
        "cookie": "SESSDATA=secret123; DedeUserID=42; buvid3=ABC-123",
        "buffer_size": "50",
    })
    assert opts["buffer_size"] == 50
    assert parse_cookie_fields(opts["cookie"]) == (42, "ABC-123")

    assert normalize_room_id("0021452505") == "21452505"
    assert normalize_room_id("https://live.bilibili.com/22908869?spm=123") == "22908869"
    assert normalize_room_id("") == ""

    for bad_room in ("abc", "-1", "https://live.bilibili.com/notanumber"):
        with pytest.raises(ValueError):
            normalize_room_id(bad_room)

    for bad in ({"buffer_size": 5}, {"buffer_size": 2000}, {"rooms": "bad"}, {"rooms": {"a": {"room_id": "abc"}}}):
        with pytest.raises(ValueError):
            normalize_options(bad)

    with_rooms = normalize_options({"rooms": {"company_bilibili": {"platform": "bilibili", "room_id": "https://live.bilibili.com/22908869"}}})
    assert with_rooms["rooms"]["company_bilibili"] == {"platform": "bilibili", "room_id": "22908869"}


def test_bili_binary_pack_and_zlib_unpack():
    auth = pack_bili_auth(21452505, token="tok_xyz", uid=42, buvid="b3")
    total_len, header_len, protover, op, _seq = struct.unpack_from(">IHHII", auth, 0)
    assert total_len == len(auth) and header_len == 16 and protover == 1 and op == 7
    body = json.loads(auth[16:].decode("utf-8"))
    assert body["roomid"] == 21452505 and body["key"] == "tok_xyz" and body["buvid"] == "b3"

    # Stacked two JSON commands compressed with zlib (protover=2)
    msg1 = json.dumps({"cmd": "DANMU_MSG", "info": [[0, 1, 25, 16777215, 1700000000123], "你好", [101, "Alice"]]}).encode("utf-8")
    msg2 = json.dumps({"cmd": "SEND_GIFT", "data": {"uname": "Bob", "uid": 202, "giftName": "辣条", "num": 3, "coin_type": "silver", "total_coin": 300, "timestamp": 1700000001}}).encode("utf-8")
    stacked = pack_bili_frame(5, msg1, protover=0) + pack_bili_frame(5, msg2, protover=0)
    outer = pack_bili_frame(5, zlib.compress(stacked), protover=2)

    frames = unpack_bili_frames(outer)
    assert len(frames) == 2
    ev1 = parse_bili_command(json.loads(frames[0][1]), room_id="21452505")
    ev2 = parse_bili_command(json.loads(frames[1][1]), room_id="21452505")
    assert ev1["event"] == "danmaku" and ev1["user"] == "Alice" and ev1["content"] == "你好"
    assert ev1["text"] == "Alice(101): 你好"
    assert ev2["event"] == "gift" and ev2["user"] == "Bob" and ev2["gift_name"] == "辣条" and ev2["price_rmb"] == 0.0
    assert "Bob(202)" in ev2["text"] and "辣条×3" in ev2["text"]


def test_bili_superchat_guard_and_enter_filtering():
    sc = parse_bili_command({
        "cmd": "SUPER_CHAT_MESSAGE",
        "data": {"uid": 9, "user_info": {"uname": "Carol"}, "message": "加油", "price": 30, "ts": 1700000005},
    }, room_id="100")
    assert sc["event"] == "superchat" and sc["price_rmb"] == 30.0 and sc["content"] == "加油"
    assert "Carol(9)" in sc["text"] and "加油" in sc["text"]

    # Malformed numeric fields must not raise ValueError
    malformed = parse_bili_command({
        "cmd": "SEND_GIFT",
        "data": {"uname": "Zed", "uid": 1, "giftName": "花", "num": "bad", "coin_type": "gold", "total_coin": "not-a-number"},
    }, room_id="100")
    assert malformed["event"] == "gift" and malformed["price_rmb"] == 0.0 and malformed["count"] == 1

    guard = parse_bili_command({
        "cmd": "GUARD_BUY",
        "data": {"uid": 10, "username": "Dave", "gift_name": "舰长", "num": 1, "price": 198000, "start_time": 1700000006},
    }, room_id="100")
    assert guard["event"] == "guard" and guard["price_rmb"] == 198.0

    enter_raw = {"cmd": "INTERACT_WORD", "data": {"uid": 11, "uname": "Eve", "msg_type": 1, "timestamp": 1700000007}}
    assert parse_bili_command(enter_raw, room_id="100", include_enter=False) is None
    assert parse_bili_command(enter_raw, room_id="100", include_enter=True)["event"] == "enter"

    # Overlong protobuf varint (>10 bytes) must be rejected immediately
    from plugins.livechat import decode_proto_fields
    assert decode_proto_fields(b"\x08" + b"\x80" * 16 + b"\x01") == {}

    # Real Bilibili *_V2 protobuf payloads (matching live room 84074 wire layout)
    def _pb_varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            out.append(b | (0x80 if n else 0))
            if not n:
                return bytes(out)

    def _pb_bytes(fn: int, data: bytes) -> bytes:
        return _pb_varint((fn << 3) | 2) + _pb_varint(len(data)) + data

    def _pb_int(fn: int, v: int) -> bytes:
        return _pb_varint((fn << 3) | 0) + _pb_varint(v)

    detail_pb = (
        _pb_int(1, 33988)
        + _pb_bytes(2, "人气票".encode("utf-8"))
        + _pb_int(3, 1)
        + _pb_int(7, 100)
        + _pb_bytes(8, b"gold")
        + _pb_int(10, 1796621217)
    )
    gift_pb = _pb_int(1, 492923174) + _pb_bytes(2, "爱吃麻酱的小崔".encode("utf-8")) + _pb_bytes(10, detail_pb)
    import base64
    g2 = parse_bili_command({"cmd": "SEND_GIFT_V2", "data": {"pb": base64.b64encode(gift_pb).decode()}}, room_id="14709735")
    assert g2["event"] == "gift" and g2["user"] == "爱吃麻酱的小崔"
    assert g2["gift_name"] == "人气票" and g2["count"] == 1 and g2["price_rmb"] == 0.1


def test_cookie_never_leaks_and_mock_lifecycle():
    assert LivechatPlugin.PREFIX == CARD
    executor = _FakeExecutor()
    plugin = LivechatPlugin({"cookie": "SESSDATA=top_secret_token"}, executor)

    tool = plugin.get_tools()[0]
    cfg_props = tool["configSchema"]["properties"]
    assert set(cfg_props.keys()) == {"rooms", "cookie", "buffer_size"}
    assert cfg_props["cookie"]["x-sensitive"] is True and cfg_props["cookie"]["format"] == "password"
    assert set(tool["inputSchema"]["properties"].keys()) == {"action", "room", "include_enter"}
    actions = set(tool["inputSchema"]["properties"]["action"]["enum"])
    action_params = tool["inputSchema"]["x-action-params"]
    assert set(action_params.keys()) == actions
    for entry in action_params.values():
        assert set(entry["params"]).issubset(tool["inputSchema"]["properties"].keys())

    info = plugin.dispatch(CARD, {"action": "info"})
    assert info["state"] == "idle"
    assert info["config"]["has_cookie"] is True
    assert "top_secret_token" not in json.dumps(info)

    start_res = plugin.dispatch(CARD, {"action": "start", "room": "mock"})
    assert start_res["state"] == "connecting"
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "recent"})["count"] >= 1)

    recent = plugin.dispatch(CARD, {"action": "recent"})
    assert recent["events"][0]["content"] if "content" in recent["events"][0] else recent["events"][0]["text"]
    assert "你好机器人" in recent["events"][0]["text"]
    assert recent["summary"]["danmaku"] == 1
    assert any((getattr(msg, "data", msg)) for node in executor.nodes for pub in node.publishers
               if pub.topic == OUTPUT_TOPIC for msg in pub.messages)

    # Reject duplicate start while active
    dup = plugin.dispatch(CARD, {"action": "start", "room": "mock"})
    assert "请先 stop" in dup["message"]

    # Runtime config update
    cfg_res = plugin.dispatch(CARD, {"action": "config", "buffer_size": 25})
    assert cfg_res["config"]["buffer_size"] == 25

    stop_res = plugin.dispatch(CARD, {"action": "stop"})
    assert stop_res["state"] == "idle"
    plugin.shutdown()


def test_bilibili_worker_receives_messages_and_popularity():
    bad_gift = json.dumps({"cmd": "SEND_GIFT", "data": {"uname": "X", "total_coin": "not-a-number"}}).encode("utf-8")
    msg1 = json.dumps({"cmd": "DANMU_MSG", "info": [[0, 1, 25, 16777215, 1700000000000], "测试弹幕", [1, "Frank"]]}).encode("utf-8")
    compressed = pack_bili_frame(
        5,
        zlib.compress(pack_bili_frame(5, bad_gift, protover=0) + pack_bili_frame(5, msg1, protover=0)),
        protover=2,
    )
    hb_reply = pack_bili_frame(3, struct.pack(">I", 9876), protover=1)

    class FakeWS:
        def __init__(self, url, headers):
            self.url = url
            self.headers = headers
            self.sent = []
            self._queue = [(0x2, hb_reply), (0x2, compressed)]
            self.closed = False

        def connect(self):
            pass

        def send_binary(self, payload):
            self.sent.append(payload)

        def recv(self):
            if self._queue:
                return self._queue.pop(0)
            return None

        def close(self):
            self.closed = True

    executor = _FakeExecutor()
    plugin = LivechatPlugin(
        {},
        executor,
        ws_factory=lambda url, headers: FakeWS(url, headers),
        meta_fetcher=lambda rid, _cookie: {
            "real_room_id": int(rid),
            "title": "测试直播间",
            "uid": 0,
            "buvid3": "b3",
            "token": "tk",
            "ws_urls": ["wss://example.invalid/sub"],
        },
    )
    res = plugin.dispatch(CARD, {"action": "start", "room": "https://live.bilibili.com/123456"})
    assert res["state"] == "connecting"
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "recent"})["count"] >= 2)

    info = plugin.dispatch(CARD, {"action": "info"})
    assert info["state"] == "running"
    assert info["room_title"] == "测试直播间"
    assert info["popularity"] == 9876

    recent = plugin.dispatch(CARD, {"action": "recent"})
    assert recent["events"][1]["user"] == "Frank"
    assert recent["events"][1]["text"] == "Frank(1): 测试弹幕"

    plugin.dispatch(CARD, {"action": "stop"})
    assert plugin.dispatch(CARD, {"action": "info"})["state"] == "idle"

    # Dispatch with omitted action defaults to recent() and accepts direct room ID in `room`
    auto_direct = plugin.dispatch(CARD, {"room": "https://live.bilibili.com/123456"})
    assert auto_direct["room_id"] == "123456" and auto_direct["state"] in ("connecting", "running")
    plugin.dispatch(CARD, {"action": "stop"})

    # Auto-connect directly from recent() using saved room name (no explicit connect step)
    plugin.dispatch(CARD, {"action": "config", "rooms": {
        "company_bilibili": {"platform": "bilibili", "room_id": "22908869"},
        "backup": {"platform": "bilibili", "room_id": "84074"},
    }})
    ready = plugin.dispatch(CARD, {"action": "start"})
    assert ready["state"] == "idle" and ready["rooms"] == ["company_bilibili", "backup"]
    bad_room = plugin.dispatch(CARD, {"action": "recent", "room": "unknown_room"})
    assert bad_room["state"] == "error" and "company_bilibili" in bad_room["message"]
    auto = plugin.dispatch(CARD, {"action": "recent", "room": "company_bilibili"})
    assert auto["room_id"] == "22908869" and auto["state"] in ("connecting", "running")
    plugin.dispatch(CARD, {"action": "stop"})


def test_websocket_fragmented_binary_reassembly():
    from plugins.livechat import SimpleWebSocket

    def _server_frame(fin: bool, opcode: int, payload: bytes) -> bytes:
        b1 = (0x80 if fin else 0x00) | (opcode & 0x0F)
        ln = len(payload)
        return bytes([b1, ln]) + payload

    raw_stream = (
        _server_frame(False, 0x2, b"hello ")
        + _server_frame(True, 0x9, b"hb")  # interleaved ping mid-fragmentation
        + _server_frame(True, 0x0, b"world")
    )
    ws = SimpleWebSocket("ws://127.0.0.1:1/sub")
    ws._rx = bytearray(raw_stream)
    sent = []
    ws.send_frame = lambda op, p: sent.append((op, p))
    ws._sock = object()

    assert ws.recv() == (0x2, b"hello world")
    assert sent == [(0xA, b"hb")]

    ws_bad = SimpleWebSocket("ws://127.0.0.1:1/sub")
    ws_bad._rx = bytearray(_server_frame(True, 0x0, b"orphan"))
    ws_bad._sock = object()
    with pytest.raises(ValueError):
        ws_bad.recv()


def test_websocket_handshake_caps_unterminated_headers(monkeypatch):
    from plugins import livechat as lc

    class EndlessSock:
        def __init__(self):
            self.closed = False

        def settimeout(self, _t):
            pass

        def sendall(self, _data):
            pass

        def recv(self, n):
            return b"X" * min(n, 4096)

        def close(self):
            self.closed = True

    monkeypatch.setattr(lc.socket, "create_connection", lambda *_a, **_kw: EndlessSock())
    ws = lc.SimpleWebSocket("ws://127.0.0.1:80/sub")
    with pytest.raises(ValueError, match="过大"):
        ws.connect()


def test_switching_from_error_state_stops_previous_worker():
    stops = []

    def failing_meta(rid, _cookie):
        if rid == "111":
            raise RuntimeError("network down")
        return {
            "real_room_id": int(rid),
            "title": "OK",
            "uid": 0,
            "buvid3": "b3",
            "token": "tk",
            "ws_urls": ["wss://example.invalid/sub"],
        }

    class IdleWS:
        def __init__(self, *_a):
            pass
        def connect(self):
            pass
        def send_binary(self, _p):
            pass
        def recv(self):
            return None
        def close(self):
            pass

    plugin = LivechatPlugin({}, _FakeExecutor(), ws_factory=IdleWS, meta_fetcher=failing_meta)
    plugin.dispatch(CARD, {"action": "start", "room": "111"})
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "info"})["state"] == "error")
    first_stop = plugin._stop_event
    stops.append(first_stop)

    # Switching room via recent() while in error state must stop the old worker first
    res = plugin.dispatch(CARD, {"action": "recent", "room": "222"})
    assert first_stop.is_set()
    assert res["room_id"] == "222"
    plugin.dispatch(CARD, {"action": "stop"})

    # Calling start() directly while in error state must also stop the previous worker
    plugin.dispatch(CARD, {"action": "start", "room": "111"})
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "info"})["state"] == "error")
    second_stop = plugin._stop_event
    res2 = plugin.dispatch(CARD, {"action": "start", "room": "222"})
    assert second_stop.is_set()
    assert res2["room_id"] == "222"
    plugin.dispatch(CARD, {"action": "stop"})


def test_room_switch_clears_old_events_include_enter_updates_and_truncates():
    class RoomWS:
        def __init__(self, url, headers):
            self.url = url
        def connect(self):
            pass
        def send_binary(self, _p):
            pass
        def recv(self):
            return None
        def close(self):
            pass

    def ok_meta(rid, _cookie):
        return {
            "real_room_id": int(rid),
            "title": f"Room {rid}",
            "uid": 0,
            "buvid3": "b3",
            "token": "tk",
            "ws_urls": ["wss://example.invalid/sub"],
        }

    plugin = LivechatPlugin({}, _FakeExecutor(), ws_factory=RoomWS, meta_fetcher=ok_meta)
    plugin.dispatch(CARD, {"action": "start", "room": "111", "include_enter": False})
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "info"})["state"] == "running")

    # Inject oversized danmaku into room 111
    plugin._emit_event({
        "platform": "bilibili",
        "room_id": "111",
        "event": "danmaku",
        "user": "U" * 200,
        "uid": "1",
        "content": "A" * 2000,
        "text": "X" * 2000,
        "ts": 1.0,
    })
    r1 = plugin.dispatch(CARD, {"action": "recent"})
    assert r1["count"] == 1
    assert len(r1["events"][0]["user"]) < 70
    assert len(r1["events"][0]["text"]) < 610

    # Updating include_enter on an already-running room takes effect immediately
    plugin.dispatch(CARD, {"action": "recent", "room": "111", "include_enter": True})
    assert plugin.dispatch(CARD, {"action": "info"})["include_enter"] is True

    # Switch to room 222 clears room 111's buffered events
    r2 = plugin.dispatch(CARD, {"action": "recent", "room": "222"})
    assert r2["room_id"] == "222" and r2["events"] == []
    plugin.dispatch(CARD, {"action": "stop"})


def test_get_tools_exposes_configured_room_names_as_dropdown_enum():
    plugin = LivechatPlugin({}, _FakeExecutor())
    assert "enum" not in plugin.get_tools()[0]["inputSchema"]["properties"]["room"]

    plugin.dispatch(CARD, {"action": "config", "rooms": {
        "zeta": {"platform": "bilibili", "room_id": "84074"},
        "company_bilibili": {"platform": "bilibili", "room_id": "22908869"},
    }})
    room_prop = plugin.get_tools()[0]["inputSchema"]["properties"]["room"]
    assert room_prop["enum"] == ["company_bilibili", "zeta"]


def test_cookie_rejects_control_chars_and_never_leaks_in_logs(caplog):
    secret = "SESSDATA=super_secret_val\r\nX-Injected: 1"
    with pytest.raises(ValueError, match="控制字符"):
        normalize_options({"cookie": secret})

    plugin = LivechatPlugin({}, _FakeExecutor())
    res = plugin.dispatch(CARD, {"action": "config", "cookie": secret})
    assert res["state"] == "error"
    assert "super_secret_val" not in res["message"]
    assert "super_secret_val" not in caplog.text
