"""Unit tests for LivechatPlugin: room parsing, protocol decoding, schema and lifecycle."""

import base64
import json
import struct
import zlib

import pytest

from plugins import livechat as lc
from plugins.livechat import (
    CARD,
    OUTPUT_TOPIC,
    LivechatPlugin,
    decode_proto_fields,
    fetch_bili_room_meta,
    normalize_buffer_size,
    pack_bili_auth,
    pack_bili_frame,
    parse_bili_command,
    parse_live_room,
    unpack_bili_frames,
)
from vision_stubs import _FakeExecutor, _wait_until


def test_parse_live_room_and_buffer_size():
    assert parse_live_room("mock") == ("mock", "mock")
    assert parse_live_room(" MOCK ") == ("mock", "mock")
    assert parse_live_room("0021452505") == ("bilibili", "21452505")
    assert parse_live_room("https://live.bilibili.com/22908869?spm=123") == ("bilibili", "22908869")
    assert parse_live_room("https://live.bilibili.com/h5/22908869?spm_id_from=333") == ("bilibili", "22908869")
    assert parse_live_room("【主播开播啦】点击链接看直播：https://live.bilibili.com/84074?visit_id=abc！") == (
        "bilibili",
        "84074",
    )

    for bad_room in (
        "",
        "   ",
        "abc",
        "-1",
        "0",
        "https://live.bilibili.com/notanumber",
        "https://live.douyin.com/12345",
        "rtmp://live.bilibili.com/22908869",
    ):
        with pytest.raises(ValueError):
            parse_live_room(bad_room)

    assert normalize_buffer_size(None) == 100
    assert normalize_buffer_size("") == 100
    assert normalize_buffer_size(50) == 50
    assert normalize_buffer_size("250") == 250
    for bad_buf in (5, 2000, True, False, 12.5, "abc"):
        with pytest.raises(ValueError):
            normalize_buffer_size(bad_buf)


def test_tool_schema_matches_simplified_card_contract():
    plugin = LivechatPlugin({}, _FakeExecutor())
    tool = plugin.get_tools()[0]

    assert "configSchema" not in tool
    assert tool["type"] == "sensor"
    assert tool["annotations"] == {"readOnlyHint": False}

    props = tool["inputSchema"]["properties"]
    assert set(props.keys()) == {"action", "room", "include_enter", "buffer_size"}
    assert "cookie" not in json.dumps(tool)

    actions = props["action"]["enum"]
    assert actions == ["start", "stop", "read", "info"]
    assert props["action"]["default"] == "read"

    action_params = tool["inputSchema"]["x-action-params"]
    assert set(action_params.keys()) == set(actions)
    for act, entry in action_params.items():
        assert set(entry["params"]).issubset(props.keys())
        assert entry["readOnly"] is (act == "info")

    enter_titles = [opt["title"] for opt in props["include_enter"]["oneOf"]]
    assert enter_titles == ["Chat & gifts only", "Include join notices"]
    assert props["buffer_size"]["minimum"] == 10
    assert props["buffer_size"]["maximum"] == 1000
    assert props["buffer_size"]["default"] == 100


def test_bili_binary_pack_and_zlib_unpack():
    auth = pack_bili_auth(21452505, token="tok_xyz", uid=0, buvid="b3")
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

    assert decode_proto_fields(b"\x08" + b"\x80" * 16 + b"\x01") == {}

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
    g2 = parse_bili_command({"cmd": "SEND_GIFT_V2", "data": {"pb": base64.b64encode(gift_pb).decode()}}, room_id="14709735")
    assert g2["event"] == "gift" and g2["user"] == "爱吃麻酱的小崔"
    assert g2["gift_name"] == "人气票" and g2["count"] == 1 and g2["price_rmb"] == 0.1


def test_mock_lifecycle_buffer_resize_and_unknown_action():
    assert LivechatPlugin.PREFIX == CARD
    executor = _FakeExecutor()
    plugin = LivechatPlugin({}, executor)

    info = plugin.dispatch(CARD, {"action": "info"})
    assert info["state"] == "idle" and info["buffer_size"] == 100

    # Preparing without a room succeeds cleanly; blank read returns error
    ready = plugin.dispatch(CARD, {"action": "start", "buffer_size": 25})
    assert ready["state"] == "idle" and ready["buffer_size"] == 25
    assert plugin.dispatch(CARD, {"action": "read"})["state"] == "error"

    start_res = plugin.dispatch(CARD, {"action": "start", "room": "mock"})
    assert start_res["state"] == "connecting"
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "read"})["count"] >= 1)

    read_res = plugin.dispatch(CARD, {"action": "read", "buffer_size": 15})
    assert read_res["buffer_size"] == 15
    assert "你好机器人" in read_res["events"][0]["text"]
    assert read_res["summary"]["danmaku"] == 1
    assert any(
        getattr(msg, "data", msg)
        for node in executor.nodes
        for pub in node.publishers
        if pub.topic == OUTPUT_TOPIC
        for msg in pub.messages
    )

    # Reject duplicate start while active
    dup = plugin.dispatch(CARD, {"action": "start", "room": "mock"})
    assert "请先 stop" in dup["message"]

    # Unknown actions (including removed `config` / `recent`) return None per perception contract
    assert plugin.dispatch(CARD, {"action": "config"}) is None
    assert plugin.dispatch(CARD, {"action": "recent"}) is None

    stop_res = plugin.dispatch(CARD, {"action": "stop"})
    assert stop_res["state"] == "idle"
    plugin.shutdown()


def test_bilibili_worker_receives_messages_and_handles_invalid_room():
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
        meta_fetcher=lambda rid: {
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
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "read"})["count"] >= 2)

    info = plugin.dispatch(CARD, {"action": "info"})
    assert info["state"] == "running"
    assert info["room_title"] == "测试直播间"
    assert info["popularity"] == 9876

    read_res = plugin.dispatch(CARD, {"action": "read"})
    assert read_res["events"][1]["user"] == "Frank"
    assert read_res["events"][1]["text"] == "Frank(1): 测试弹幕"

    # Invalid room on read() must return an error without breaking the active room or events
    bad_switch = plugin.dispatch(CARD, {"action": "read", "room": "https://live.douyin.com/999"})
    assert bad_switch["state"] == "error"
    still_up = plugin.dispatch(CARD, {"action": "read"})
    assert still_up["state"] == "running" and still_up["room_id"] == "123456" and still_up["count"] >= 2

    plugin.dispatch(CARD, {"action": "stop"})
    assert plugin.dispatch(CARD, {"action": "info"})["state"] == "idle"

    # Dispatch with omitted action defaults to read() and accepts share text / URL in `room`
    auto_direct = plugin.dispatch(CARD, {"room": "看直播 https://live.bilibili.com/123456?spm=1"})
    assert auto_direct["room_id"] == "123456" and auto_direct["state"] in ("connecting", "running")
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
    def failing_meta(rid):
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

    res = plugin.dispatch(CARD, {"action": "read", "room": "222"})
    assert first_stop.is_set()
    assert res["room_id"] == "222"
    plugin.dispatch(CARD, {"action": "stop"})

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

    def ok_meta(rid):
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
    r1 = plugin.dispatch(CARD, {"action": "read"})
    assert r1["count"] == 1
    assert len(r1["events"][0]["user"]) < 70
    assert len(r1["events"][0]["text"]) < 610

    plugin.dispatch(CARD, {"action": "read", "room": "111", "include_enter": True})
    assert plugin.dispatch(CARD, {"action": "info"})["include_enter"] is True

    r2 = plugin.dispatch(CARD, {"action": "read", "room": "222"})
    assert r2["room_id"] == "222" and r2["events"] == []
    plugin.dispatch(CARD, {"action": "stop"})


def test_fetch_bili_room_meta_wbi_signing_and_fallback_ws(monkeypatch):
    class FakeResp:
        def __init__(self, data):
            self._data = data

        def json(self):
            return self._data

    calls = []

    def fake_get_ok(url, params=None, headers=None, timeout=None):
        calls.append((url, params, headers))
        if "get_info" in url:
            return FakeResp({"code": 0, "data": {"room_id": 998877, "title": "测试间", "live_status": 1}})
        if "finger/spi" in url:
            return FakeResp({"code": 0, "data": {"b_3": "buvid_test"}})
        if "web-interface/nav" in url:
            return FakeResp({
                "code": 0,
                "data": {
                    "wbi_img": {
                        "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                        "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                    }
                },
            })
        if "getDanmuInfo" in url:
            assert "w_rid" in (params or {}) and "wts" in (params or {})
            assert headers.get("Cookie") == "buvid3=buvid_test"
            return FakeResp({
                "code": 0,
                "data": {
                    "token": "tok_wbi",
                    "host_list": [{"host": "tx-bj-live.chat.bilibili.com", "wss_port": 2245}],
                },
            })
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(lc.requests, "get", fake_get_ok)
    meta = fetch_bili_room_meta("123")
    assert meta["real_room_id"] == 998877
    assert meta["title"] == "测试间"
    assert meta["uid"] == 0
    assert meta["buvid3"] == "buvid_test"
    assert meta["token"] == "tok_wbi"
    assert meta["ws_urls"] == ["wss://tx-bj-live.chat.bilibili.com:2245/sub"]

    def fake_get_fallback(url, params=None, headers=None, timeout=None):
        if "getDanmuInfo" in url:
            raise RuntimeError("danmu api timeout")
        if "get_info" in url:
            return FakeResp({"code": 0, "data": {"room_id": 123, "title": "Fallback", "live_status": 0}})
        if "finger/spi" in url:
            return FakeResp({"data": {"b_3": ""}})
        return FakeResp({})

    monkeypatch.setattr(lc.requests, "get", fake_get_fallback)
    fallback = fetch_bili_room_meta("123")
    assert fallback["real_room_id"] == 123
    assert fallback["ws_urls"] == [lc._BILI_FALLBACK_WS]
