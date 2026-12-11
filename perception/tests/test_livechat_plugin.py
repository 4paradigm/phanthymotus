"""Unit tests for LivechatPlugin: URL routing, Bilibili/Douyu/Huya/Twitch codecs, schema and lifecycle."""

import base64
import json
import struct
import zlib

import pytest

from plugins import livechat_protocols as lcp
from plugins.livechat import (
    CARD,
    OUTPUT_TOPIC,
    LivechatPlugin,
    fetch_bili_room_meta,
    normalize_buffer_size,
    pack_bili_auth,
    pack_bili_frame,
    pack_douyu_frame,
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
from plugins.livechat_protocols import (
    decode_proto_fields,
    decode_tars,
    tars_encode_bytes,
    tars_encode_int,
    tars_encode_str,
)
from vision_stubs import _FakeExecutor, _wait_until


def test_parse_live_room_and_buffer_size():
    assert parse_live_room("mock") == ("mock", "mock")
    assert parse_live_room(" MOCK ") == ("mock", "mock")
    assert parse_live_room("0021452505") == ("bilibili", "21452505")
    assert parse_live_room("https://live.bilibili.com/22908869?spm=123") == ("bilibili", "22908869")
    assert parse_live_room("https://live.bilibili.com/h5/22908869?spm_id_from=333") == ("bilibili", "22908869")
    assert parse_live_room("【主播开播啦】https://live.bilibili.com/84074?visit_id=abc！") == ("bilibili", "84074")

    # Twitch
    assert parse_live_room("https://www.twitch.tv/Shroud") == ("twitch", "shroud")
    assert parse_live_room("https://m.twitch.tv/popout/tarik/chat?no-mobile-redirect=true") == ("twitch", "tarik")

    # Douyu
    assert parse_live_room("https://www.douyu.com/6925114?dyshid=1") == ("douyu", "6925114")
    assert parse_live_room("https://www.douyu.com/topic/s14?rid=9999") == ("douyu", "9999")
    assert parse_live_room("https://m.douyu.com/yjj") == ("douyu", "yjj")

    # Huya
    assert parse_live_room("https://www.huya.com/485503") == ("huya", "485503")
    assert parse_live_room("快来看直播 https://m.huya.com/uzi！") == ("huya", "uzi")

    for bad_room in (
        "",
        "   ",
        "abc",
        "-1",
        "0",
        "https://live.bilibili.com/notanumber",
        "https://www.twitch.tv/directory/all",
        "https://www.douyu.com/directory/all",
        "https://www.huya.com/g/lol",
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
    assert actions == ["start", "stop", "read", "disconnect", "info"]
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


def test_douyu_stt_pack_unpack_and_worker():
    raw1 = "type@=chatmsg/rid@=6925114/uid@=12/nn@=DyUser/txt@=hello@Sworld@A2/"
    raw2 = "type@=dgb/rid@=6925114/uid@=34/nn@=Gifter/gfid@=20001/gfcnt@=5/gfsn@=弱鸡/"
    raw3 = "type@=uenter/rid@=6925114/uid@=56/nn@=Joiner/"
    stacked = pack_douyu_frame(raw1) + pack_douyu_frame(raw2) + pack_douyu_frame(raw3)
    unpacked = unpack_douyu_frames(stacked)
    assert len(unpacked) == 3

    ev1 = parse_douyu_message(parse_douyu_stt(unpacked[0]), room_id="6925114")
    assert ev1["platform"] == "douyu" and ev1["event"] == "danmaku"
    assert ev1["user"] == "DyUser" and ev1["content"] == "hello/world@2"
    ev2 = parse_douyu_message(parse_douyu_stt(unpacked[1]), room_id="6925114")
    assert ev2["event"] == "gift" and ev2["gift_name"] == "弱鸡" and ev2["count"] == 5
    assert parse_douyu_message(parse_douyu_stt(unpacked[2]), room_id="6925114", include_enter=False) is None
    assert parse_douyu_message(parse_douyu_stt(unpacked[2]), room_id="6925114", include_enter=True)["event"] == "enter"

    class FakeDouyuWS:
        def __init__(self, url, headers):
            self.sent = []
            self._queue = [(0x2, stacked)]

        def connect(self):
            pass

        def send_binary(self, p):
            self.sent.append(p)

        def recv(self):
            return self._queue.pop(0) if self._queue else None

        def close(self):
            pass

    plugin = LivechatPlugin(
        {},
        _FakeExecutor(),
        ws_factory=FakeDouyuWS,
        douyu_meta_fetcher=lambda _slug: {"real_room_id": "6925114", "title": "斗鱼测试间"},
    )
    res = plugin.dispatch(CARD, {"action": "read", "room": "https://www.douyu.com/topic/s14?rid=6925114"})
    assert res["platform"] == "douyu" and res["room_id"] == "6925114"
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "read"})["count"] >= 2)
    out = plugin.dispatch(CARD, {"action": "read"})
    assert out["events"][0]["content"] == "hello/world@2"
    assert out["events"][1]["gift_name"] == "弱鸡"
    assert plugin.dispatch(CARD, {"action": "info"})["room_title"] == "斗鱼测试间"
    plugin.dispatch(CARD, {"action": "stop"})


def test_huya_tars_decode_and_worker():
    # Registration packet decodes cleanly
    reg_pkt = pack_huya_register("1199668582454")
    top_reg, _ = decode_tars(reg_pkt)
    assert top_reg[0] == 16

    # Build a MessageNotice (1400) inside EWSCmdS2C_MsgPushReq (7)
    def _tars_struct(tag: int, inner: bytes) -> bytes:
        return bytes([(tag << 4) | 10]) + inner + bytes([11])

    user_info = tars_encode_int(0, 777) + tars_encode_str(2, "虎牙观众")
    msg_notice = _tars_struct(0, user_info) + tars_encode_str(3, "虎牙弹幕666")
    push_msg = tars_encode_int(1, 1400) + tars_encode_bytes(2, msg_notice)
    cmd7 = tars_encode_int(0, 7) + tars_encode_bytes(1, push_msg)

    # Build a SendItemSubBroadcastPacket (6501) inside EWSCmdS2C_MsgPushReq_V2 (22)
    gift_notice = (
        tars_encode_int(0, 4)
        + tars_encode_int(2, 10)
        + tars_encode_int(4, 888)
        + tars_encode_str(6, "金主")
        + tars_encode_str(20, "虎粮")
    )
    v2_item = tars_encode_int(0, 6501) + tars_encode_bytes(1, gift_notice)
    v2_list = bytes([(1 << 4) | 9]) + tars_encode_int(0, 1) + _tars_struct(0, v2_item)
    cmd22 = tars_encode_int(0, 22) + tars_encode_bytes(1, v2_list)

    ev_danmu = parse_huya_push_events(cmd7, room_id="485503")
    assert len(ev_danmu) == 1 and ev_danmu[0]["event"] == "danmaku"
    assert ev_danmu[0]["user"] == "虎牙观众" and ev_danmu[0]["content"] == "虎牙弹幕666"

    ev_gift = parse_huya_push_events(cmd22, room_id="485503")
    assert len(ev_gift) == 1 and ev_gift[0]["event"] == "gift"
    assert ev_gift[0]["gift_name"] == "虎粮" and ev_gift[0]["count"] == 10

    # Deeply nested / oversized TARS must be bounded safely
    deep = bytes([(0 << 4) | 10]) * 12
    assert parse_huya_push_events(deep, room_id="485503") == []

    class FakeHuyaWS:
        def __init__(self, url, headers):
            self._queue = [(0x2, cmd7), (0x2, cmd22)]

        def connect(self):
            pass

        def send_binary(self, _p):
            pass

        def send_ping(self, _p=b""):
            pass

        def recv(self):
            return self._queue.pop(0) if self._queue else None

        def close(self):
            pass

    plugin = LivechatPlugin(
        {},
        _FakeExecutor(),
        ws_factory=FakeHuyaWS,
        huya_meta_fetcher=lambda _slug: {"uid": "1199668582454", "title": "虎牙户外间"},
    )
    res = plugin.dispatch(CARD, {"action": "read", "room": "https://www.huya.com/485503"})
    assert res["platform"] == "huya" and res["room_id"] == "485503"
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "read"})["count"] >= 2)
    out = plugin.dispatch(CARD, {"action": "read"})
    assert out["events"][0]["content"] == "虎牙弹幕666"
    assert out["events"][1]["gift_name"] == "虎粮"
    plugin.dispatch(CARD, {"action": "stop"})


def test_twitch_irc_parsing_and_worker():
    pong, ev = parse_twitch_irc_line("PING :tmi.twitch.tv", room_id="shroud")
    assert pong == "PONG :tmi.twitch.tv" and ev is None

    _, dm = parse_twitch_irc_line(
        "@badge-info=;display-name=Alice\\sW;user-id=9001 :alicew!alicew@alicew.tmi.twitch.tv PRIVMSG #shroud :hello world",
        room_id="shroud",
    )
    assert dm["platform"] == "twitch" and dm["event"] == "danmaku"
    assert dm["user"] == "Alice W" and dm["content"] == "hello world"

    _, bits = parse_twitch_irc_line(
        "@bits=500;display-name=CheerUser;user-id=9002 :cheer!c@c.tmi.twitch.tv PRIVMSG #shroud :Cheer500 nice play",
        room_id="shroud",
    )
    assert bits["event"] == "gift" and bits["gift_name"] == "Bits" and bits["count"] == 500

    _, sub = parse_twitch_irc_line(
        "@display-name=SubUser;msg-id=resub;user-id=9003 :tmi.twitch.tv USERNOTICE #shroud :Thanks for streaming!",
        room_id="shroud",
    )
    assert sub["event"] == "guard" and sub["gift_name"] == "resub"

    assert parse_twitch_irc_line(
        ":justinfan12345!justinfan12345@justinfan12345.tmi.twitch.tv JOIN #shroud",
        room_id="shroud",
        self_nick="justinfan12345",
        include_enter=True,
    )[1] is None
    assert parse_twitch_irc_line(
        ":viewer99!v@v.tmi.twitch.tv JOIN #shroud",
        room_id="shroud",
        self_nick="justinfan12345",
        include_enter=True,
    )[1]["event"] == "enter"

    class FakeTwitchWS:
        def __init__(self, url, headers):
            self.sent_texts = []
            self._queue = [
                (0x1, b"PING :tmi.twitch.tv\r\n@display-name=Bob;user-id=7 :bob!b@b PRIVMSG #shroud :hi robot\r\n"),
            ]

        def connect(self):
            pass

        def send_text(self, text):
            self.sent_texts.append(text)

        def recv(self):
            return self._queue.pop(0) if self._queue else None

        def close(self):
            pass

    created = []

    def _ws_fac(url, headers):
        ws = FakeTwitchWS(url, headers)
        created.append(ws)
        return ws

    plugin = LivechatPlugin({}, _FakeExecutor(), ws_factory=_ws_fac)
    res = plugin.dispatch(CARD, {"action": "read", "room": "https://www.twitch.tv/shroud"})
    assert res["platform"] == "twitch" and res["room_id"] == "shroud"
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "read"})["count"] >= 1)
    assert any(s == "CAP REQ :twitch.tv/tags twitch.tv/commands twitch.tv/membership" for s in created[0].sent_texts)
    assert any(s == "PONG :tmi.twitch.tv" for s in created[0].sent_texts)
    assert any(s == "JOIN #shroud" for s in created[0].sent_texts)
    assert plugin.dispatch(CARD, {"action": "read"})["events"][0]["content"] == "hi robot"
    plugin.dispatch(CARD, {"action": "stop"})

    # IRCv3 tag unescaping must run in a single pass (e.g. escaped backslash before ':' or 'n')
    _, escaped_dm = parse_twitch_irc_line(
        r"@display-name=A\:B\\:\sC\\nD :a!a@a PRIVMSG #shroud :hi",
        room_id="shroud",
    )
    assert escaped_dm["user"] == "A;B\\: C\\nD"


def test_mock_lifecycle_buffer_resize_and_unknown_action():
    assert LivechatPlugin.PREFIX == CARD
    executor = _FakeExecutor()
    plugin = LivechatPlugin({}, executor)

    info = plugin.dispatch(CARD, {"action": "info"})
    assert info["state"] == "idle" and info["buffer_size"] == 100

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

    dup = plugin.dispatch(CARD, {"action": "start", "room": "mock"})
    assert "请先 stop" in dup["message"]

    assert plugin.dispatch(CARD, {"action": "config"}) is None
    assert plugin.dispatch(CARD, {"action": "recent"}) is None

    # Card-facing disconnect stops the active room cleanly and allows reconnecting via read
    disc_res = plugin.dispatch(CARD, {"action": "disconnect"})
    assert disc_res["state"] == "idle"
    assert plugin.dispatch(CARD, {"action": "info"})["state"] == "idle"
    reconn = plugin.dispatch(CARD, {"action": "read", "room": "mock"})
    assert reconn["state"] in ("connecting", "running") and reconn["room_id"] == "mock"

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
            self._queue = [(0x2, hb_reply), (0x2, compressed)]

        def connect(self):
            pass

        def send_binary(self, _p):
            pass

        def recv(self):
            return self._queue.pop(0) if self._queue else None

        def close(self):
            pass

    executor = _FakeExecutor()
    plugin = LivechatPlugin(
        {},
        executor,
        ws_factory=FakeWS,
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

    bad_switch = plugin.dispatch(CARD, {"action": "read", "room": "https://live.douyin.com/999"})
    assert bad_switch["state"] == "error"
    still_up = plugin.dispatch(CARD, {"action": "read"})
    assert still_up["state"] == "running" and still_up["room_id"] == "123456" and still_up["count"] >= 2

    plugin.dispatch(CARD, {"action": "stop"})
    assert plugin.dispatch(CARD, {"action": "info"})["state"] == "idle"

    auto_direct = plugin.dispatch(CARD, {"room": "看直播 https://live.bilibili.com/123456?spm=1"})
    assert auto_direct["room_id"] == "123456" and auto_direct["state"] in ("connecting", "running")
    plugin.dispatch(CARD, {"action": "stop"})


def test_websocket_fragmented_binary_and_text_reassembly():
    from plugins.livechat_protocols import SimpleWebSocket

    def _server_frame(fin: bool, opcode: int, payload: bytes) -> bytes:
        b1 = (0x80 if fin else 0x00) | (opcode & 0x0F)
        ln = len(payload)
        return bytes([b1, ln]) + payload

    raw_stream = (
        _server_frame(False, 0x2, b"hello ")
        + _server_frame(True, 0x9, b"hb")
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

    monkeypatch.setattr(lcp.socket, "create_connection", lambda *_a, **_kw: EndlessSock())
    ws = lcp.SimpleWebSocket("ws://127.0.0.1:80/sub")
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

    def fake_get_ok(url, params=None, headers=None, timeout=None):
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

    monkeypatch.setattr(lcp.requests, "get", fake_get_ok)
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

    monkeypatch.setattr(lcp.requests, "get", fake_get_fallback)
    fallback = fetch_bili_room_meta("123")
    assert fallback["real_room_id"] == 123
    assert fallback["ws_urls"] == [lcp._BILI_FALLBACK_WS]


def test_fetch_douyu_room_meta_resolves_short_vanity_id_and_betard_fallback(monkeypatch):
    class FakeResp:
        def __init__(self, *, text="", data=None):
            self.text = text
            self._data = data

        def json(self):
            if self._data is None:
                raise ValueError("not json")
            return self._data

    def fake_get_short(url, headers=None, timeout=None):
        if "m.douyu.com/171717" in url:
            return FakeResp(text='<script>window.$DATA={"rid":9263298,"roomName":"和平集市\\u70ed卖"};</script>')
        raise AssertionError(f"betard should not be needed when m.douyu.com succeeds: {url}")

    monkeypatch.setattr(lcp.requests, "get", fake_get_short)
    meta = lcp.fetch_douyu_room_meta("171717")
    assert meta == {"real_room_id": "9263298", "title": "和平集市热卖"}

    def fake_get_betard_fallback(url, headers=None, timeout=None):
        if "m.douyu.com" in url:
            raise RuntimeError("mobile page blocked")
        if "betard/6925114" in url:
            return FakeResp(data={"room": {"room_id": 6925114, "room_name": "兜底房间"}})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(lcp.requests, "get", fake_get_betard_fallback)
    fb = lcp.fetch_douyu_room_meta("6925114")
    assert fb == {"real_room_id": "6925114", "title": "兜底房间"}


def test_bili_zlib_depth_and_aggregate_budget_bounds(monkeypatch):
    inner = pack_bili_frame(5, b'{"cmd":"DANMU_MSG","info":[[],"hi",[1,"A"]]}', protover=0)
    pkt = inner
    for _ in range(lcp.MAX_BILI_ZLIB_DEPTH):
        pkt = pack_bili_frame(5, zlib.compress(pkt), protover=2)
    # Within depth limit succeeds
    assert len(unpack_bili_frames(pkt)) == 1
    # One more nested level exceeds MAX_BILI_ZLIB_DEPTH and is dropped safely
    too_deep = pack_bili_frame(5, zlib.compress(pkt), protover=2)
    assert unpack_bili_frames(too_deep) == []

    # Aggregate budget stops subsequent stacked compressed frames cleanly
    monkeypatch.setattr(lcp, "MAX_ZLIB_BYTES", 100)
    small = pack_bili_frame(5, b"X" * 40, protover=0)  # 56 bytes uncompressed
    z1 = pack_bili_frame(5, zlib.compress(small), protover=2)
    z2 = pack_bili_frame(5, zlib.compress(small), protover=2)
    assert len(unpack_bili_frames(z1 + z2)) == 1


def test_uid_and_event_fields_are_bounded_before_retention():
    executor = _FakeExecutor()
    plugin = LivechatPlugin({}, executor)
    plugin.dispatch(CARD, {"action": "start"})
    plugin._emit_event({
        "platform": "bilibili",
        "room_id": "R" * 500,
        "event": "danmaku",
        "user": "U" * 500,
        "uid": "9" * 10000,
        "content": "C" * 2000,
        "text": "T" * 2000,
        "ts": 1.0,
    })
    ev = plugin.dispatch(CARD, {"action": "info"})
    assert ev["buffered_count"] == 1
    with plugin._lock:
        stored = dict(plugin._events[-1])
    assert len(stored["uid"]) <= lcp.MAX_UID_LEN + 1
    assert len(stored["room_id"]) <= lcp.MAX_UID_LEN + 1
    assert len(stored["user"]) <= lcp.MAX_USER_LEN + 1
    assert len(stored["content"]) <= lcp.MAX_CONTENT_LEN + 1
    assert len(stored["text"]) <= lcp.MAX_TEXT_LEN + 1
    raw_pub = executor.nodes[0].publishers[0].messages[-1]
    published = getattr(raw_pub, "data", raw_pub)
    assert len(published.encode("utf-8")) < 4096
    plugin.shutdown()


def test_tars_nested_list_and_unhashable_map_bounds():
    # Deeply nested list (typ=9) exceeding MAX_TARS_DEPTH must return [] safely
    nested_list = b""
    for _ in range(lcp.MAX_TARS_DEPTH + 3):
        nested_list = bytes([9]) + tars_encode_int(0, 1) + nested_list
    assert parse_huya_push_events(tars_encode_int(0, 7) + tars_encode_bytes(1, nested_list), room_id="485503") == []

    # Map (typ=8) with an unhashable struct key (typ=10) raises ValueError in decode_tars
    unhashable_map = bytes([8]) + tars_encode_int(0, 1) + bytes([10, 11]) + tars_encode_int(0, 1)
    with pytest.raises(ValueError):
        decode_tars(unhashable_map)


def test_simple_websocket_tls_cleanup_close_before_connect_and_frag_timeout(monkeypatch):
    # 1. wrap_socket failure closes raw socket instead of leaking it
    closed_flags = []

    class FakeRawSock:
        def settimeout(self, _t):
            pass

        def close(self):
            closed_flags.append(True)

    class FakeCtx:
        def set_ciphers(self, _c):
            pass

        def wrap_socket(self, _raw, server_hostname=None):
            raise OSError("tls handshake failed")

    monkeypatch.setattr(lcp.socket, "create_connection", lambda *_a, **_kw: FakeRawSock())
    monkeypatch.setattr(lcp.ssl, "create_default_context", lambda: FakeCtx())
    ws_tls = lcp.SimpleWebSocket("wss://example.invalid:8506/")
    with pytest.raises(OSError, match="tls handshake failed"):
        ws_tls.connect()
    assert closed_flags == [True]

    # 2. close() before connect() prevents opening a socket
    ws_closed = lcp.SimpleWebSocket("ws://127.0.0.1:80/sub")
    ws_closed.close()
    with pytest.raises(ConnectionError):
        ws_closed.connect()

    # 3. Incomplete fragmented frame raises TimeoutError after MAX_FRAG_TIMEOUTS
    import socket as _sock
    frag_head = bytes([0x02, 2]) + b"hi"  # fin=False, opcode=2, len=2

    class FragTimeoutSock:
        def recv(self, _n):
            raise _sock.timeout()

        def shutdown(self, _how):
            pass

        def close(self):
            pass

    ws_frag = lcp.SimpleWebSocket("ws://127.0.0.1:80/sub")
    ws_frag._rx = bytearray(frag_head)
    ws_frag._sock = FragTimeoutSock()
    monkeypatch.setattr(lcp, "MAX_FRAG_TIMEOUTS", 2)
    with pytest.raises(TimeoutError):
        ws_frag.recv()


def test_read_preserves_room_on_transient_error_exits_fast_and_keeps_enter(monkeypatch):
    import time as _time

    def failing_meta(rid):
        if rid == "999":
            raise RuntimeError("boom")
        return {
            "real_room_id": int(rid),
            "title": f"Room {rid}",
            "uid": 0,
            "buvid3": "b3",
            "token": "tk",
            "ws_urls": ["wss://example.invalid/sub"],
        }

    class SlowFailWS:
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

    plugin = LivechatPlugin({}, _FakeExecutor(), ws_factory=SlowFailWS, meta_fetcher=failing_meta)
    plugin.dispatch(CARD, {"action": "start", "room": "111", "include_enter": True})
    assert _wait_until(lambda: plugin.dispatch(CARD, {"action": "info"})["state"] == "running")

    # Switching room without explicitly passing include_enter must preserve prior True
    sw = plugin.dispatch(CARD, {"action": "read", "room": "222"})
    assert sw["room_id"] == "222"
    assert plugin.dispatch(CARD, {"action": "info"})["include_enter"] is True

    # Emit one event, then simulate worker entering transient `error` state
    plugin._emit_event({
        "platform": "bilibili",
        "room_id": "222",
        "event": "danmaku",
        "user": "G",
        "uid": "7",
        "content": "cached",
        "text": "G(7): cached",
        "ts": 1.0,
    })
    with plugin._lock:
        plugin._state = "error"
        plugin._error = "连接异常: transient drop"

    r_err = plugin.dispatch(CARD, {"action": "read"})
    assert r_err["state"] == "error"
    assert r_err["room_id"] == "222"
    assert r_err["count"] == 1
    assert "transient drop" in r_err["error"]

    # Switching to immediately failing room breaks settle loop well under 1.0s and surfaces error
    t0 = _time.monotonic()
    r_fail = plugin.dispatch(CARD, {"action": "read", "room": "999"})
    elapsed = _time.monotonic() - t0
    assert elapsed < 0.6
    assert r_fail["state"] == "error"
    assert "boom" in r_fail.get("error", "")
    plugin.shutdown()


def test_bili_auth_reply_nonzero_and_huya_meta_json_title(monkeypatch):
    # Bilibili _OP_AUTH_REPLY with code != 0 marks session error
    bad_auth = pack_bili_frame(8, b'{"code":-400}', protover=1)

    class AuthRejectWS:
        def __init__(self, *_a):
            self._queue = [(0x2, bad_auth)]

        def connect(self):
            pass

        def send_binary(self, _p):
            pass

        def recv(self):
            return self._queue.pop(0) if self._queue else None

        def close(self):
            pass

    plugin = LivechatPlugin(
        {},
        _FakeExecutor(),
        ws_factory=AuthRejectWS,
        meta_fetcher=lambda rid: {
            "real_room_id": int(rid),
            "title": "AuthTest",
            "uid": 0,
            "buvid3": "b3",
            "token": "tk",
            "ws_urls": ["wss://example.invalid/sub"],
        },
    )
    res = plugin.dispatch(CARD, {"action": "read", "room": "123"})
    assert res["state"] == "error" and "code=-400" in res.get("error", "")
    plugin.shutdown()

    # Huya meta unescapes JSON title and raises on HTTP errors
    class FakeHuyaResp:
        def __init__(self, text, status=200):
            self.text = text
            self.status_code = status

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    monkeypatch.setattr(
        lcp.requests,
        "get",
        lambda *_a, **_kw: FakeHuyaResp('<script>{"lPresenterUid":555,"sIntroduction":"测试\\"标题\\"\\u0021"}</script>'),
    )
    hmeta = lcp.fetch_huya_room_meta("555")
    assert hmeta == {"uid": "555", "title": '测试"标题"!'}
