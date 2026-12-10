"""
tests/test_asr_speaker_hook.py — ASR 与声纹的集成点。

Four properties, each of which is a way the integration could silently be wrong:

* **pre-roll is stripped before embedding, but not before transcription.**
  `vad_pre_roll_ms` defaults to 500, and a 1.5 s segment with 500 ms of leading
  silence is a third contaminated. If this breaks, tuning an *ASR* parameter
  changes *speaker* accuracy and nobody will think to look there.
* **identify runs before the KWS gate.** `trigger_mode` defaults to `asr_kws`,
  where an utterance without the wake word never publishes. Hanging identify off
  the publish path only would mean the visit log holds nothing but people who
  said the wake word — i.e. "who was in the room" would be empty.
* **the embedding is concurrent with transcription, and bounded.** A plain
  `join()` would turn a path that cannot currently fail into one that can: one
  stuck `compute()` and ASR publishes nothing, ever.
* **no handle, or a broken one, costs nothing.** The transcript must survive
  speaker recognition being disabled, still loading, or raising.

The ASR node is built with stubbed ROS (vision_stubs) and a fake adapter; nothing
here loads a model or starts a VAD process.

Run: python -m pytest perception/tests -q
"""

from __future__ import annotations

import threading
import time

import pytest

from vision_stubs import PERCEPTION_ROOT  # noqa: F401  (ROS stubs + sys.path)

import plugins.asr as asr_module  # noqa: E402


class FakeSpeaker:
    """Records what it was handed, so the test can assert on the PCM itself."""

    def __init__(self, fields=None, delay=0.0, raises=False):
        self.seen: list[bytes] = []
        self.sources: list[str] = []
        self._fields = fields if fields is not None else {"speaker_id": "p-1"}
        self._delay = delay
        self._raises = raises
        self.calls = 0

    def identify_pcm(self, pcm, sample_rate=16000, source=""):
        self.calls += 1
        self.seen.append(bytes(pcm))
        self.sources.append(source)
        if self._delay:
            time.sleep(self._delay)
        if self._raises:
            raise RuntimeError("boom")
        return dict(self._fields)


def make_node(speaker=None) -> asr_module._ASRNode:
    return asr_module._ASRNode(
        "/mic/audio", adapter=None, language="zh-CN", kws_cfg={},
        node_suffix="t", speaker=speaker,
    )


def pcm(n_samples: int, value: int = 1000) -> bytes:
    import struct
    return struct.pack(f"<{n_samples}h", *([value] * n_samples))


# ── pre-roll ─────────────────────────────────────────────────────────────────

def test_pre_roll_is_stripped_before_embedding():
    speaker = FakeSpeaker()
    node = make_node(speaker)
    utterance = pcm(16000)                      # 1 s
    pre_roll_bytes = 2 * 8000                   # 前 0.5 s 是 pre-roll
    node._collect_identity(node._start_identify(utterance, pre_roll_bytes))
    assert speaker.seen[0] == utterance[pre_roll_bytes:]
    assert len(speaker.seen[0]) == 2 * 8000


def test_zero_pre_roll_passes_the_whole_buffer():
    speaker = FakeSpeaker()
    node = make_node(speaker)
    utterance = pcm(16000)
    node._collect_identity(node._start_identify(utterance, 0))
    assert speaker.seen[0] == utterance


def test_absurd_pre_roll_does_not_empty_the_buffer():
    """pre_roll >= 整段时不能剥成空的 —— 那会让声纹对一段静音求 embedding。"""
    speaker = FakeSpeaker()
    node = make_node(speaker)
    utterance = pcm(1000)
    node._collect_identity(node._start_identify(utterance, 999999))
    assert speaker.seen[0] == utterance


def test_source_topic_is_passed_through():
    """出现记录要知道是哪只麦克风听到的。"""
    speaker = FakeSpeaker()
    node = make_node(speaker)
    node._collect_identity(node._start_identify(pcm(16000), 0))
    assert speaker.sources == ["/mic/audio"]


# ── 并发与边界 ───────────────────────────────────────────────────────────────

def test_identify_runs_concurrently_with_the_caller():
    """_start_identify 必须立刻返回，不能自己把活干完。"""
    speaker = FakeSpeaker(delay=0.3)
    node = make_node(speaker)
    started = time.monotonic()
    handle = node._start_identify(pcm(16000), 0)
    assert time.monotonic() - started < 0.1, "开线程的那一步不该阻塞"
    fields = node._collect_identity(handle)
    assert fields == {"speaker_id": "p-1"}


def test_a_stuck_identify_does_not_block_publishing(monkeypatch):
    """裸 join 会把一条今天不可能失败的路径变成可能停摆的。"""
    monkeypatch.setattr(asr_module._ASRNode, "_IDENTIFY_TIMEOUT_S", 0.15)
    speaker = FakeSpeaker(delay=5.0)
    node = make_node(speaker)
    started = time.monotonic()
    fields = node._collect_identity(node._start_identify(pcm(16000), 0))
    elapsed = time.monotonic() - started
    assert fields == {}, "超时必须降级为「不带身份」，而不是等下去"
    assert elapsed < 1.0, f"等了 {elapsed:.2f}s，timeout 没生效"


def test_an_exception_in_the_thread_costs_only_the_identity():
    speaker = FakeSpeaker(raises=True)
    node = make_node(speaker)
    assert node._collect_identity(node._start_identify(pcm(16000), 0)) == {}


def test_no_speaker_handle_is_free():
    node = make_node(None)
    assert node._start_identify(pcm(16000), 0) is None
    assert node._collect_identity(None) == {}


def test_duplicate_duration_key_is_dropped():
    """payload 里已经有 audio_duration_ms，两个 key 表达同一件事只会让 LLM 困惑。"""
    speaker = FakeSpeaker(fields={"speaker_id": "p-1", "speech_duration_s": 2.4})
    node = make_node(speaker)
    fields = node._collect_identity(node._start_identify(pcm(16000), 0))
    assert "speech_duration_s" not in fields
    assert fields["speaker_id"] == "p-1"


def test_empty_fields_merge_to_nothing():
    """声纹说不出身份时，payload 不该多出任何 key。"""
    speaker = FakeSpeaker(fields={})
    node = make_node(speaker)
    assert node._collect_identity(node._start_identify(pcm(16000), 0)) == {}


def test_identify_thread_is_a_daemon():
    """卡住的那个线程不能让进程退不出去。"""
    speaker = FakeSpeaker(delay=0.2)
    node = make_node(speaker)
    thread, _box = node._start_identify(pcm(16000), 0)
    assert isinstance(thread, threading.Thread)
    assert thread.daemon is True
    thread.join(timeout=2.0)


# ── VAD worker 的契约 ────────────────────────────────────────────────────────

def test_worker_tuple_without_pre_roll_still_parses():
    """旧三元组（热拷贝的文件、滚动重启）要降级成「不知道 pre-roll」，不能抛。

    消费侧是 `int(item[3]) if len(item) > 3 else 0`；这里把两种形状都走一遍，
    确认取值逻辑本身不依赖长度。
    """
    for item in [(b"\x00\x01", 1.0, 2.0), (b"\x00\x01", 1.0, 2.0, 64)]:
        utterance, start_ts, end_ts = item[:3]
        pre_roll = int(item[3]) if len(item) > 3 else 0
        assert utterance == b"\x00\x01"
        assert (start_ts, end_ts) == (1.0, 2.0)
        assert pre_roll in (0, 64)


def test_identify_is_called_before_the_kws_gate_in_source():
    """源码顺序的守卫：identify 必须在 asr_kws 的 continue 之前。

    不是风格问题。trigger_mode 默认 asr_kws，没有唤醒词的句子永不 publish；
    identify 若排在门之后，出现记录里就只剩说过唤醒词的人，而「谁在房间里待过」
    正是要对齐 face 的那个核心能力。
    """
    source = (PERCEPTION_ROOT / "plugins" / "asr.py").read_text()
    start_at = source.index("_start_identify(utterance")
    collect_at = source.index("_collect_identity(_identity)")
    gate_at = source.index("if matched:")
    assert start_at < collect_at < gate_at, (
        "identify 跑到 KWS 门后面去了 —— 未触发的话语将不再被记录"
    )


# ── 未触发的话语 → 独立 topic ────────────────────────────────────────────────

def test_background_payload_routes_to_the_background():
    """`priority: 0` 和 `log_type: true` 两个都必需，缺一个就静默丢数据。

    priority 决定它进后台而不是打断主 agent（collector._extract_priority 里 JSON
    的 priority 优先于按 source 匹配）。log_type 决定 bg 管道对它追加而不是 1 秒
    内替换、只渲染最后一条 —— 没有它这条 topic 能发出去、看起来工作，而一场
    30 秒的旁人对话到 subagent 面前只剩最后半句。
    """
    import json as _json
    node = make_node(None)
    node._publish_background("明天的会改到三点", 100.0, 102.0, pcm(32000),
                            {"speaker_id": "p-3", "speaker_name": "小王"})
    published = node._background_pub.messages
    assert len(published) == 1
    payload = _json.loads(published[0])
    assert payload["priority"] == 0
    assert payload["log_type"] is True
    assert payload["background"] is True
    assert payload["text"] == "明天的会改到三点"
    assert payload["speaker_name"] == "小王"


def test_background_goes_to_its_own_topic():
    """独立 topic，不是同一条带 priority 0 —— 否则两种话在 ring buffer、
    raw_input_info 和画布上混在一起，而且共用一个节流桶。"""
    node = make_node(None)
    assert node._background_topic == "/mic/audio/asr_background"
    assert node._background_topic != node._output_topic


def test_background_without_an_identity_still_publishes():
    import json as _json
    node = make_node(None)
    node._publish_background("随便说的", 1.0, 2.0, pcm(16000), {})
    payload = _json.loads(node._background_pub.messages[0])
    assert "speaker_id" not in payload
    assert payload["text"] == "随便说的"


def test_background_publish_never_raises():
    """这条路径是附带收益，不能让它影响 ASR 的主输出。"""
    node = make_node(None)

    def boom(_msg):
        raise RuntimeError("publisher gone")

    node._background_pub.publish = boom
    node._publish_background("x", 1.0, 2.0, b"\x00\x01", {})      # 不抛即通过


def test_status_reports_both_output_topics():
    node = make_node(None)
    outs = [entry["topic"] for entry in node._status_dict()["topic_out"]]
    assert node._output_topic in outs
    assert node._background_topic in outs


def test_background_is_published_from_the_unmatched_branch():
    """源码守卫：未匹配唤醒词的分支必须在 continue 之前发出去。

    这是一行挪动就能静默破坏的 —— 挪到 continue 之后就永远不执行，而测试和日志
    都不会有任何异样。
    """
    source = (PERCEPTION_ROOT / "plugins" / "asr.py").read_text()
    # 未匹配、也不在追问窗口里的那个分支
    branch = source[source.index("elif followup_ok:"):]
    branch = branch[branch.index("else:"):]
    branch = branch[:branch.index("_kws_was_triggered")]
    assert "_publish_background" in branch
    assert branch.index("_publish_background") < branch.index("continue")


# ── publish_background 开关 ───────────────────────────────────────────────────

def make_node_with(publish_background: bool) -> asr_module._ASRNode:
    return asr_module._ASRNode(
        "/mic/audio", adapter=None, language="zh-CN", kws_cfg={},
        node_suffix="t", speaker=None, publish_background=publish_background,
    )


def test_publish_background_defaults_on():
    """默认开。关着而操作员想要，表现为「连好线什么都看不到且不知道为什么」。"""
    schema = asr_module.TOOLS[0]["configSchema"]["properties"]
    assert schema["publish_background"]["default"] is True
    assert make_node_with(True)._publish_background_enabled is True


def test_disabling_it_restores_the_old_behaviour():
    """关掉就是以前的行为：未触发的句子直接丢弃，一个字都不发。"""
    node = make_node_with(False)
    node._publish_background("随便说的", 1.0, 2.0, pcm(16000), {})
    assert node._background_pub.messages == []


def test_the_publisher_exists_even_when_disabled():
    """publisher 总是建出来，否则改配置得重启节点才生效。"""
    node = make_node_with(False)
    assert node._background_pub is not None
    assert node._background_topic == "/mic/audio/asr_background"


def test_the_flag_can_be_flipped_live():
    node = make_node_with(False)
    node._publish_background("第一句", 1.0, 2.0, pcm(16000), {})
    node._publish_background_enabled = True          # 模拟 config 下发
    node._publish_background("第二句", 3.0, 4.0, pcm(16000), {})
    import json as _json
    assert len(node._background_pub.messages) == 1
    assert _json.loads(node._background_pub.messages[0])["text"] == "第二句"


def test_config_applies_the_flag_to_running_nodes():
    """_sync_node_cfg 必须带上这个字段，否则 config 看着生效其实没下发到节点。"""
    source = (PERCEPTION_ROOT / "plugins" / "asr.py").read_text()
    assert "node._publish_background_enabled = self._publish_background_enabled" in source
    assert "if 'publish_background' in cfg:" in source


# ── 两条输出 topic 必须都解析得出来 ─────────────────────────────────────────

def test_info_resolves_both_output_topics():
    """卡片按静态声明画两个输出口，info 只报一个的话第二个永远「未解析」。

    这正是发生过的事：加第二条输出时只改了 `_status_dict`，而 `info` 手抄了四份
    自己的 topic_out，一份都没改。
    """
    outs = asr_module._asr_topics_out("/mic/audio")
    assert [t["topic"] for t in outs] == ["/mic/audio/asr", "/mic/audio/asr_background"]
    assert all(t["format"] == "data/json" for t in outs)


def test_the_two_ports_are_distinguishable():
    """两个 desc 都空的话，画布上两个口只剩一个 `data/json`，看不出哪个是哪个。"""
    outs = asr_module._asr_topics_out("/mic/audio")
    descs = [t["desc"] for t in outs]
    assert all(descs), "desc 不能为空 —— 端口上显示的就是它"
    assert len(set(descs)) == 2, "两个口的说明必须不一样"
    static = [t["desc"] for t in asr_module.TOOLS[0]["topic_out"]]
    assert len(set(static)) == 2, "静态声明同理（未解析时显示的是它）"


def test_disabled_background_is_said_on_the_port():
    """关掉之后端口还在（静态声明画的），所以要在上面说清楚它现在不发。"""
    outs = asr_module._asr_topics_out("/mic/audio", publish_background=False)
    assert len(outs) == 2
    assert "已关" in outs[1]["desc"]
    assert "已关" not in outs[0]["desc"]


def test_no_input_topic_resolves_to_nothing():
    assert asr_module._asr_topics_out("") == []


def test_every_info_branch_uses_the_shared_builder():
    """五份手抄是这个 bug 的成因；守住只有一份。"""
    source = (PERCEPTION_ROOT / "plugins" / "asr.py").read_text()
    body = source[source.index("def dispatch(self, name: str"):]
    body = body[:body.index("elif action == \"start\"")]
    assert '"format": "data/json"' not in body, (
        "info 里又出现了手搓的 topic_out —— 走 _asr_topics_out()"
    )
    assert body.count("_asr_topics_out(") >= 3


def test_status_dict_agrees_with_info():
    node = make_node(None)
    assert node._status_dict()["topic_out"] == asr_module._asr_topics_out("/mic/audio")


# ── 冷启动：加载中也必须报出 topic ───────────────────────────────────────────

class _StubExecutor:
    def add_node(self, node): pass
    def remove_node(self, node): pass


def make_plugin(**cfg) -> asr_module.ASRPlugin:
    """A plugin that never builds an adapter — only the info paths are exercised."""
    plugin = asr_module.ASRPlugin.__new__(asr_module.ASRPlugin)
    plugin._asr_model = "sensevoice-small"
    plugin._device = "cpu"
    plugin._plugin_cfg = {}
    plugin._loading = False
    plugin._load_error = None
    plugin._load_status = ""
    plugin._load_target = ("sensevoice-small", "cpu")
    plugin._pending_starts = {}
    plugin._adapter = None
    plugin._language = "zh-CN"
    plugin._speaker = None
    plugin._publish_background_enabled = True
    plugin._vad_backend = "sherpa_onnx"
    plugin._vad_threshold = 0.5
    plugin._vad_silence_ms = 400
    plugin._vad_pre_roll_ms = 500
    plugin._kws_cfg = {"trigger_mode": "vad"}
    plugin._save_vad_segments = False
    plugin._max_saved_segments = 1000
    plugin._nodes = {}
    plugin._nodes_lock = threading.RLock()
    plugin._executor = _StubExecutor()
    for key, value in cfg.items():
        setattr(plugin, key, value)
    return plugin


def test_a_loading_card_still_reports_its_topics():
    """冷启动时整个项目会被回滚，而第二次启动就好了 —— 最像偶发的那种 bug。

    start-project 按依赖顺序解析每条连线，用的是**上游卡片 info() 报出的 topic**。
    模型没加载过时 ASR 的 info 走提前返回，里面一条 topic 都没有，于是
    `asr → decision_core` 报「连线缺少 topic」并回滚整个项目。模型热了之后走正常
    分支，就好了。

    输出 topic 完全由 input_topic 推导，而那是调用方刚传进来的 —— 加载中的卡片
    很清楚自己将要发到哪里。
    """
    plugin = make_plugin(_loading=True)
    info = plugin.dispatch("asr", {"action": "info", "instance_id": "card-x",
                                   "input_topic": "/mic/audio"})
    assert info["state"] == "loading"
    assert [t["topic"] for t in info["topic_out"]] == [
        "/mic/audio/asr", "/mic/audio/asr_background"]
    assert [t["topic"] for t in info["topic_in"]] == ["/mic/audio", ""]


def test_a_card_with_a_deferred_start_also_reports_topics():
    plugin = make_plugin(_pending_starts={"card-x": {"input_topic": "/mic/audio"}})
    info = plugin.dispatch("asr", {"action": "info", "instance_id": "card-x",
                                   "input_topic": "/mic/audio"})
    assert info["state"] == "loading"
    assert len(info["topic_out"]) == 2


def test_a_failed_load_reports_topics_too():
    """加载失败的卡片要失败在它自己身上，而不是把连线也拖下水。"""
    plugin = make_plugin(_load_error="weights are corrupt")
    info = plugin.dispatch("asr", {"action": "info", "instance_id": "card-x",
                                   "input_topic": "/mic/audio"})
    assert info["state"] == "error"
    assert len(info["topic_out"]) == 2


def test_loading_without_an_input_topic_reports_none():
    """没给 input_topic 就推不出输出 topic —— 不能瞎编一个。"""
    plugin = make_plugin(_loading=True)
    info = plugin.dispatch("asr", {"action": "info"})
    assert info["topic_out"] == []
    assert [t["format"] for t in info["topic_in"]] == [
        "audio/pcm-16k", "sensor/sound-direction"]


def test_every_info_return_carries_topic_out():
    """守住：info 的每一个 return 都要带 topic_out。

    这个 bug 的形状就是「某一条返回路径忘了带」，而它只在冷启动时出现。
    """
    source = (PERCEPTION_ROOT / "plugins" / "asr.py").read_text()
    body = source[source.index('if action == "info":'):]
    body = body[:body.index('elif action == "start"')]
    returns = body.count("return {")
    topic_out_count = body.count('"topic_out"')
    assert returns == topic_out_count, (
        f"info 有 {returns} 个 return，但只有 {topic_out_count} 个带 topic_out"
    )


# ── 追问免唤醒窗口 ───────────────────────────────────────────────────────────

def test_followup_window_is_off_by_default_and_clamped():
    assert asr_module._followup_window_s({}) == 0.0
    assert asr_module._followup_window_s({'asr_kws_followup_s': 8}) == 8.0
    assert asr_module._followup_window_s({'asr_kws_followup_s': 9999}) == 60.0
    assert asr_module._followup_window_s({'asr_kws_followup_s': -5}) == 0.0
    # 坏值按关闭处理，不能把旁人说的话全当成对机器人说的
    assert asr_module._followup_window_s({'asr_kws_followup_s': 'abc'}) == 0.0


def _verdict(start, *, wake_at=100.0, window_s=8.0, wake_speaker='p-1', speaker='p-1',
             during=False, last_end=0.0):
    return asr_module._followup_verdict(
        start=start, end=start + 1.5, wake_at=wake_at, window_s=window_s,
        wake_speaker=wake_speaker, speaker=speaker,
        robot_spoke_during=during, robot_last_end=last_end)


def test_window_counts_from_the_end_of_the_robots_answer():
    # 唤醒 100 s；机器人 102–110 s 在回答；窗口 8 s → 到 118 s
    assert _verdict(115.0, last_end=110.0) == (True, 'followup')
    assert _verdict(119.0, last_end=110.0) == (False, 'expired')
    # 没听到机器人说话：从唤醒那句算
    assert _verdict(107.0) == (True, 'followup')
    assert _verdict(109.0) == (False, 'expired')


def test_a_followup_does_not_extend_the_window():
    """U1 12-09：每 3–5 s 一句闲聊，每句都顺延，窗口开了 6 分半。"""
    accepted = [t for t in range(101, 500, 4) if _verdict(float(t))[0]]
    assert accepted and max(accepted) <= 108


def test_the_robots_own_voice_is_not_a_followup():
    """U1 12-09：自己播的「刘简恺，您好」回声被转成「刘建凯，你好」又回了一句。"""
    assert _verdict(103.0, during=True) == (False, 'robot_speaking')


def test_only_the_person_who_woke_it_may_follow_up():
    assert _verdict(103.0, speaker='p-2') == (False, 'other_speaker')
    assert _verdict(103.0, speaker='p-1') == (True, 'followup')
    # U1 12-10：短句多半认不出人，认不出就收，只挡认得出的旁人
    assert _verdict(103.0, speaker=None) == (True, 'followup')
    # 唤醒那句没认出人：这条管不了，靠其它几条
    assert _verdict(103.0, wake_speaker=None, speaker=None) == (True, 'followup')


def test_one_wake_word_covers_at_most_two_minutes():
    assert asr_module.FOLLOWUP_MAX_TOTAL_S == 120.0
    limit = asr_module.FOLLOWUP_MAX_TOTAL_S
    assert _verdict(100.0 + limit + 1, last_end=100.0 + limit) == (False, 'total_limit')


def test_off_or_never_woken_accepts_nothing():
    assert _verdict(101.0, window_s=0) == (False, 'off')
    assert _verdict(101.0, wake_at=0.0) == (False, 'off')


def test_playback_clock_spans():
    from plugins import playback_clock as clock
    clock.reset()
    clock.mark(10.0, 10.1)
    clock.mark(10.1, 12.0)            # 连续帧并成一段
    clock.mark(20.0, 21.0)
    assert clock.overlaps(11.0, 11.5)
    assert not clock.overlaps(14.0, 15.0)
    assert clock.last_end_before(15.0) == 12.0
    assert clock.last_end_before(25.0) == 21.0
    assert clock.last_end_before(5.0) == 0.0
    clock.reset()


def test_followups_are_published_as_addressed_not_dropped():
    source = (PERCEPTION_ROOT / "plugins" / "asr.py").read_text()
    branch = source[source.index("elif followup_ok:"):]
    branch = branch[:branch.index("else:")]
    assert '"followup": True' in branch
    assert "continue" not in branch          # 追问要走下面的 publish，不能被丢掉
    assert "wake_at =" not in branch         # 追问不顺延窗口
