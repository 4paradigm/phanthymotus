"""
collector.py — 双队列事件收集器。

架构：
  - P>0 事件（ASR/message/channel）→ 立即送 main agent，或 busy 时按模式处理：
    - steer: 推入 steering_queue，agent loop 在 tool batch 间消费；同时置位
      reconsider_event，叫醒可能正卡住的 LLM 请求/barrier 等待（不结束 turn）
    - interrupt: 触发 cancel_event，中止当前 turn
    - followup: 暂存 _priority_pending，等 turn 结束后 drain
    - judge: 先过规则层，规则定不了的交给小模型四选一（interrupt/steer/queue/ignore），
      再按结论走上面已有的路（见 steer_judge.py 和下面「忙时判定」一节）
    - 带 `dialogue: true` 的语音（ASR 唤醒后连续对话）**在任何模式下**都走 judge
  - P=0 事件（sensor/scheduler 等）→ 独立节奏送 bg subagent，main agent 永远不看到
  - Ring buffer 保留所有事件（供 raw_input_info 按需查询）
  - 语音 barge-in 检测：ASR 事件 audio_duration_ms < 阈值时视为 backchannel 丢弃（唤醒词、停止词豁免）
"""

import asyncio
import datetime
import json as _json
import time
from collections import deque

import config
import event_bus
import steer_judge
import av_dialogue

_voice_router = av_dialogue.VoiceRouter()


# ── P>0 管道 ─────────────────────────────────────────────────────────────────
_priority_pending: deque = deque()   # P>0 事件（followup 模式：busy 时暂存）
_output: asyncio.Queue = asyncio.Queue(maxsize=64)  # main agent 消费端
_steering_queue: asyncio.Queue = asyncio.Queue(maxsize=32)  # steer 模式：busy 时推入

# ── P=0 管道 ─────────────────────────────────────────────────────────────────
_bg_buffer: deque = deque()          # P=0 事件（按节奏送 bg subagent）
_bg_last_accepted: dict[str, float] = {}  # per-source throttle for bg
_BG_THROTTLE_INTERVAL = 1.0

# 「仪表型」与「日志型」P=0 事件的区别，以及为什么必须区分。
#
# 这条管道原本只服务仪表读数：SOC、温度、电压、IMU。对它们「最新值取代旧值」是
# 正确的 —— 一秒内来两条电量，你只想要后一条。所以 _bg_buffer_add 在节流窗口内
# **替换**同 source 的最后一条，而 _format_bg_batch 只渲染 evs[-1]。
#
# 对话不是仪表读数，是日志。每一条都带独立的信息，丢掉一条就永久丢掉了。把
# KWS 未触发的话语送进这条管道时，两个机制叠在一起的效果是：间隔小于 1 秒的第二
# 句话覆盖掉第一句，而就算攒下了 N 条，送到 subagent 面前的也只有最后一条 ——
# 一场 30 秒的旁人对话到它那里是最后半句话。
#
# 判定靠事件自己声明 `log_type: true`，而不是猜 source 名字：发事件的那一侧知道
# 自己是读数还是话语，而 source 字符串是 topic 路径，拼不出这个语义。
_LOG_TYPE_FLAG = 'log_type'
# 日志型 source 在一个批次里最多渲染多少条。上界是防一场长对话把 bg subagent 的
# context 吃光；超出时**说出来**丢了多少，而不是静默截断 —— 静默截断读起来就像
# 「这段时间只说了这么多」。
_BG_LOG_TYPE_MAX_PER_SOURCE = 12


def _is_log_type(ev: dict) -> bool:
    """这条事件是日志（每条都要保留）还是仪表读数（只要最新值）？"""
    payload = ev.get('payload')
    if isinstance(payload, dict) and payload.get(_LOG_TYPE_FLAG):
        return True
    text = ev.get('text', '')
    if text and text.startswith('{'):
        try:
            return bool(_json.loads(text).get(_LOG_TYPE_FLAG))
        except (ValueError, TypeError):
            return False
    return False

# ── 共享状态 ──────────────────────────────────────────────────────────────────
_busy: bool = False
_cancel_event: asyncio.Event | None = None
# 比 _cancel_event 窄：steer 模式下高优先级事件到达时置位，只打断"正在飞的 LLM
# 请求"或"还没发出去、卡在排队里的 tool_call"，不像 _cancel_event 那样让整个 turn
# 作废（见 event/llm.py 的 RoundReconsider）。
_reconsider_event: asyncio.Event | None = None
_current_turn_priority: int = 0
_source_ring: dict[str, deque] = {}  # per-source ring buffer（所有事件）

# 优先级判定规则
_PRIORITY_SOURCES = {'asr', 'message', 'channel', 'subagent', 'acp', 'scheduler'}

# 打断模式：steer(默认) | interrupt | followup | judge
_INTERRUPT_MODES = ('steer', 'interrupt', 'followup', 'judge')
_interrupt_mode: str = "steer"
# barge-in 阈值（ms），ASR 事件 duration_ms 低于此值时视为 backchannel 丢弃
_barge_in_threshold_ms: int = 500


def _completion_is_silent(data: dict) -> bool:
    """这条 action_complete 要不要唤醒 LLM。

    首选驱动在 `x-completion` 里申报的 `silent_completion`（由 /api/acp/complete 与
    SSE 两条路写进事件的 `silent` 字段）。

    `speak-` / `tts-` 前缀是**遗留兜底**，保留给仓库外的驱动：原先判断「是不是回执」
    全靠 action_id 拼写成什么样，一个把 id 叫 `music-…` 的播放卡于是每放完一首歌就
    唤醒一个 turn。申报比拼写可靠，但删掉前缀会让没升级的驱动突然开始刷 turn。
    """
    if data.get('silent'):
        return True
    aid = data.get('action_id', '') or ''
    return aid.startswith('speak-') or aid.startswith('tts-')


def _extract_priority(ev: dict) -> int:
    """从事件中解析 priority。JSON text 中的 priority 字段优先，否则按 source 匹配。"""
    text = ev.get('text', '')
    if text and text.startswith('{'):
        try:
            data = _json.loads(text)
            p = data.get('priority')
            if p is not None:
                return int(p)
            # ACP: action_complete 事件 — 播放类的「播完了」是回执，不是新消息
            if data.get('type') == 'action_complete':
                if _completion_is_silent(data):
                    return 0  # don't steer into LLM — just a playback ack
                return 1
        except (ValueError, TypeError):
            pass
    # ACP: payload 中的 action_complete 也处理
    payload = ev.get('payload', {})
    if isinstance(payload, dict):
        if payload.get('type') == 'action_complete':
            if _completion_is_silent(payload):
                return 0
            return 1
        # Subagent 完成事件：继承 subagent 的 priority（反转映射回 event priority）
        sub_p = payload.get('priority')
        if sub_p is not None:
            return max(1, 3 - int(sub_p))  # sub P=0(紧急) → event P=3, sub P=2 → event P=1
    source = ev.get('source', '').lower()
    for key in _PRIORITY_SOURCES:
        if key in source:
            return 1
    return 0


def _extract_perf_timestamps(ev: dict):
    """从 ASR 事件 JSON 中提取性能 span 数据。"""
    text = ev.get('text', '')
    if not text or not text.startswith('{'):
        return
    try:
        data = _json.loads(text)
    except (ValueError, TypeError):
        return
    if 'spans' in data:
        ev['_perf_spans'] = data['spans']
        return
    spans = []
    audio_start = data.get('audio_start_ts')
    audio_end = data.get('audio_end_ts')
    asr_complete = data.get('asr_complete_ts')
    if audio_start and audio_start > 1e9 and audio_end and audio_end > 1e9:
        spans.append({'span': 'vad_collect', 'start_ts': audio_start, 'end_ts': audio_end,
                      'meta': {'audio_ms': data.get('audio_duration_ms')}})
    if audio_end and audio_end > 1e9 and asr_complete and asr_complete > 1e9:
        spans.append({'span': 'asr_inference', 'start_ts': audio_end, 'end_ts': asr_complete,
                      'meta': {'text_length': data.get('text_length')}})
    if spans:
        ev['_perf_spans'] = spans


def _asr_fields(ev: dict) -> dict:
    """ASR 事件的 JSON 字段，不管它从哪条路进来。

    DDS 路（topic_subscriber）把整段 JSON 放在 `text` 里、`payload` 是空 dict；MCP
    SSE 路把它解析好放在 `payload` 里，偶尔还是没解析的 JSON 字符串。只读其中一处
    的代码会在另一条路上静默失效 —— barge-in 阈值就是这样：它只读 `payload`，而 ASR
    走的是 DDS，于是这个阈值从来没有生效过。两处都读，`payload` 优先。
    """
    data: dict = {}
    text = ev.get('text', '')
    if isinstance(text, str) and text.startswith('{'):
        try:
            parsed = _json.loads(text)
            if isinstance(parsed, dict):
                data.update(parsed)
        except (ValueError, TypeError):
            pass
    payload = ev.get('payload')
    if isinstance(payload, str) and payload.startswith('{'):
        try:
            payload = _json.loads(payload)
        except (ValueError, TypeError):
            payload = None
    if isinstance(payload, dict):
        data.update(payload)
    return data


def _asr_duration_ms(fields: dict) -> float:
    """语音时长。ASR 发的字段叫 `audio_duration_ms`；`duration_ms` 是这里以前读的
    名字，留着兼容别的发送方。"""
    for key in ('audio_duration_ms', 'duration_ms'):
        value = fields.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 0.0


def _event_facts(ev: dict) -> 'steer_judge.Facts':
    """把一条事件翻成规则层要的事实（见 steer_judge.Facts）。"""
    source = ev.get('source', '') or ''
    fields = _asr_fields(ev)
    is_asr = 'asr' in source.lower() or av_dialogue.enabled(source, fields)
    text = fields.get('text') if isinstance(fields.get('text'), str) else ''
    if not text and isinstance(ev.get('text'), str) and not ev['text'].startswith('{'):
        text = ev['text']
    speaker = _asr_speaker_key(fields) if is_asr else ''
    session_id = fields.get('session_id') or None
    duplicate = False
    if is_asr and text and _pending_has_same_asr_text(*_asr_dedup_key(ev)):
        duplicate = True
    elif 'scheduler:' in source.lower():
        duplicate = any(item.get('source', '') == source
                        for item in list(_steering_queue._queue))
    return steer_judge.Facts(
        source=source,
        text=text,
        is_asr=is_asr,
        dialogue=bool(fields.get('dialogue')),
        kws_triggered=bool(fields.get('kws_triggered')),
        wake_only=bool(fields.get('wake_only')),
        robot_speaking=bool(fields.get('robot_speaking')),
        duration_ms=_asr_duration_ms(fields),
        session_id=session_id,
        session_opened_by=fields.get('session_opened_by') or None,
        speaker=speaker,
        bot_channel=has_bot_channel_event([ev]),
        duplicate=duplicate,
    )


def _asr_speaker_key(fields: dict) -> str:
    """提取 ASR 发言人标识：优先声纹/姓名，其次连续对话中的临时视觉轨迹。"""
    for key in ('speaker_name', 'speaker_id'):
        if fields.get(key):
            return str(fields[key])
    if fields.get('session_id'):
        track = av_dialogue.track_of(fields)
        if track:
            return '临时轨迹-' + track
    return ''


def _extract_asr_text_field(ev: dict) -> str:
    """从 ASR 事件中提取纯文本（用于去重比较）。"""
    fields = _asr_fields(ev)
    if isinstance(fields.get('text'), str):
        return fields['text']
    text = ev.get('text', '')
    return text if isinstance(text, str) else ''


# 活动流里要显示的字段。speaker_similarity / coherence / 各种 ts 不在内：它们是
# 质量与排查信息，一行日志放不下，而 payload 原样在 raw_input_info 里查得到。
_ASR_BACKGROUND_SHOWN_FIELDS = (
    'speaker_name', 'speaker_id', 'lang', 'emotion', 'audio_event',
)


def _asr_background_entry(ev: dict) -> dict | None:
    """这条 P=0 事件是不是「旁边听到的话」—— 是就返回活动流要显示的内容。

    判断同时看 payload 里的 `background` 标记和 source 里的 `asr_background`，
    因为这两个来源在实现上是独立的：标记由 perception 写进 JSON，topic 名由画布
    的连线决定。只认其中一个，就会在另一端改动时静默停止显示 —— 而「活动流里少
    了一类东西」是没人会收到报告的那种故障。
    """
    source = ev.get('source', '')
    text = ev.get('text', '')
    data: dict = {}
    if isinstance(text, str) and text.startswith('{'):
        try:
            data = _json.loads(text)
        except (ValueError, TypeError):
            data = {}
    if not isinstance(data, dict):
        data = {}
    if not data.get('background') and 'asr_background' not in source.lower():
        return None
    spoken = data.get('text') if data else None
    if not spoken and isinstance(text, str) and not text.startswith('{'):
        spoken = text
    if not (spoken or '').strip():
        return None
    entry = {'text': spoken, 'source': source}
    for key in _ASR_BACKGROUND_SHOWN_FIELDS:
        value = data.get(key)
        if value:
            entry[key] = value
    return entry


async def _push_asr_background(ev: dict) -> None:
    """把旁人说的那句话推到 /ws/motus。

    **只有 ASR 的背景事件进活动流，不是所有 P=0 事件。** P=0 里绝大多数是电量、
    温度、IMU 这类读数，它们每秒都在来；全推进去等于把活动流冲掉，而活动流的用处
    恰恰是「能一眼看完」。

    推送点在 `_bg_buffer_add` **之后、但不依赖它的任何判断**：bg subagent 可能被
    节流窗口合掉、或被 `_bg_buffer_has_substance` 判为没有内容而根本不 spawn，那
    句话就只在 DDS 上存在过。能看见机器人听到了什么，是这个功能的全部目的。

    永不抛：显示用的东西不能影响事件分流。
    """
    entry = _asr_background_entry(ev)
    if entry is None:
        return
    try:
        from api.motus_stream import push_event
        await push_event({'type': 'asr_background', 'payload': entry})
    except Exception as error:  # noqa: BLE001 - 显示失败不影响处理
        print(f'[collector] push asr_background failed: {error}')


def _asr_dedup_key(ev: dict) -> tuple[str, str | None, str]:
    """生成 ASR 去重键 (文本, 会话 ID, 发言人/临时轨迹)，避免多人问同句被误去重。"""
    fields = _asr_fields(ev)
    text = _extract_asr_text_field(ev)
    session_id = fields.get('session_id') or None
    if not av_dialogue.enabled(ev.get("source"), fields):
        return text, None, ""
    return text, session_id, _asr_speaker_key(fields)


def _pending_has_same_asr_text(asr_text: str, session_id: str | None = None, speaker: str = '') -> bool:
    """检查 steering_queue 或 priority_pending 中是否已有同会话、同发言人的相同 ASR 文本。"""
    target = (asr_text, session_id, speaker)
    for item in list(_steering_queue._queue):
        if _asr_dedup_key(item) == target:
            return True
    for item in _priority_pending:
        if _asr_dedup_key(item) == target:
            return True
    return False


# ── 公开接口 ──────────────────────────────────────────────────────────────────

def set_busy(busy: bool):
    """由 agent loop 调用：标记当前是否正在执行 turn。"""
    global _busy, _turn_seq, _turn_steers
    _busy = busy
    if busy:
        # 新的一轮：改道计数清零；判定期间换了轮的结论靠 _turn_seq 认出来。
        _turn_seq += 1
        _turn_steers = 0
    if not busy:
        # turn 结束时立即排空所有 pending 队列，避免消息跨 turn 滞留
        _flush_all_pending()


def set_cancel_event(ev: asyncio.Event | None):
    """由 agent loop 调用：注册/清除当前 turn 的取消信号。"""
    global _cancel_event
    _cancel_event = ev


def set_reconsider_event(ev: asyncio.Event | None):
    """由 agent loop 调用：注册/清除当前 turn 的 reconsider 信号（见类型定义处注释）。"""
    global _reconsider_event
    _reconsider_event = ev


def set_turn_priority(priority: int):
    """由 agent loop 调用：设置当前 turn 的 priority。"""
    global _current_turn_priority
    _current_turn_priority = priority


def set_interrupt_mode(mode: str):
    """设置打断模式：steer | interrupt | followup | judge。"""
    global _interrupt_mode
    if mode in _INTERRUPT_MODES:
        _interrupt_mode = mode


def set_barge_in_threshold(ms: int):
    """设置 barge-in 阈值（毫秒）。"""
    global _barge_in_threshold_ms
    _barge_in_threshold_ms = max(0, ms)


def get_interrupt_mode() -> str:
    """返回当前打断模式。"""
    return _interrupt_mode


async def drain_steering() -> list[dict]:
    """非阻塞地 drain steering_queue 中的所有待处理消息。由 agent loop 在 tool batch 间调用。"""
    items = []
    while not _steering_queue.empty():
        try:
            ev = _steering_queue.get_nowait()
            rendered = _render_av_dialogue_event(ev)
            items.append(rendered)
        except asyncio.QueueEmpty:
            break
    return items


def has_steering() -> bool:
    """steering_queue 里有没有待处理的消息 —— 只看，不取走。

    steer 模式（默认）下 busy 时的 P>0 事件只入队、不 set cancel_event，所以主循环
    要靠这个函数知道"该回头看看了"。drain_steering() 会把消息取走，这里不能用。

    注意这**不是**打断信号。打断只走显式 interrupt（interrupt / followup 模式下的
    `_cancel_event`，或 interrupt 工具）；队列里有消息不等于有人要求机器人闭嘴。
    曾经有过一个基于本函数的隐式打断（finish barrier 的 barge_in），见
    `event/llm.py::_acp_barrier` 的 docstring —— 那条路已经拆掉。
    """
    return not _steering_queue.empty() or bool(_priority_pending)


def defer_priority(events: list[dict]) -> None:
    """Queue events for isolated follow-up turns after the current turn."""
    _priority_pending.extend(events)


async def next_trigger() -> dict:
    """阻塞等待下一批 P>0 事件（main agent 消费端）。"""
    # Fallback: 每次等待前再检查一次 pending 队列，防止遗漏
    _flush_all_pending()
    return await _output.get()


def get_source_detail(source: str, limit: int = 20) -> list[dict]:
    """获取指定 source 的原始事件详情（从 ring buffer）。"""
    ring = _source_ring.get(source)
    if not ring:
        return []
    return list(ring)[-limit:]


def get_available_sources() -> list[str]:
    """返回当前有数据的所有 source 名称列表。"""
    return list(_source_ring.keys())


def _channel_payloads(events: list[dict]) -> list[dict]:
    payloads = []
    for ev in events:
        if '/channel/request/' not in str(ev.get('source', '')):
            continue
        text = ev.get('text', '')
        if not isinstance(text, str) or not text.startswith('{'):
            continue
        try:
            payload = _json.loads(text)
            if isinstance(payload, dict):
                payloads.append(payload)
        except (ValueError, TypeError):
            continue
    return payloads


def _bot_channel_payloads(events: list[dict]) -> list[dict]:
    return [payload for payload in _channel_payloads(events)
            if payload.get('sender_type') in ('bot', 'app')]


def _human_channel_payloads(events: list[dict]) -> list[dict]:
    return [payload for payload in _channel_payloads(events)
            if payload.get('sender_type') not in ('bot', 'app')]


def has_viewer_only_channel_event(events: list[dict]) -> bool:
    """Return whether a batch has human Channel message(s) but none from an
    operator/owner-role user — i.e. every human sender here is read-only.

    ACL role has historically only ever been passed to the LLM as informational
    text (see channel/acl.py); nothing gated the tool set on it. This flag lets
    event/llm.py actually restrict a viewer-only turn the same way it already
    restricts untrusted-bot turns.
    """
    human_payloads = _human_channel_payloads(events)
    if not human_payloads:
        return False
    return not any(p.get('user_role') in ('operator', 'owner') for p in human_payloads)


def channel_message_ids(events: list[dict]) -> list[str]:
    """Return message IDs for every Channel payload (human + bot) in a batch."""
    return [payload['message_id'] for payload in _channel_payloads(events)
            if isinstance(payload.get('message_id'), str) and payload['message_id']]


def bot_channel_message_ids(events: list[dict]) -> list[str]:
    """Return bot/app message IDs from trusted Channel event payloads."""
    return [payload['message_id'] for payload in _bot_channel_payloads(events)
            if isinstance(payload.get('message_id'), str) and payload['message_id']]


def has_bot_channel_event(events: list[dict]) -> bool:
    """Return whether a batch contains a trusted Channel bot/app marker."""
    return bool(_bot_channel_payloads(events))


def _trusted_bot_channel_payloads(events: list[dict]) -> list[dict]:
    from channel.manager import manager as channel_manager
    return [payload for payload in _bot_channel_payloads(events)
            if channel_manager.is_trusted_bot_message(payload)]


def has_trusted_bot_channel_event(events: list[dict]) -> bool:
    return bool(_trusted_bot_channel_payloads(events))


def _bot_trust_class(events: list[dict]) -> int:
    if has_trusted_bot_channel_event(events):
        return 2
    return 1 if has_bot_channel_event(events) else 0


def _split_by_bot_trust(events: list[dict]) -> list[list[dict]]:
    """Keep trusted bots, other bots, and people in separate LLM turns."""
    batches = []
    for ev in events:
        key = ev.get('_chat_only_key') or _bot_trust_class([ev])
        previous = batches[-1][0] if batches else {}
        previous_key = previous.get('_chat_only_key') or _bot_trust_class([previous])
        if not batches or key != previous_key:
            batches.append([])
        batches[-1].append(ev)
    return batches


def _chat_history_blocks(batch: list[dict]) -> str:
    """Prepend each distinct (channel_id, chat_id)'s own recent recap (see
    channel/manager.py:get_chat_history) ahead of this batch's <event> blocks.

    The shared global turn history (event/llm.py:self._turns) doesn't separate
    by chat — this gives the model an explicit, scoped reminder of what this
    exact conversation said, so it's less likely to answer person A with
    context that only came from person B.
    """
    from channel.manager import manager as channel_manager
    seen = set()
    blocks = []
    for payload in _channel_payloads(batch):
        channel_id = payload.get('channel_id')
        chat_id = payload.get('chat_id')
        if not isinstance(channel_id, str) or not isinstance(chat_id, str):
            continue
        if not channel_id or not chat_id or (channel_id, chat_id) in seen:
            continue
        seen.add((channel_id, chat_id))
        history = channel_manager.get_chat_history(channel_id, chat_id)
        if not history:
            continue
        lines = []
        for entry in history:
            label = f' ({entry["user_label"]})' if entry.get('user_label') else ''
            lines.append(f'{entry.get("role", "user")}{label}: {entry.get("text", "")}')
        blocks.append(
            f'<chat_history channel="{channel_id}" chat_id="{chat_id}">\n'
            + '\n'.join(lines) + '\n</chat_history>'
        )
    return '\n'.join(blocks)


def _build_trigger(batch: list[dict], urgent: bool) -> dict:
    channel_ids = []
    for payload in _channel_payloads(batch):
        channel_id = payload.get('channel_id')
        if isinstance(channel_id, str) and channel_id and channel_id not in channel_ids:
            channel_ids.append(channel_id)
    bot_payloads = _bot_channel_payloads(batch)
    trusted_payloads = _trusted_bot_channel_payloads(batch)
    history_text = _chat_history_blocks(batch)
    formatted = _format_priority_batch(batch)
    trigger = {
        'source': 'collector',
        'text': f'{history_text}\n{formatted}' if history_text else formatted,
        'payload': {
            'event_count': len(batch),
            'sources': [e['source'] for e in batch],
            'channel_ids': channel_ids,
        },
        'ts': batch[-1]['ts'],
        '_perf_trigger_emit_ts': time.time(),
        '_urgent': urgent,
        '_av_turn': any(av_dialogue.enabled(e.get('source'), _asr_fields(e)) for e in batch),
        '_bot_channel_event': bool(bot_payloads),
        '_trusted_bot_channel_event': bool(bot_payloads) and len(trusted_payloads) == len(bot_payloads),
        '_viewer_channel_event': has_viewer_only_channel_event(batch),
        '_channel_message_ids': channel_message_ids(batch),
        '_bot_channel_message_ids': [p['message_id'] for p in bot_payloads
                                     if isinstance(p.get('message_id'), str) and p['message_id']],
    }
    if batch[0].get('_chat_only_key'):
        trigger['_chat_only_channel'] = batch[0]['_chat_only_key'][0]
    from channel.manager import manager as channel_manager
    for payload in trusted_payloads:
        channel_manager.consume_trusted_bot_message(payload.get('message_id', ''))
    for ev in reversed(batch):
        if '_perf_spans' in ev:
            trigger['_perf_spans'] = ev['_perf_spans']
            break
    return trigger


# ── 内部：P>0 管道 ────────────────────────────────────────────────────────────

def _flush_all_pending():
    """同步排空 _steering_queue 和 _priority_pending 到 _output。
    在 turn 结束时和 next_trigger 前调用，确保消息不跨 turn 滞留。"""
    # 先把 steering_queue 里的消息移到 _priority_pending
    while not _steering_queue.empty():
        try:
            _priority_pending.append(_steering_queue.get_nowait())
        except asyncio.QueueEmpty:
            break
    # 再把 _priority_pending 全部 emit 到 _output
    if _priority_pending:
        pending = list(_priority_pending)
        _priority_pending.clear()
        # 同步放入 _output（非 async，避免 fire-and-forget 丢失）
        for batch in _split_by_bot_trust(pending):
            try:
                _output.put_nowait(_build_trigger(batch, urgent=True))
            except asyncio.QueueFull:
                print('[collector] WARNING: _output queue full, pending messages dropped')


async def _emit_priority():
    """busy 结束后，立即 emit 暂存的 P>0 事件。"""
    if not _priority_pending:
        return
    batch = list(_priority_pending)
    _priority_pending.clear()
    await _emit_batch(batch, urgent=True)


async def _emit_batch(batch: list[dict], urgent: bool = False):
    """将 P>0 事件格式化并放入 output。"""
    for trusted_batch in _split_by_bot_trust(batch):
        await _output.put(_build_trigger(trusted_batch, urgent))


# 对 LLM 决策无意义的 perf/trace 字段（已独立存入 perf_spans 表）
_LLM_IRRELEVANT_KEYS = frozenset({
    'audio_start_ts', 'audio_end_ts', 'asr_complete_ts',
    'spans', 'priority', 'text_length',
})


def _slim_event_text(text: str) -> str:
    """剥离对 LLM 决策无意义的 perf/trace 字段，只保留语义信息。"""
    if not text or not text.startswith('{'):
        return text
    try:
        data = _json.loads(text)
    except (ValueError, TypeError):
        return text
    changed = False
    # 移除 perf trace 字段
    for key in _LLM_IRRELEVANT_KEYS:
        if key in data:
            del data[key]
            changed = True
    # ACP 完成事件：成功时 result 基本是回声（LLM 知道自己发出了什么），去掉；
    # **失败时留着** —— 见 `_slim_acp_result`。
    if data.get('type') == 'action_complete' and 'result' in data:
        slimmed = _slim_acp_result(data.get('status'), data['result'])
        if slimmed is None:
            del data['result']
        else:
            data['result'] = slimmed
        changed = True
    if not changed:
        return text
    return _json.dumps(data, ensure_ascii=False)


# 一条失败原因能有多长。超了就截断并写明截了 —— 不写明，LLM 会把半句话当成全部。
_ACP_RESULT_CHARS = 600

# 成功时也值得留的那几个：它们是**量**，不是回声。LLM 发出的是「去 A」，回来的
# 「走了 12.4 m、用了 31 秒」它猜不到，而下一步要不要调整节奏就看这个。
_ACP_KEEP_ON_SUCCESS = ('elapsed_s', 'distance_m', 'duration_s')


def _slim_acp_result(status, result):
    """送进 LLM 的那份 `result`。返回 None 表示整块去掉。

    **失败的那一份必须原样留下。** 原先这里无条件 `del data['result']`，理由写的是
    「LLM 已知自己发出了什么」—— 对回声字段成立，对 `reason` 不成立，而 `reason` 恰恰
    是它唯一不可能知道的东西。于是真机上一次导航失败送到 LLM 面前就只剩

        {"type": "action_complete", "action_id": "navi_…", "status": "failed"}

    「目标丢失」和「被挡住十几秒动不了」在这行字里长得一模一样，而这两件事该做的
    下一步完全相反：前者要转头重新找，后者要换条路或者叫人。驱动一直把原因放在
    `result.reason` 里，是这一步把它扔了。

    不按字段名挑，因为每个驱动的 result 形状都不一样 —— 挑一份名单出来，等于把某一家
    的 schema 焊进这里，而漏掉的那家会**静默**地少一条原因。只限长度。
    """
    if not isinstance(result, dict) or not result:
        return None
    if str(status or 'completed') == 'completed':
        kept = {k: result[k] for k in _ACP_KEEP_ON_SUCCESS if k in result}
        return kept or None
    text = _json.dumps(result, ensure_ascii=False)
    if len(text) <= _ACP_RESULT_CHARS:
        return result
    return {'truncated': f'result 超过 {_ACP_RESULT_CHARS} 字，以下为前半部分',
            'head': text[:_ACP_RESULT_CHARS]}


def _render_av_dialogue_text(ev: dict, base_text: str) -> str:
    """为携带 av_dialogue 的 ASR 事件生成安全送入 LLM 的文本，防止多人混声触发工具。"""
    source = ev.get('source', '')
    if av_dialogue.enabled(source, _asr_fields(ev)):
        fields = _asr_fields(ev)
        if isinstance(fields.get('av_dialogue'), dict) and fields.get('session_id'):
            route, line = av_dialogue.plan(fields, _recent_robot_speech())
            if route in ('clarify', 'listen'):
                # Never turn a mixed-speaker transcript into a tool command.
                return _json.dumps({'dialogue_reply': line, 'instruction': '只需口头回复此句。'},
                                   ensure_ascii=False)
            if route == 'answer':
                return base_text + '\n' + av_dialogue.reply_hint(fields)
    return base_text


def _render_av_dialogue_event(ev: dict) -> dict:
    """出队 steering 时按相同规则安全改写 av_dialogue 事件，不修改队列内原始对象。"""
    base_text = _slim_event_text(ev.get('text', ''))
    rendered = _render_av_dialogue_text(ev, base_text)
    if rendered == base_text:
        return ev
    out = dict(ev)
    out['text'] = rendered
    return out


def _format_priority_batch(events: list[dict]) -> str:
    """格式化 P>0 事件为 XML（精简 perf 字段后的文本）。"""
    parts = []
    for ev in events:
        # 和 <status time=...> 必须是同一套钟 —— 见 prompt.format_ts 的注释。
        import prompt
        ts = prompt.format_ts(ev['ts'])
        channel = _infer_channel(ev)
        source = ev.get('source', '')
        text = _render_av_dialogue_text(ev, _slim_event_text(ev.get('text', '')))
        parts.append(f'<event source="{source}" channel="{channel}" ts="{ts}">\n{text}\n</event>')
    return '\n'.join(parts)


# ── 内部：P=0 管道 ────────────────────────────────────────────────────────────

def _bg_buffer_add(ev: dict):
    """将 P=0 事件加入 bg buffer。

    仪表型走 per-source 节流 + 替换（只要最新值）；日志型一律追加（每条都带独立
    信息，替换就是永久丢数据）。见 _is_log_type 上面的注释。
    """
    source = ev.get('source', 'unknown')
    now = ev.get('ts', time.time())

    if _is_log_type(ev):
        _bg_buffer.append(ev)
    else:
        last_ts = _bg_last_accepted.get(source, 0)
        if now - last_ts < _BG_THROTTLE_INTERVAL:
            # 替换同 source 最后一条
            for i in range(len(_bg_buffer) - 1, -1, -1):
                if (_bg_buffer[i].get('source') == source
                        and not _is_log_type(_bg_buffer[i])):
                    _bg_buffer[i] = ev
                    return
        _bg_last_accepted[source] = now
        _bg_buffer.append(ev)

    # FIFO 限制。日志型优先被保留：仪表读数的旧值本来就没用（下一条就覆盖了），
    # 而丢掉一句话是不可逆的。所以满了先扔最老的仪表型，只有全是日志型时才扔
    # 最老的日志。
    max_window = config.main.get('event', {}).get('llm', {}).get('collector_max_window', 20)
    while len(_bg_buffer) > max_window:
        for index, item in enumerate(_bg_buffer):
            if not _is_log_type(item):
                del _bg_buffer[index]
                break
        else:
            _bg_buffer.popleft()


def _format_bg_batch(events: list[dict]) -> str:
    """格式化 P=0 事件为摘要（按 source 分组）。"""
    groups: dict[str, list[dict]] = {}
    for ev in events:
        source = ev.get('source', 'unknown')
        groups.setdefault(source, []).append(ev)

    parts = []
    for source, evs in groups.items():
        import prompt
        ts = prompt.format_ts(evs[-1]['ts'])
        if _is_log_type(evs[-1]):
            # 日志型：全部渲染，每条带自己的时间戳。只给最后一条等于把一段对话
            # 砍成最后半句，而 subagent 要判断的恰恰是这段里发生了什么。
            shown = evs[-_BG_LOG_TYPE_MAX_PER_SOURCE:]
            lines = [f'[{prompt.format_ts(e["ts"])}] {e.get("text", "")}'
                     for e in shown]
            body = '\n'.join(lines)
            if len(evs) > len(shown):
                # 说出来丢了多少。静默截断读起来就像「这段时间只说了这么多」。
                body = (f'(更早的 {len(evs) - len(shown)} 条已省略)\n{body}')
            parts.append(
                f'<source name="{source}" count="{len(evs)}" ts="{ts}">\n'
                f'{body}\n</source>')
            continue
        last_text = evs[-1].get('text', '')
        if len(evs) == 1:
            parts.append(f'<source name="{source}" ts="{ts}">\n{last_text}\n</source>')
        else:
            parts.append(f'<source name="{source}" count="{len(evs)}" ts="{ts}">\n{last_text}\n(共 {len(evs)} 条，显示最新)\n</source>')
    return '\n'.join(parts)


async def _route_to_bg_subagent(batch: list[dict]) -> bool:
    """将 P=0 事件批次路由到 bg subagent。"""
    try:
        from subagent import _manager_instance
    except ImportError:
        return False

    if not _manager_instance:
        return False

    bg_config = config.main.get('subagent', {})
    if not bg_config.get('bg_route_enabled', True):
        return False

    summary = _format_bg_batch(batch)

    # 丰富上下文：用 rich 版本获取更多对话历史
    try:
        from event.llm import get_recent_context_rich
        recent_context = get_recent_context_rich(max_turns=10, max_chars=3000)
    except (ImportError, AttributeError):
        recent_context = ''

    # 同步 active tasks（让 bg subagent 知道主代理当前关注什么）
    import task_store
    active_tasks = task_store.active_tasks()
    tasks_context = ''
    if active_tasks:
        task_lines = [f'- [{t.id[:8]}] {t.goal}' + (f' — {t.progress}' if t.progress else '') for t in active_tasks]
        tasks_context = '[主代理活跃任务]\n' + '\n'.join(task_lines)

    # 构建 message
    parts = []
    if recent_context:
        parts.append(f'[主代理上下文]\n{recent_context}')
    if tasks_context:
        parts.append(tasks_context)
    parts.append(f'[新数据]\n{summary}')
    message = '\n\n'.join(parts)

    # 检查是否有活跃的 bg subagent
    active = _manager_instance.list_active()
    bg_agents = [a for a in active if a.goal.startswith('[bg]')]

    if bg_agents:
        _manager_instance.send_message(bg_agents[0].id, message)
    else:
        from subagent.protocol import SubagentSpec, P_LOW
        spec = SubagentSpec(
            goal=(
                '[bg] 后台监控：快速分析传感器读数**与听到的话**，结合主代理上下文判断重要性。\n'
                '\n'
                '## 行为要求\n'
                '- 直接阅读 JSON 数据做判断，不要用 PythonExec 分析\n'
                '- 只在有明确理由时才用 memory_recall（如需对比历史基线），不要盲目搜索\n'
                '- 收到数据后 1-2 轮内必须做出决策（report 或 finish）\n'
                '\n'
                '## 判断规则（传感器读数）\n'
                '- 状态变化与主代理活跃任务直接相关 → subagent_report(progress=变化描述, urgent=true)\n'
                '- 安全/硬件异常 → subagent_report(progress=告警, urgent=true)\n'
                '- 首次收到新类型数据或有意义的变化 → subagent_report(progress=摘要)\n'
                '- 无显著变化 → subagent_finish\n'
                '\n'
                '## 判断规则（听到的话 —— 带 speaker_* 字段的条目）\n'
                '这些是机器人**在旁边听到、但没有被叫到**的对话。没人在跟你说话，所以不要回应，\n'
                '也不要因为「有人说话了」就上报 —— 上报的门槛是内容，不是存在。\n'
                '- 提到机器人该做或该停的事（间接指令、对它的抱怨）→ subagent_report(urgent=true)\n'
                '- 与主代理当前活跃任务相关的信息（地点、时间、人名、变更）→ subagent_report\n'
                '- 值得记住的事实（某人的身份、偏好、约定）→ subagent_report(progress=那条事实)\n'
                '- 闲聊，与机器人和任务都无关 → subagent_finish\n'
                '上报时**写下原话的要点和是谁说的**，不要只写「听到了一段对话」——\n'
                '主代理看不到原始数据，你的 progress 就是它能拿到的全部。\n'
            ),
            priority=P_LOW,
            model=bg_config.get('bg_model'),
            tool_deny=['mcp__*', 'Bash', 'Read', 'Write', 'Edit', 'Glob', 'Grep', 'WebFetch', 'WebSearch', 'PythonExec'],
            max_rounds=10,
            timeout_s=3600,
            context_seed=message,
            # 这个 agent 的交付物就是判断本身 —— 它被 tool_deny 挡掉了所有会动的
            # 工具（上一行），能做的只有 subagent_report / subagent_finish。所以
            # 「只调用了记账类工具」对它是正常完成，不是「报告成功却没干活」。
            deliverable='report',
        )
        await _manager_instance.spawn(spec)

    return True


# ── Channel 推断 ──────────────────────────────────────────────────────────────

def _infer_channel(ev: dict) -> str:
    """从事件 source 推断渠道标签。"""
    source = ev.get('source', '')
    if '/channel/' in source or source.startswith('channel:'):
        text = ev.get('text', '')
        if text and text.startswith('{'):
            try:
                data = _json.loads(text)
                platform = data.get('platform', '')
                if platform:
                    return f'channel:{platform}'
            except (ValueError, TypeError):
                pass
        return 'channel'
    if '/remote_control/message' in source:
        return 'remote_web'
    if 'asr' in source.lower() or '/mic' in source:
        if 'remote' in source:
            return 'remote_mic'
        return 'local_mic'
    return 'sensor'


# ── 忙时判定（interrupt_mode: judge）────────────────────────────────────────
#
# 规则和模型都在 steer_judge.py；这里只有两件事：给判定器备上下文，以及把结论落到
# 已有的四条路上。没有新的执行路径 —— interrupt 就是 interrupt 模式现在做的事，
# steer 就是 steer 模式现在做的事。

_turn_seq: int = 0            # 每开一轮 +1；判定结论回来时据此认出「已经换轮了」
_turn_steers: int = 0         # 这一轮已经改道几次（steer_judge.STEER_CAP_PER_TURN）
_turn_trigger_text: str = ''  # 这一轮的触发事件（给判定器看）
_recent_tool_calls: deque = deque(maxlen=5)
# 机器人最近说出口的话：(ts, text)。回声规则和判定器都要用。来源是主 agent 派发的
# 播报工具（按 x-resource: mouth 认）和系统自动播报 —— 见 note_robot_speech。
_robot_speech: deque = deque(maxlen=3)
_ROBOT_SPEECH_TTL_S = 120.0
# 连续对话的流水：{ts, session_id, who, text}。判定器按 session_id 取最近 6 句。
_dialogue_log: deque = deque(maxlen=40)
_DIALOGUE_CONTEXT_LINES = 6
# 最近一次见到的会话：end_dialogue 往它的 ASR topic 发结束指令。
_last_dialogue: dict | None = None
_judge: 'steer_judge.Judge | None' = None
_JUDGE_TIMEOUT_MS_DEFAULT = 2500


def note_turn_started(trigger: dict) -> None:
    """由 agent loop 在每轮开始时调用：记下这一轮在处理什么。"""
    global _turn_trigger_text
    text = trigger.get('text', '') if isinstance(trigger, dict) else ''
    _turn_trigger_text = str(text or '')[-800:]
    _recent_tool_calls.clear()


def note_tool_call(name: str, args) -> None:
    """由 agent loop 在派发每个工具时调用。只留短摘要 —— 判定器要的是「在干什么」。"""
    short = name.split('__')[-1] if name.startswith('mcp__') else name
    try:
        shown = _json.dumps({k: v for k, v in (args or {}).items()
                             if not str(k).startswith('_')}, ensure_ascii=False)
    except (TypeError, ValueError):
        shown = ''
    if len(shown) > 160:
        shown = shown[:160] + '…'
    _recent_tool_calls.append(f'{short}({shown})')


def note_robot_speech(text: str) -> None:
    """机器人要说出口的一句话。回声规则拿它和带 robot_speaking 的转写比对。

    记的是**派发时**的文本，不是「正在播的那一段」：agent-core 不知道 TTS 播到了
    第几个字，也不知道一句何时真正播完（ACP 回执是「发布完」不是「播完」）。所以
    比对用最近几句、有效期 _ROBOT_SPEECH_TTL_S —— 是否真的重叠由 ASR 的
    robot_speaking 来说，这里只回答「像不像机器人自己的话」。
    """
    text = (text or '').strip()
    if not text:
        return
    _robot_speech.append((time.time(), text))
    if _last_dialogue and not _last_dialogue.get('ended'):
        _dialogue_log.append({'ts': time.time(), 'session_id': _last_dialogue['session_id'],
                              'who': '机器人', 'text': text[:200]})


def _recent_robot_speech() -> list[str]:
    horizon = time.time() - _ROBOT_SPEECH_TTL_S
    return [text for ts, text in _robot_speech if ts >= horizon]


def asr_topic_of(source: str) -> str | None:
    """事件 source 对应的 ASR 输出 topic。只有 DDS 来的才知道（`dds:<topic>`）。"""
    if isinstance(source, str) and source.startswith('dds:/'):
        return source[4:]
    return None


def _note_dialogue(ev: dict, facts: 'steer_judge.Facts') -> None:
    global _last_dialogue
    previous = _last_dialogue or {}
    same = previous.get('session_id') == facts.session_id
    _last_dialogue = {
        'session_id': facts.session_id,
        'topic': asr_topic_of(facts.source) or (previous.get('topic') if same else None),
        'opened_by': facts.session_opened_by or (previous.get('opened_by') if same else None),
        'ts': time.time(),
        # end_dialogue 之后 ASR 还可能补发这个会话里最后几句；那不代表会话又开了。
        'ended': bool(same and previous.get('ended')),
    }
    if facts.text and not facts.wake_only:
        _dialogue_log.append({'ts': time.time(), 'session_id': facts.session_id,
                              'who': facts.speaker or '未识别的人', 'text': facts.text[:200]})


def last_dialogue() -> dict | None:
    return dict(_last_dialogue) if _last_dialogue else None


DIALOGUE_CONTROL_SUFFIX = '/dialogue_control'


def request_end_dialogue() -> str:
    """结束最近一次见到的连续对话会话：往它的 `<ASR 输出 topic>/dialogue_control` 发
    `{"op": "end", "session_id": ...}`。ASR 订阅这个附属 topic 自己关会话 —— 两边只
    通过 DDS topic 说话，agent-core 不调用 ASR（设计稿 §2）。

    发布走 ros2_bridge 已有的那个节点，不另起 ROS 节点。返回给模型看的一句话。
    """
    d = _last_dialogue
    if not d or not d.get('session_id'):
        return '当前没有连续对话会话（还没收到过带 session_id 的语音），不需要结束。'
    sid = d['session_id']
    if d.get('ended'):
        return f'连续对话会话 {sid} 已经结束过了。'
    if not d.get('topic'):
        return (f'连续对话会话 {sid} 的语音不是从 DDS topic 来的，不知道该往哪里发结束指令；'
                '会话会在超时后自己结束。')
    topic = d['topic'] + DIALOGUE_CONTROL_SUFFIX
    body = _json.dumps({'op': 'end', 'session_id': sid}, ensure_ascii=False)
    try:
        import ros2_bridge
        sent = ros2_bridge.publish(topic, body)
    except Exception as error:  # noqa: BLE001 - 报给模型，不抛
        return f'结束会话失败：{type(error).__name__}: {error}。会话会在超时后自己结束。'
    if sent is False:
        return '结束会话失败：ROS2 bridge 没有运行，指令发不出去。会话会在超时后自己结束。'
    d['ended'] = True
    print(f'[collector] end_dialogue: session {sid} → {topic}')
    return f'已结束连续对话会话 {sid}。之后对方再说话需要先叫唤醒词。'


def _judge_context(facts_list: list) -> dict:
    goals = []
    try:
        import task_store
        goals = [t.goal for t in task_store.active_tasks()][:3]
    except Exception:  # noqa: BLE001 - 少了任务目标照样能判
        pass
    speech = ''
    recent = [(ts, text) for ts, text in _robot_speech
              if ts >= time.time() - _ROBOT_SPEECH_TTL_S]
    if recent:
        ts, text = recent[-1]
        speech = f'{text[:300]}（{int(time.time() - ts)} 秒前开始说）'
    session_ids = [f.session_id for f in facts_list if f.session_id]
    dialogue = []
    if session_ids:
        sid = session_ids[-1]
        lines = [e for e in _dialogue_log if e['session_id'] == sid]
        # 待判定的那几句也在流水里了，别让它们在「最近说过的话」里再出现一遍
        pending = {f.text for f in facts_list}
        lines = [e for e in lines if not (e['who'] != '机器人' and e['text'] in pending)]
        dialogue = [f'{e["who"]}：{e["text"]}' for e in lines[-_DIALOGUE_CONTEXT_LINES:]]
    return {
        'trigger': _turn_trigger_text,
        'goals': goals,
        'tool_calls': list(_recent_tool_calls),
        'robot_speech': speech,
        'dialogue': dialogue,
    }


def _judge_settings() -> tuple[str | None, float]:
    """判定用的模型和超时。每次调用前现读，改配置不用重启。

    模型默认跟后台旁听的 bg_model 一样（它也是 None = 主模型）：判定只是四选一，
    用不上主模型。
    """
    llm_cfg = config.main.get('event', {}).get('llm', {}) or {}
    model = llm_cfg.get('steer_judge_model') or (config.main.get('subagent') or {}).get('bg_model')
    try:
        timeout_ms = float(llm_cfg.get('steer_judge_timeout_ms', _JUDGE_TIMEOUT_MS_DEFAULT))
    except (TypeError, ValueError):
        timeout_ms = _JUDGE_TIMEOUT_MS_DEFAULT
    return (model or None), max(0.05, timeout_ms / 1000.0)


async def _judge_llm(messages: list[dict], model: str | None) -> str:
    import client
    response = await client.call(message_list=messages, tool_list=[],
                                 model_override=model,
                                 caller_info={'agent_type': 'steer_judge'})
    return (response or {}).get('content') or ''


def _get_judge() -> 'steer_judge.Judge':
    global _judge
    if _judge is None:
        _judge = steer_judge.Judge(call=_judge_llm, apply=_apply_verdict,
                                   context=_judge_context, settings=_judge_settings)
    return _judge


async def _judge_route(ev: dict, facts: 'steer_judge.Facts') -> None:
    """忙时的一条事件：规则层定得了就直接落，定不了交给模型。"""
    rule = steer_judge.rule_verdict(facts, barge_in_threshold_ms=_barge_in_threshold_ms,
                                    recent_robot_speech=_recent_robot_speech())
    if rule is not None:
        verdict, reason = rule
        await _apply_verdict(ev, facts, verdict, reason, 'rule', _turn_seq)
        return
    judge = _get_judge()
    if not judge.rate_ok():
        await _apply_verdict(ev, facts, 'queue',
                             f'判定超过每分钟 {steer_judge.RATE_CAP_PER_MIN} 次，只走规则',
                             'rule', _turn_seq)
        return
    judge.submit(ev, facts, _turn_seq)


def _put_steering(ev: dict) -> None:
    try:
        _steering_queue.put_nowait(ev)
    except asyncio.QueueFull:
        _priority_pending.append(ev)   # 满了退化为 followup，和 steer 模式一致


def _as_overheard(ev: dict) -> dict:
    """把一句判为 ignore 的会话语音改写成「旁边听到的话」，交给 P=0 那条路。

    标上 `background` 和 `log_type`：前者让它进活动流（_asr_background_entry），
    后者让 bg buffer 把它当日志逐条保留，而不是当读数只留最新一条。
    """
    fields = _asr_fields(ev)
    fields.update({'background': True, 'log_type': True, 'priority': 0})
    out = dict(ev)
    out['text'] = _json.dumps(fields, ensure_ascii=False)
    out['payload'] = {}
    return out


async def _apply_verdict(ev: dict, facts: 'steer_judge.Facts', verdict: str, reason: str,
                         by: str, turn_seq: int) -> None:
    """把一个结论落到已有的处理路径上。规则层和模型判定共用。"""
    global _turn_steers
    if verdict == steer_judge.DEFER:
        _priority_pending.append(ev)
        return

    if not _busy and verdict != steer_judge.DROP:
        # 判定期间这一轮结束了。空闲时不判定（设计稿 §5）：直接开一轮，由主 agent
        # 自己决定回不回应 —— 包括原本会判成 ignore 的那句。
        await _emit_batch([ev], urgent=True)
        await _push_judge_activity(facts, 'idle', '判定期间这一轮已结束，直接开新一轮', by)
        return
    if turn_seq != _turn_seq and verdict in ('interrupt', 'steer'):
        # 结论是对着上一轮判的；对新这一轮不一定成立。宁可晚一点，也不乱打断。
        verdict, reason = 'queue', f'{reason}（判定期间换了一轮，改为 queue）'
    if verdict == 'ignore' and not facts.dialogue:
        verdict, reason = 'queue', f'{reason}（非会话语音不能忽略）'
    if verdict == 'steer' and _turn_steers >= steer_judge.STEER_CAP_PER_TURN:
        verdict, reason = 'queue', (f'{reason}（本轮已改道 {_turn_steers} 次，'
                                    f'第 {_turn_steers + 1} 次起改为 queue）')

    if verdict == 'interrupt':
        if facts.is_asr:
            _fire_hearing_hook(ev)
        _priority_pending.append(ev)
        # 和 interrupt 模式同一条路：turn 抛 TurnCancelled，run_forever 接住后调
        # _interrupt_active_outputs —— TTS、动作、ACP pending 都在那里停。
        if _cancel_event:
            _cancel_event.set()
    elif verdict == 'steer':
        if facts.is_asr:
            _fire_hearing_hook(ev)
        _turn_steers += 1
        _put_steering(ev)
        if _reconsider_event:
            _reconsider_event.set()
    elif verdict == 'queue':
        if facts.is_asr:
            _fire_hearing_hook(ev)
        _put_steering(ev)
    elif verdict == 'ignore':
        overheard = _as_overheard(ev)
        _bg_buffer_add(overheard)
        await _push_asr_background(overheard)
    # DROP：什么都不做（回声、重复）

    # repr：话和理由来自 DDS 上的语音和模型输出，可能带换行/控制字符，原样打进
    # docker logs 会伪造或打断日志行。repr 只转义不可打印字符，中文照常显示。
    print(f'[collector] judge[{by}] {verdict}: {(facts.text or "")[:30]!r} — {str(reason)[:120]!r}')
    if not (by == 'rule' and facts.queue_only_source):
        # 回执/定时检查每轮好几条，规则早就定死了，进活动流只会冲掉有用的行。
        await _push_judge_activity(facts, verdict, reason, by)


async def _push_judge_activity(facts: 'steer_judge.Facts', verdict: str, reason: str,
                               by: str) -> None:
    """每条忙时判定的事件在活动流里一行。永不抛：显示不能影响分流。"""
    payload = {'verdict': verdict, 'reason': reason, 'by': by,
               'text': facts.text, 'source': facts.source}
    if facts.speaker:
        payload['speaker'] = facts.speaker
    if facts.dialogue:
        payload['dialogue'] = True
    try:
        from api.motus_stream import push_event
        await push_event({'type': 'steer_judge', 'payload': payload})
    except Exception as error:  # noqa: BLE001
        print(f'[collector] push steer_judge failed: {error}')


# ── 主循环 ────────────────────────────────────────────────────────────────────

_gated_since: float | None = None
_gated_count: int = 0


def _note_gated(source: str) -> None:
    global _gated_since, _gated_count
    _gated_count += 1
    if _gated_since is None:
        _gated_since = time.time()
        print(f'[collector] 智能控制未启动，事件不处理（首条来自 {source}）')


def _note_ungated() -> None:
    global _gated_since, _gated_count
    if _gated_since is None:
        return
    print(f'[collector] 智能控制已启动，恢复处理事件'
          f'（停用期间丢弃 {_gated_count} 条，历时 {int(time.time() - _gated_since)}s）')
    _gated_since, _gated_count = None, 0


def project_running() -> bool:
    """「开始智能控制」按下了没有。

    这个标志此前**不控制任何东西** —— `start.py` 里只在不自动启动时把上次的残留清成
    False，然后 `collector.start()` 和 `run_forever()` 照样无条件起跑。于是容器一起来，
    已有的 DDS 订阅与 MCP SSE 就开始往 event_bus 灌，P=0 的那些进 bg buffer，每秒一批、
    每批 spawn 一个后台 subagent —— 没人点过「开始」，机器人对着一台冰箱持续烧 token。
    天轶上一天 3668 个 turn 就是这么来的。
    """
    return bool((config.main.get('core') or {}).get('project_running', False))


async def _finish_av_route(route, *, ev, facts, seq):
    if not project_running():
        return
    if _busy:
        await _apply_verdict(ev, facts, 'steer' if route == 'steer' else 'queue',
                             '视听对话', 'rule', seq)
    else:
        if facts is not None and facts.is_asr and facts.text:
            _fire_hearing_hook(ev)
        await _emit_batch([ev], urgent=True)


def _fire_hearing_hook(ev) -> None:
    """有效前景人声进入处理时非阻塞触发 on_hearing（用于倾听表情/灯效反馈）。"""
    import hooks
    if av_dialogue.enabled(ev.get('source'), _asr_fields(ev)):
        av_dialogue.fire_hook_async(hooks, 'on_hearing')


async def _drain_loop():
    """持续从 event_bus 消费事件，按 priority 分流到两个管道。"""
    ring_size = config.main.get('event', {}).get('llm', {}).get('source_ring_size', 50)
    while True:
        ev = await event_bus.dequeue()
        source = ev.get('source', 'unknown')

        # 没启动就什么都不该跑。
        #
        # 这里**丢弃**而不是攒着：不取的话 event_bus 会一直涨，点下「开始」的瞬间几
        # 小时的传感器数据会一次性砸进来。所以照常取、直接扔，并把 bg buffer 也清掉
        # —— 停着的这段时间里的读数，启动时再看已经没有意义了。
        #
        # 丢弃必须**出声**。一个不响应的机器人和一个坏掉的机器人从外面看一模一样，
        # 而「为什么不理我」是排查时最贵的那类问题。所以进入和离开丢弃状态各说一次，
        # 并顺带报一下这期间扔了多少条。
        if not project_running():
            _note_gated(source)
            _bg_buffer.clear()
            continue
        _note_ungated()

        if '/channel/request/' in source:
            from channel import chat_only
            from channel.manager import get_channel_config, manager
            payloads = _channel_payloads([ev])
            payload = payloads[0] if payloads else {}
            channel_id = payload.get('channel_id')
            channel = (get_channel_config(channel_id) or {}) if isinstance(channel_id, str) else {}
            if chat_only.enabled(channel) or payload.get('chat_only') is True:
                message_id = payload.get('message_id')
                chat_id = payload.get('chat_id')
                if (isinstance(channel_id, str) and isinstance(chat_id, str)
                        and isinstance(message_id, str) and source.startswith('dds:')
                        and manager.consume_chat_input(
                            source[4:], ev['text'], channel_id, chat_id, message_id)):
                    ev['_chat_only_key'] = (channel_id, chat_id)
                    if _busy:
                        _priority_pending.append(ev)
                    else:
                        await _emit_batch([ev], urgent=True)
                continue

        _extract_perf_timestamps(ev)
        priority = _extract_priority(ev)

        # KWS wake-word hook (fires regardless of busy state)
        if 'asr' in source.lower():
            payload = ev.get('payload', {})
            if isinstance(payload, str):
                try:
                    import json as _json
                    payload = _json.loads(payload)
                except Exception:
                    payload = {}
            if payload.get('kws_triggered'):
                import hooks
                asyncio.create_task(hooks.fire('on_kws_wakeup'))

        # Ring buffer 始终存储（所有事件，供 raw_input_info 查询）
        if source not in _source_ring:
            _source_ring[source] = deque(maxlen=ring_size)
        _source_ring[source].append(ev)

        # 传感器读数每秒几十条，用不上这些事实，别为它们白解析一遍 JSON。
        facts = _event_facts(ev) if priority > 0 or 'asr' in source.lower() else None
        if facts is not None and facts.is_asr and facts.session_id:
            _note_dialogue(ev, facts)
            if priority > 0 and av_dialogue.enabled(source, _asr_fields(ev)):
                from functools import partial
                import hooks
                if _voice_router.submit(
                        source, _asr_fields(ev), busy=_busy, recent=_recent_robot_speech(),
                        hooks=hooks, note=note_robot_speech,
                        on_result=partial(_finish_av_route, ev=ev, facts=facts, seq=_turn_seq)):
                    continue

        if priority > 0:
            # ── P>0: 送 main agent ──
            if not _busy:
                # 空闲时不判定（设计稿 §5），唯独回声要先挡：见 is_dialogue_echo。
                if facts is not None and steer_judge.is_dialogue_echo(facts, _recent_robot_speech()):
                    print(f'[collector] idle echo dropped: {(facts.text or "")[:30]!r}')
                    await _push_judge_activity(facts, steer_judge.DROP,
                                               '回声：空闲时转写到机器人自己刚说的话', 'rule')
                    continue
                if facts is not None and facts.is_asr and facts.text:
                    _fire_hearing_hook(ev)
                await _emit_batch([ev], urgent=True)
            else:
                # 忙时判定。连续对话里的语音（dialogue: true）在**任何**模式下都走
                # 这条路：会话窗口里每一句话都是 P=1，在默认的 steer 模式下每句都会
                # 作废一次在飞的推理 —— 一屋子人聊天，主 agent 就一轮也做不完。
                if _interrupt_mode == 'judge' or facts.dialogue:
                    await _judge_route(ev, facts)
                    continue

                # Barge-in 检测：ASR 事件太短时视为 backchannel，丢弃。时长和唤醒标记
                # 都要从 _asr_fields 读 —— 见那里为什么只读 payload 会静默失效。
                if steer_judge.is_barge_in_backchannel(facts, _barge_in_threshold_ms):
                    continue  # backchannel，不打断

                # ASR 去重：busy 时仅当同会话、同发言人/轨迹的相同 text 已在排队中，才丢弃重复
                if 'asr' in source.lower():
                    _asr_text, _asr_sid, _asr_spk = _asr_dedup_key(ev)
                    if _asr_text and _pending_has_same_asr_text(
                            _asr_text, session_id=_asr_sid, speaker=_asr_spk):
                        print(f'[collector] dedup: ASR text "{_asr_text[:30]}" already pending, skip')
                        continue
                    if _asr_text:
                        _fire_hearing_hook(ev)

                # 按模式处理
                if _interrupt_mode == 'steer':
                    if has_bot_channel_event([ev]):
                        _priority_pending.append(ev)
                        continue
                    # Scheduler 去重：如果 steering_queue 中已有相同 source 的 scheduler 事件，跳过
                    if 'scheduler:' in source.lower():
                        _dedup = False
                        for item in list(_steering_queue._queue):
                            if item.get('source', '') == ev.get('source', ''):
                                _dedup = True
                                break
                        if _dedup:
                            continue  # 已有相同 task 的 check 事件，跳过
                    # Steer: 推入 steering_queue，agent loop 在 tool batch 间消费
                    try:
                        _steering_queue.put_nowait(ev)
                    except asyncio.QueueFull:
                        # queue 满时退化为 followup
                        _priority_pending.append(ev)
                    # 除了排队，还叫醒当前可能卡住的 LLM 请求/barrier 等待——不结束
                    # turn（那是 _cancel_event 的事），只是让主循环别等到自然结束才
                    # 看到这条消息。消息内容本身已经在 steering_queue 里了，这里只
                    # 是个"该回头看看了"的信号。
                    if _reconsider_event:
                        _reconsider_event.set()
                elif _interrupt_mode == 'interrupt':
                    # Interrupt: 缓存事件并触发 cancel
                    _priority_pending.append(ev)
                    if _cancel_event and not has_bot_channel_event([ev]):
                        _cancel_event.set()
                else:
                    # Followup: 暂存，等 turn 结束后 drain（原有行为）
                    _priority_pending.append(ev)
                    if (priority > _current_turn_priority and _cancel_event
                            and not has_bot_channel_event([ev])):
                        _cancel_event.set()
        else:
            # ── P=0: 送 bg buffer ──
            _bg_buffer_add(ev)
            # 旁人说的话还要进活动流 —— 见 _push_asr_background 里为什么只有它进。
            await _push_asr_background(ev)


def _bg_buffer_has_substance(batch: list[dict]) -> bool:
    """这批事件值不值得 spawn 一个 bg subagent。

    仪表型靠「有没有数值字段」判断，这对 SOC/温度/电压/IMU 是对的。

    日志型**不能**这么判断：一句话的 payload 里恰好有 speaker_similarity 这类
    数字，所以它是「偶然」通过的，而一句没有任何数字的话（没认出说话人、没带
    时长）会被判为没有内容而丢掉。日志型只要有文本就算有内容 —— 它本来就是被
    明确标记为「每条都重要」的那类事件。
    """
    for ev in batch:
        text = ev.get('text', '').strip()
        if not text:
            continue
        if _is_log_type(ev):
            return True
        if text.startswith('{'):
            try:
                data = _json.loads(text)
                # 含数值字段 = 有传感器数据（SOC/温度/电压/IMU 等）
                if any(isinstance(v, (int, float)) for v in data.values()):
                    return True
            except (ValueError, TypeError):
                pass
        elif len(text) > 5:
            # 非 JSON 但有文本内容
            return True
    return False


async def _bg_trigger_loop():
    """独立节奏：每 interval 把 bg_buffer 送给 bg subagent。"""
    while True:
        interval = config.main.get('event', {}).get('llm', {}).get('trigger_interval_ms', 1000) / 1000.0
        await asyncio.sleep(interval)
        if not project_running():
            _bg_buffer.clear()
            continue
        if not _bg_buffer:
            continue
        batch = list(_bg_buffer)
        _bg_buffer.clear()
        # 只在 buffer 含有实质性传感器数据时才路由到 bg subagent
        if not _bg_buffer_has_substance(batch):
            continue
        try:
            await _route_to_bg_subagent(batch)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # 一个坏批次不能把整个后台监控打死。这个 task 是 ensure_future 出来的、
            # 没有人 await，所以异常逃出 while True 之后只会在日志里留一行
            # "Task exception was never retrieved"，而传感器路由就此永久停摆 ——
            # 从外面看和"最近没有传感器事件"一模一样。天轶上 `get_recent_context_rich`
            # 的 TypeError 就是这样让后台静默了 40 分钟，直到容器重启。
            print(f'[collector] bg routing failed, skipping this batch '
                  f'({type(e).__name__}: {e})')


def start():
    """启动 collector 后台任务。"""
    # 从配置加载打断模式和 barge-in 阈值
    event_cfg = config.main.get('event', {}).get('llm', {})
    mode = event_cfg.get('interrupt_mode', 'steer')
    set_interrupt_mode(mode)
    threshold = event_cfg.get('barge_in_threshold_ms', 500)
    set_barge_in_threshold(threshold)

    asyncio.ensure_future(_drain_loop())
    asyncio.ensure_future(_bg_trigger_loop())
    interval = event_cfg.get('trigger_interval_ms', 1000)
    print(f'[collector] started: dual-queue mode, bg_interval={interval}ms, interrupt_mode={_interrupt_mode}, barge_in={_barge_in_threshold_ms}ms')
    _model, _timeout = _judge_settings()
    print(f'[collector] steer judge: model={_model or "(main)"}, timeout={int(_timeout * 1000)}ms, '
          f'used for {"all busy events" if _interrupt_mode == "judge" else "dialogue speech only"}')
