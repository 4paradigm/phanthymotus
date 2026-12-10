"""U1 前台 12-09 测试员读日志报的几处问题，各自的回归测试。

1. 自己动作的静默回执不进后台 subagent（每句播报起一个，还把 silent 读成「没出声」）
2. channel_reply 声明了资源，且不排在自己的播报后面（原先多等 3.9 s）
3. 历史压缩不把路径截成半截（模型照抄出 `/work/…(略)`）
4. 关思考被无视时自动改发最低档
5. skill_state：技能按键存业务状态
"""
import asyncio
import json
import os
import sys
import tempfile
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'u1-fixes.db'))

import collector  # noqa: E402
import config  # noqa: E402
import mcp_client  # noqa: E402
import client.llm  # noqa: E402,F401
llm_client = sys.modules['client.llm']
from event.llm import _ELIDED, _elide_arguments, _needs_barrier  # noqa: E402


# ── 1. 自己动作的回执 ─────────────────────────────────────────────────────────

def _receipt(status='completed', silent=True, **extra):
    data = {'type': 'action_complete', 'action_id': 'speak-1', 'status': status,
            'silent': silent, 'result': {'duration_ms': 2300}, **extra}
    return {'source': 'acp:speak-1', 'text': json.dumps(data)}


def test_action_receipts_are_recognised_in_text_and_payload():
    assert collector._is_action_receipt(_receipt())
    assert collector._is_action_receipt(
        {'source': 'acp', 'payload': {'type': 'action_complete'}})
    assert not collector._is_action_receipt({'source': 'battery', 'text': '{"soc": 80}'})
    assert not collector._is_action_receipt({'source': 'asr', 'text': '你好'})


def test_a_successful_silent_receipt_stays_quiet_but_a_failure_reaches_the_main_agent():
    assert collector._extract_priority(_receipt('completed')) == 0
    assert collector._extract_priority(_receipt('cancelled')) == 0
    assert collector._extract_priority(_receipt('error')) == 1
    assert collector._extract_priority(_receipt('timeout')) == 1


def test_the_background_branch_skips_receipts_before_buffering():
    """回执带数值字段，过得了「有内容」判断 —— 以前正是这样被送进后台的，
    所以跳过必须发生在入 buffer 之前。"""
    assert collector._bg_buffer_has_substance([_receipt()])
    source = open(collector.__file__).read()
    branch = source[source.index('# ── P=0: 送 bg buffer ──'):]
    assert branch.index('_is_action_receipt(ev)') < branch.index('_bg_buffer_add(ev)')


# ── 2. channel_reply ─────────────────────────────────────────────────────────

REPLY = 'mcp__channel__channel_reply'
SPEAK = 'mcp__perc__tts'


@pytest.fixture
def registry():
    saved = dict(mcp_client.registry)
    mcp_client.registry.pop('channel', None)
    yield
    mcp_client.registry.clear()
    mcp_client.registry.update(saved)


def _register_channel(monkeypatch):
    services = {'mcp': [{
        'id': 'channel', 'transport': 'internal', 'tools': [{
            'name': 'channel_reply', 'type': 'actuator',
            'inputSchema': {'type': 'object', 'properties': {}, 'x-resource': 'channel'},
        }],
    }]}
    monkeypatch.setattr(mcp_client, 'config', types.SimpleNamespace(main={'services': services}))


def test_internal_mcps_get_tool_meta_so_channel_reply_holds_only_its_channel(monkeypatch, registry):
    _register_channel(monkeypatch)
    mcp_client._register_internal_mcps()
    meta = mcp_client.registry['channel']['tool_meta'][REPLY]
    assert meta['type'] == 'actuator'
    assert meta['resource'] == frozenset({'channel'})
    assert _needs_barrier(REPLY, {'action': 'send'}) == (True, frozenset({'channel'}))


def test_channel_reply_does_not_queue_behind_the_robots_own_speech(monkeypatch):
    assert mcp_client.is_unordered(REPLY)
    assert not mcp_client.is_unordered(SPEAK)
    monkeypatch.setattr(mcp_client, '_pending_actions', {'speak-1': asyncio.Event()})
    monkeypatch.setattr(mcp_client, '_pending_resources', {'speak-1': frozenset({'mouth'})})
    monkeypatch.setattr(mcp_client, '_pending_owner', {'speak-1': 'main'})
    monkeypatch.setattr(mcp_client, '_pending_background', {})
    # 普通动作：自己的播报没完就排队
    assert mcp_client.pendings_to_wait_for(
        frozenset({'arm'}), owner='main', concurrent=False) == ['speak-1']
    # 渠道回复：资源不冲突，也不排自己的顺序
    assert mcp_client.pendings_to_wait_for(
        frozenset({'channel'}), owner='main', concurrent=mcp_client.is_unordered(REPLY)) == []


def test_channel_reply_schema_declares_its_resource():
    source = open(os.path.join(os.path.dirname(__file__), '..', 'src', 'start.py')).read()
    reply = source[source.index("'name': 'channel_reply'"):]
    reply = reply[:reply.index("'multiInstance'")]
    assert "'x-resource': 'channel'" in reply


# ── 3. 路径不截半 ─────────────────────────────────────────────────────────────

def test_paths_survive_argument_elision_whole():
    path = '/work/resource/skills/front_desk/state/visitors-2026-12-09.json'
    out = json.loads(_elide_arguments(json.dumps({'file_path': path, 'note': 'x' * 500}),
                                      value_chars=40, max_chars=400))
    assert out['file_path'] == path
    assert out['note'].endswith(_ELIDED)


def test_an_overlong_path_is_replaced_whole_never_cut_in_half():
    path = '/work/' + 'a' * 400
    out = json.loads(_elide_arguments(json.dumps({'file_path': path}),
                                      value_chars=40, max_chars=400))
    assert out['file_path'] == _ELIDED


def test_chinese_prose_without_spaces_is_still_shortened():
    prose = '很长的一段讲解词，' * 40
    out = json.loads(_elide_arguments(json.dumps({'text': prose}, ensure_ascii=False),
                                      value_chars=30, max_chars=100))
    assert out['text'] == prose[:30] + _ELIDED


# ── 4. 关思考被无视 ───────────────────────────────────────────────────────────

def _client():
    return types.SimpleNamespace(base_url='https://router.example/v1')


def test_repeated_long_reasoning_with_thinking_off_switches_to_the_lowest_setting():
    c = _client()
    long = 'x' * llm_client.IGNORED_OFF_REASONING_CHARS
    for _ in range(llm_client.IGNORED_OFF_STRIKES - 1):
        llm_client._note_ignored_thinking_off(c, 'zhipu/glm-5.3', False, long)
    assert not getattr(c, '_thinking_cannot_disable', False)
    llm_client._note_ignored_thinking_off(c, 'zhipu/glm-5.3', False, long)
    assert c._thinking_cannot_disable is True


def test_short_reasoning_or_thinking_on_never_counts():
    c = _client()
    for _ in range(10):
        llm_client._note_ignored_thinking_off(c, 'm', False, 'x' * 50)
        llm_client._note_ignored_thinking_off(c, 'm', True, 'x' * 5000)
    assert not getattr(c, '_thinking_cannot_disable', False)


# ── 5. skill_state ───────────────────────────────────────────────────────────

@pytest.fixture
def state_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DB_PATH', str(tmp_path / 'state.db'))
    import skill_state
    return skill_state


def test_skill_state_round_trip_per_key(state_db):
    state_db.set('front_desk', 'queue', ['张三', '李四'])
    state_db.set('front_desk', 'printed_today', 3)
    state_db.set('other', 'queue', [])
    entries = state_db.get('front_desk')
    assert {k: e['value'] for k, e in entries.items()} == {
        'queue': ['张三', '李四'], 'printed_today': 3}
    assert state_db.get('front_desk', 'queue')['queue']['value'] == ['张三', '李四']
    assert state_db.delete('front_desk', 'queue') == 1
    assert state_db.get('front_desk', 'queue') == {}
    assert state_db.delete('front_desk') == 1
    assert state_db.get('other', 'queue')['queue']['value'] == []


def test_skill_state_rejects_documents(state_db):
    with pytest.raises(ValueError):
        state_db.set('front_desk', 'blob', 'x' * (state_db.MAX_VALUE_CHARS + 1))


def test_skill_state_tool_requires_an_activated_skill(state_db, monkeypatch):
    import event.skills  # noqa: F401
    skills = sys.modules['event.skills']
    tools = skills.Tools()
    monkeypatch.setattr(skills, 'get_active_skills', lambda: [{'slug': 'front_desk'}])
    run = asyncio.run
    assert '未激活' in run(tools.skill_state('nope', 'get'))
    assert run(tools.skill_state('front_desk', 'set', 'queue', '["张三"]')) == '已保存 queue。'
    got = json.loads(run(tools.skill_state('front_desk', 'get', 'queue')))
    assert got['queue']['value'] == ['张三'] and len(got['queue']['updated_at']) == 19
    assert '不是合法的 JSON' in run(tools.skill_state('front_desk', 'set', 'queue', '张三'))


# ── 3b. 整条超限时短值也不能被抹掉（天轶 12-09 导航卡死） ────────────────────

LEVELS = ((30, 100), (20, 80))     # 轮内 _compact_turn_messages / 跨轮 _degrade_turn


@pytest.mark.parametrize('value_chars, max_chars', LEVELS)
def test_navigate_to_tag_keeps_its_tag_name(value_chars, max_chars):
    args = {'fail_retry_count': 3, 'ignore_dynamic_obstacles': True, 'mode': 0,
            'speed': 1, 'tag_name': 'diantikou'}
    raw = json.dumps(args)                            # 模型写出来就是带空格的，105 字
    assert len(raw) > max_chars                       # 确实会进压缩
    assert json.loads(_elide_arguments(raw, value_chars, max_chars)) == args


@pytest.mark.parametrize('value_chars, max_chars', LEVELS)
def test_edit_keeps_its_path_and_only_shortens_the_long_text(value_chars, max_chars):
    path = '/work/resource/frontdesk/interview_queue.json'
    args = {'file_path': path,
            'old_string': '"waiting": ["张三"]',
            'new_string': '"waiting": ["张三", "刘简恺"], "handoff": "五楼考位已确认，等候通知上楼"'}
    out = json.loads(_elide_arguments(json.dumps(args, ensure_ascii=False), value_chars, max_chars))
    assert out['file_path'] == path
    assert out['old_string'] == args['old_string']
    assert out['new_string'].endswith(_ELIDED) and len(out['new_string']) < len(args['new_string'])


def test_no_short_value_is_ever_replaced_by_the_placeholder():
    args = {f'k{i}': f'v{i}' for i in range(12)} | {'text': '一段很长的说明，' * 30}
    out = json.loads(_elide_arguments(json.dumps(args, ensure_ascii=False), 20, 80))
    assert all(out[f'k{i}'] == f'v{i}' for i in range(12))
    assert out['text'].endswith(_ELIDED)


# ── 2b. steer 模式下连续来话不能让一轮永远做不完（U1 12-09 卡 63 s） ─────────

def _asr(**fields):
    return {'source': 'dds:/remote_control/mic/asr', 'text': json.dumps({'text': '…', **fields})}


def test_only_addressed_speech_and_messages_void_the_round_in_flight():
    assert collector._worth_reconsidering(_asr(kws_triggered=True))
    assert collector._worth_reconsidering({'source': 'remote_message', 'text': '帮我打印'})
    assert collector._worth_reconsidering({'source': 'channel:feishu', 'text': '在吗'})
    # 免唤醒追问：只排队
    assert not collector._worth_reconsidering(_asr(kws_triggered=False, followup=True))
    # 机器的事件：只排队
    assert not collector._worth_reconsidering(_receipt('error'))
    assert not collector._worth_reconsidering({'source': 'scheduler:task-1', 'text': 'check'})
    assert not collector._worth_reconsidering({'source': 'subagent:ab12', 'text': 'report'})


def test_steer_branch_asks_before_setting_reconsider():
    source = open(collector.__file__).read()
    steer = source[source.index("if _interrupt_mode == 'steer':"):]
    steer = steer[:steer.index("elif _interrupt_mode == 'interrupt':")]
    assert '_reconsider_event.set()' in steer
    assert '_worth_reconsidering(ev)' in steer


def test_the_agent_loop_caps_consecutive_reconsiders():
    """两条作废路径（在飞的 LLM 调用、等 barrier 的整轮）都要计数、到上限后停止
    接受打断；一轮正常做完时恢复。"""
    import event.llm  # noqa: F401
    loop = sys.modules['event.llm']
    assert loop._MAX_CONSECUTIVE_RECONSIDERS == 2
    source = open(loop.__file__).read()
    turn = source[source.index('    async def _one_turn('):]
    for marker in ("print(f'[decision] llm call reconsidered",
                   "print(f'[decision] round voided by reconsider"):
        path = turn[turn.index(marker):]
        path = path[:path.index('continue')]
        assert '_reconsider_streak += 1' in path
        assert 'reconsider_event = None' in path
    steering = turn.index('# ── Steering: 检查是否有用户消息需要注入')
    restore = turn.index('reconsider_event = _reconsider_source')
    assert restore < steering             # 轮末恢复，且在带入新消息之前


def test_the_agent_loop_retries_a_runaway_once_with_a_hint():
    """思考跑飞（U1 前台 12-10，两轮各 71 s 无动作）：主循环带提示重问一次，
    再跑飞才按错误结束这一轮。"""
    import event.llm  # noqa: F401
    loop = sys.modules['event.llm']
    assert '不要长时间思考' in loop._RUNAWAY_RETRY_HINT
    source = open(loop.__file__).read()
    turn = source[source.index('    async def _one_turn('):]
    assert '_runaway_retry_used = False' in turn
    path = turn[turn.index('kind == LLMErrorKind.THINKING_RUNAWAY and not _runaway_retry_used'):]
    path = path[:path.index('continue')]
    assert '_runaway_retry_used = True' in path
    assert 'turn_messages.append(' in path and '_RUNAWAY_RETRY_HINT' in path
