"""
test_stop_project_stages.py — 「停止智能控制」的两段,以及为什么必须是两段。

原来的顺序是**反的**:先逐卡 `stop`(串行、而且 `mcp_call_tool` 不传 timeout,默认
不限时),最后才把 `project_running` 翻成 False。于是只要有一张卡片的 MCP 接了连接
却不回应(被同进程的线程把 GIL 饿死、容器正在重启),停止就永远挂着,而**那段时间里
agent loop 还活着** —— 还会调 TTS、还会驱动执行器。界面上同时什么也不变,所以操作者
只会再点一次。

容器内实测:`timeout=None` 对着一个只 accept 不回的端口 25 秒仍未返回;给 5 秒则
5.3 秒失败。

所以这个文件守住四件事:

* **agent loop 先停,而且在任何一次 MCP 调用之前。** 这是安全属性,不是体验属性。
* **每张卡片各有死线,而且并行。** 一台坏掉的设备不能挡住别的设备停下来。
* **部分失败要报出来,而且报的是后果。** 「5/6」不是操作者要知道的事,「还有一台
  可能在跑」才是。
* **收尾在飞时再点停止不开第二轮**,否则界面上的逐项进度互相覆盖。

Run: cd agent-core && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_stop_project_stages.py
"""

from __future__ import annotations

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import config as config_mod  # noqa: E402
from api import config as api_config  # noqa: E402


CARDS = [
    {'id': 'c-mic', 'mcpId': 'agentcore', 'toolName': 'remote_mic'},
    {'id': 'c-asr', 'mcpId': 'mcp-1', 'toolName': 'asr'},
    {'id': 'c-tts', 'mcpId': 'mcp-1', 'toolName': 'tts'},
]


class Recorder:
    """记下调用顺序 —— 顺序正是这里要守的东西。"""

    def __init__(self, hang_for=(), fail_for=()):
        self.calls = []
        self.events = []
        self.hang_for = set(hang_for)
        self.fail_for = set(fail_for)
        self.concurrent_peak = 0
        self._live = 0

    async def mcp_call_tool(self, mcp_id, req, timeout_s=None):
        self.calls.append((mcp_id, req.tool, req.arguments.get('action'), timeout_s))
        self._live += 1
        self.concurrent_peak = max(self.concurrent_peak, self._live)
        try:
            if req.tool in self.hang_for:
                # 没死线就永远挂着 —— 调用方必须自己带 timeout_s
                await asyncio.sleep(3600)
            if req.tool in self.fail_for:
                raise RuntimeError('mcp said no')
            await asyncio.sleep(0.01)
            return {'code': 200, 'data': {'result': {'state': 'idle'}}}
        finally:
            self._live -= 1

    async def push_event(self, event):
        self.events.append(event)

    def types(self):
        return [e['type'] for e in self.events]


@pytest.fixture
def rig(monkeypatch):
    rec = Recorder()
    config_mod.main['canvas_layout'] = {'cards': list(CARDS)}
    config_mod.main['core'] = {'project_running': True}

    def _install(recorder):
        monkeypatch.setattr('api.mcp_manage.mcp_call_tool', recorder.mcp_call_tool,
                            raising=False)
        monkeypatch.setattr('api.motus_stream.push_event', recorder.push_event,
                            raising=False)
        return recorder

    _install(rec)
    rec.install = _install
    monkeypatch.setattr(api_config, 'STOP_CARD_TIMEOUT_S', 0.2)
    monkeypatch.setattr(api_config, '_stop_teardown_task', None, raising=False)
    yield rec
    config_mod.main['canvas_layout'] = {}


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


# ── 第 1 段:agent loop ───────────────────────────────────────────────────────

def test_agent_loop_stops_before_any_mcp_call(rig):
    """这是安全属性:挂住的设备不能让 agent 多活几十秒。"""
    run(api_config._do_stop_project())
    assert rig.events[0]['type'] == 'project_state'
    assert rig.events[0]['payload']['running'] is False
    # 第一条 MCP 调用必须发生在那条广播之后
    assert rig.types().index('project_state') < rig.types().index('project_stop_begin')
    assert config_mod.main['core']['project_running'] is False


def test_a_hanging_device_does_not_delay_the_agent_stop(rig):
    """一张卡片挂死,`project_running` 仍然要立刻为 False。"""
    rig.install(Recorder(hang_for={'tts'}))

    async def scenario():
        await api_config._do_stop_project_agent()
        assert config_mod.main['core']['project_running'] is False
        # 收尾单独跑,慢是它的事
        await api_config._do_stop_project_teardown()

    run(asyncio.wait_for(scenario(), 5))


# ── 第 2 段:并行 + 死线 ──────────────────────────────────────────────────────

def test_every_card_gets_a_deadline(rig):
    run(api_config._stop_cards(CARDS))
    assert rig.calls, '一张卡片都没停'
    for _mcp, _tool, action, timeout_s in rig.calls:
        assert action == 'stop'
        assert timeout_s == pytest.approx(0.2), \
            '没传 timeout_s 的话默认是不限时,一个不回应的 MCP 会永远挂住停止'


def test_cards_stop_in_parallel(rig):
    run(api_config._stop_cards(CARDS))
    assert rig.concurrent_peak == len(CARDS), \
        f'串行了(峰值并发 {rig.concurrent_peak}),总耗时会是各卡之和'


def test_a_hanging_card_does_not_block_the_others(rig):
    rec = rig.install(Recorder(hang_for={'tts'}))
    results = run(asyncio.wait_for(api_config._stop_cards(CARDS), 5))
    ok = {r['tool'] for r in results if r['ok']}
    assert ok == {'remote_mic', 'asr'}, '坏掉的那张卡片不能带走别的'
    bad = [r for r in results if not r['ok']]
    assert len(bad) == 1 and bad[0]['tool'] == 'tts'
    assert '死线' in bad[0]['error'], bad[0]['error']
    assert rec.concurrent_peak == 3


def test_a_failing_card_is_reported_not_swallowed(rig):
    rig.install(Recorder(fail_for={'asr'}))
    results = run(api_config._stop_cards(CARDS))
    bad = [r for r in results if not r['ok']]
    assert len(bad) == 1
    assert bad[0]['tool'] == 'asr'
    assert bad[0]['error'], '错误信息不能是空的 —— 界面要显示它'


@pytest.mark.parametrize('reply', [
    {'code': 500, 'message': 'release_result_unknown'},
    {'code': 200, 'data': {'error': 'release_result_unknown'}},
    {'code': 200, 'data': {'state': 'failed', 'reason': 'release_result_unknown'}},
    {'code': 200, 'data': [{'type': 'text', 'text':
        '{"state":"error","error":"release_result_unknown"}'}]},
])
def test_unsuccessful_device_receipt_is_not_counted_as_stopped(rig, monkeypatch, reply):
    async def call(*args, **kwargs):
        return reply
    monkeypatch.setattr('api.mcp_manage.mcp_call_tool', call)
    results = run(api_config._stop_cards(CARDS[:1], progress=True))
    assert results[0]['ok'] is False
    assert 'release_result_unknown' in results[0]['error']
    assert rig.events[-1]['payload']['status'] == 'error'


def test_a_declined_stop_is_not_a_failed_stop(rig, monkeypatch):
    """A stateless actuator answers the verb it does not know, and that is fine.

    Twenty-four of phanthymotus-driver's thirty bundles still answer `stop`
    raw, so their gestures, dock commands and speakers reply
    `{"error": "unknown action: stop"}`. Nothing was armed. Reading that as a
    failed stop is the same misreading that once rolled an entire robot's
    start-project back over a dock command — see that repo's common/lifecycle.py.
    """
    async def call(*args, **kwargs):
        return {'code': 200, 'data': {'error': 'unknown action: stop'}}
    monkeypatch.setattr('api.mcp_manage.mcp_call_tool', call)
    assert run(api_config._stop_cards(CARDS[:1]))[0]['ok'] is True


def test_a_stale_telemetry_read_is_not_a_failed_stop(rig, monkeypatch):
    """`unknown` means "I cannot tell", not "I refused".

    engineai/t800 answers `state: "unknown"` when its telemetry has gone stale.
    Counting that as a failed stop reports a device that stopped fine as stuck.
    """
    async def call(*args, **kwargs):
        return {'code': 200, 'data': {'state': 'unknown'}}
    monkeypatch.setattr('api.mcp_manage.mcp_call_tool', call)
    assert run(api_config._stop_cards(CARDS[:1]))[0]['ok'] is True


def test_core_does_not_invent_a_release_vocabulary(rig, monkeypatch):
    """Undeclared device-specific fields must not decide a generic stop.

    `ownership_held`, `authority_released`, `hold`, `handback`, `sdk_pending`
    and `awaiting_feedback` were once hardcoded as "still stopping". Not one of
    those strings exists anywhere in phanthymotus-driver — so the guess applied
    to nobody, while `active` (19 occurrences, what pndbotics/adam answers for a
    powered arm) was hardcoded too and applied to every card on every robot.
    """
    async def call(*args, **kwargs):
        return {'code': 200, 'data': {'state': 'active', 'ownership_held': True,
                                      'authority_released': False}}
    monkeypatch.setattr('api.mcp_manage.mcp_call_tool', call)
    assert run(api_config._stop_cards(CARDS[:1]))[0]['ok'] is True


def _declare_stop_rules(declaration):
    """Put an `x-stop` declaration on the card CARDS[:1] points at."""
    config_mod.main['services'] = {'mcp': [{'id': 'agentcore', 'transport': 'http', 'tools': [
        {'name': 'remote_mic', 'inputSchema': {'x-stop': declaration}}]}]}


@pytest.mark.parametrize('complete', [True, False])
def test_a_declared_pending_flag_polls_info_without_reissuing_stop(rig, monkeypatch, complete):
    """A device with a release protocol says so, and then Core waits for it."""
    _declare_stop_rules({'pending_flags': {'ownership_held': True}})
    calls = []

    async def call(mcp_id, req, timeout_s=None):
        action = req.arguments['action']
        calls.append(action)
        held = not (action == 'info' and complete)
        return {'code': 200, 'data': {'state': 'idle', 'ownership_held': held}}
    monkeypatch.setattr('api.mcp_manage.mcp_call_tool', call)
    result = run(api_config._stop_cards(CARDS[:1]))[0]
    assert result['ok'] is complete
    assert calls[0] == 'stop' and calls.count('stop') == 1 and 'info' in calls
    if not complete:
        assert '停止未确认' in result['error']


def test_a_declared_pending_state_is_honoured(rig, monkeypatch):
    _declare_stop_rules({'pending_states': ['handing_back']})
    seen = []

    async def call(mcp_id, req, timeout_s=None):
        seen.append(req.arguments['action'])
        state = 'handing_back' if req.arguments['action'] == 'stop' else 'idle'
        return {'code': 200, 'data': {'state': state}}
    monkeypatch.setattr('api.mcp_manage.mcp_call_tool', call)
    assert run(api_config._stop_cards(CARDS[:1]))[0]['ok'] is True
    assert seen == ['stop', 'info']


def test_a_declared_failed_state_fails_the_stop(rig, monkeypatch):
    _declare_stop_rules({'failed_states': ['refused']})

    async def call(*args, **kwargs):
        return {'code': 200, 'data': {'state': 'refused', 'error': 'operator override'}}
    monkeypatch.setattr('api.mcp_manage.mcp_call_tool', call)
    result = run(api_config._stop_cards(CARDS[:1]))[0]
    assert result['ok'] is False and 'operator override' in result['error']


@pytest.mark.parametrize('declaration', ['nonsense', None, {'pending_states': 'running'},
                                         {'pending_flags': ['busy']}, {}])
def test_a_malformed_declaration_falls_back_to_the_generic_rules(declaration):
    """A driver cannot break every card's stop by sending junk in `x-stop`."""
    rules = api_config.stop_rules({'inputSchema': {'x-stop': declaration}})
    assert rules == {'failed': api_config._STOP_FAILED_STATES,
                     'pending': api_config._STOP_PENDING_STATES, 'flags': {}}


def test_a_warning_alongside_a_live_state_is_not_a_failure(rig, monkeypatch):
    """`error` decides only when `state` is absent — the rule tool_state_of
    already documents a few hundred lines up, and which an earlier version of
    the stop path contradicted by raising on any `error` key at all."""
    _declare_stop_rules({'pending_states': ['winding_down']})
    replies = iter([{'state': 'winding_down', 'error': 'last frame dropped'},
                    {'state': 'idle'}])

    async def call(*args, **kwargs):
        return {'code': 200, 'data': next(replies)}
    monkeypatch.setattr('api.mcp_manage.mcp_call_tool', call)
    assert run(api_config._stop_cards(CARDS[:1]))[0]['ok'] is True


def test_cards_without_an_mcp_are_skipped(rig):
    results = run(api_config._stop_cards(
        CARDS + [{'id': 'note', 'mcpId': '', 'toolName': ''}]))
    assert len(results) == len(CARDS)


# ── 进度事件 ─────────────────────────────────────────────────────────────────

def test_progress_events_are_only_for_the_stop_button(rig):
    """删卡片触发的清理走同一个函数,但不该在界面上报「设备收尾」。"""
    run(api_config._stop_cards(CARDS))
    assert 'project_stop_item' not in rig.types()
    rig.events = []
    run(api_config._stop_cards(CARDS, progress=True))
    assert rig.types().count('project_stop_item') == len(CARDS)


def test_the_done_event_carries_what_failed(rig):
    rec = rig.install(Recorder(fail_for={'tts'}))
    run(api_config._do_stop_project())
    done = [e for e in rec.events if e['type'] == 'project_stop_done'][-1]
    assert done['payload']['total'] == 3
    assert done['payload']['stopped'] == 2
    assert [f['tool'] for f in done['payload']['failed']] == ['tts']
    assert done['payload']['failed'][0]['card_id'] == 'c-tts', \
        '界面要靠 card_id 做「重试这张」'


def test_begin_event_lists_the_cards_up_front(rig):
    """列表要在收尾开始前就给出来,否则界面只能一项项往上堆,看不出还剩几台。"""
    run(api_config._do_stop_project())
    begin = [e for e in rig.events if e['type'] == 'project_stop_begin'][0]
    assert [c['tool'] for c in begin['payload']['cards']] == \
        [c['toolName'] for c in CARDS]


# ── 在飞守卫 ─────────────────────────────────────────────────────────────────

def test_a_second_stop_does_not_start_a_second_teardown(rig):
    async def scenario():
        rig.install(Recorder(hang_for={'tts'}))
        first = await api_config.api_stop_project()
        assert first['ok'] is True
        assert api_config.teardown_running() is True
        second = await api_config.api_stop_project()
        assert second.get('teardown_running') is True
        task = api_config._stop_teardown_task
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    run(scenario())


def test_the_endpoint_returns_before_the_teardown_finishes(rig):
    """响应只等第 1 段 —— 让它等完收尾,就等于让已经为真的「已停止」被一台坏设备拖着。"""
    async def scenario():
        rig.install(Recorder(hang_for={'tts'}))
        result = await asyncio.wait_for(api_config.api_stop_project(), 1.0)
        assert result['ok'] is True
        assert config_mod.main['core']['project_running'] is False
        assert api_config.teardown_running() is True
        task = api_config._stop_teardown_task
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(scenario())


def test_restart_is_rejected_while_teardown_runs(rig, monkeypatch):
    async def unexpected_start():
        pytest.fail('restart must not issue MCP calls while teardown is running')

    monkeypatch.setattr(api_config, '_do_start_project_impl', unexpected_start)

    async def scenario():
        await api_config.api_stop_project()
        try:
            assert (await api_config.api_start_project()).status_code == 409
            assert await api_config._do_start_project() is False
        finally:
            await api_config._stop_teardown_task
        assert not api_config.teardown_running()

    run(scenario())


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('outcome', ['delivered', 'late', 'lost', 'wrong-session', 'wrong-generation',
                                     'legacy-paused', 'legacy-loading', 'legacy-idle', 'legacy-running',
                                     'missing-session_id', 'missing-generation', 'missing-sync_lease_pending',
                                     'bool-generation', 'int-pending', 'lease-disappeared',
                                     'servo-error', 'servo-unknown', 'servo-timeout',
                                     'interrupt-error', 'interrupt-idle-loading'])
def test_feedback_pair_stops_without_losing_the_terminal(rig, monkeypatch, reverse, outcome):
    vla = {'id': 'paired-vla', 'mcpId': 'actu', 'toolName': 'vla'}
    servo = {'id': 'paired-servo', 'mcpId': 'driver', 'toolName': 'servo'}
    other = {'id': 'unrelated-servo', 'mcpId': 'driver', 'toolName': 'servo'}
    recorder = {'id': 'passive-recorder', 'mcpId': 'trace', 'toolName': 'recorder', 'topicIn': [{'format': '*'}]}
    pair = [servo, vla] if reverse else [vla, servo]
    cards = pair + [other, recorder]
    config_mod.main['canvas_layout'] = {'cards': cards, 'connections': [
        {'fromCardId': vla['id'], 'toCardId': servo['id'], 'format': 'control/joint'},
        {'fromCardId': servo['id'], 'toCardId': vla['id'], 'format': 'state/joint'},
        {'fromCardId': vla['id'], 'toCardId': recorder['id'], 'format': 'control/joint'},
        {'fromCardId': servo['id'], 'toCardId': recorder['id'], 'format': 'state/joint'},
    ]}
    calls = []
    servo_idle = False
    vla_reads_after_idle = 0
    legacy = outcome.startswith('legacy-')
    monkeypatch.setattr(api_config, 'STOP_CARD_TIMEOUT_S', 0.12)
    monkeypatch.setattr(api_config, '_STOP_POLL_INTERVAL_S', 0.005)
    long_timeout = 0.16 if outcome == 'servo-timeout' else 18.0
    if outcome == 'servo-timeout':
        monkeypatch.setattr(api_config, 'STOP_SERVO_TIMEOUT_S', long_timeout, raising=False)

    async def interrupt(mcp_id, tool_name, args):
        assert (mcp_id, tool_name, args) == ('actu', 'vla', {'action': 'interrupt', 'instance_id': vla['id']})
        assert config_mod.main['core']['project_running'] is False
        calls.append((vla['id'], 'interrupt'))
        state = {'interrupt-error': 'error', 'interrupt-idle-loading': 'idle',
                 'legacy-idle': 'idle'}.get(outcome, 'interrupted')
        return {'state': state}

    async def call(mcp_id, req, timeout_s=None):
        nonlocal servo_idle, vla_reads_after_idle
        instance, action = req.arguments['instance_id'], req.arguments['action']
        calls.append((instance, action))
        assert timeout_s == (long_timeout if instance == servo['id'] else 0.12)
        if instance == servo['id']:
            if action == 'stop':
                if outcome == 'servo-timeout':
                    await asyncio.Future()
                data = {'state': 'error', 'message': 'servo refused'} if outcome == 'servo-error' else {'state': 'stopping'}
            else:
                assert action == 'info'
                if outcome == 'servo-unknown':
                    data = {'state': 'unknown'}
                else:
                    servo_idle = True
                    data = {'state': 'idle'}
        elif instance == vla['id'] and action == 'info':
            vla_reads_after_idle += int(servo_idle)
            data = {'state': 'loading' if outcome == 'interrupt-idle-loading' else 'paused',
                    'session_id': 'other' if servo_idle and outcome == 'wrong-session' else 'old',
                    'generation': 2 if servo_idle and outcome == 'wrong-generation' else 1,
                    'sync_lease_pending': not servo_idle or outcome == 'lost' or
                    (outcome == 'late' and vla_reads_after_idle == 1)}
            if legacy:
                data = {'state': outcome.removeprefix('legacy-')}
            elif servo_idle and outcome == 'lease-disappeared':
                data = {'state': 'paused'}
            elif not servo_idle:
                if outcome.startswith('missing-'):
                    del data[outcome.removeprefix('missing-')]
                elif outcome == 'bool-generation':
                    data['generation'] = True
                elif outcome == 'int-pending':
                    data['sync_lease_pending'] = 1
        else:
            assert action == 'stop'
            if instance == vla['id']:
                assert servo_idle
                if not legacy:
                    assert vla_reads_after_idle > (1 if outcome == 'late' else 0)
            data = {'state': 'idle'}
        return {'code': 200, 'data': data}

    monkeypatch.setattr('mcp_client.call_tool_direct', interrupt)
    monkeypatch.setattr('api.mcp_manage.mcp_call_tool', call)
    results = run(api_config._do_stop_project())
    assert [r['card_id'] for r in results] == [c['id'] for c in cards]
    statuses = {r['card_id']: r['ok'] for r in results}
    success = outcome in ('delivered', 'late', 'legacy-paused', 'legacy-loading', 'legacy-idle')
    assert statuses == {vla['id']: success,
                        servo['id']: outcome not in ('servo-error', 'servo-unknown', 'servo-timeout'),
                        other['id']: True, recorder['id']: True}
    assert [action for instance, action in calls if instance == recorder['id']] == ['stop']
    assert calls.index((vla['id'], 'interrupt')) < calls.index((servo['id'], 'stop'))
    if legacy or outcome.startswith('missing-') or outcome in ('bool-generation', 'int-pending'):
        assert calls.count((vla['id'], 'info')) == 1
    if outcome == 'lease-disappeared':
        assert vla_reads_after_idle == 1
    if statuses[servo['id']]:
        assert calls.index((other['id'], 'stop')) < calls.index((servo['id'], 'info'))
        assert calls.index((recorder['id'], 'stop')) < calls.index((servo['id'], 'info'))
    if success:
        assert calls.index((servo['id'], 'info')) < calls.index((vla['id'], 'stop'))
    else:
        assert (vla['id'], 'stop') not in calls
        assert '保留 VLA 回执订阅' in next(r['error'] for r in results if r['card_id'] == vla['id'])
    done = rig.events[-1]
    assert done['type'] == 'project_stop_done'
    assert [item['card_id'] for item in done['payload']['failed']] == [
        c['id'] for c in cards if not statuses[c['id']]]


@pytest.mark.parametrize('via', ['canvas', 'solution', 'current', 'empty', 'keep-vla', 'keep-servo'])
def test_removed_pair_uses_outgoing_layout_with_retained_recorder(rig, monkeypatch, via):
    from api import canvas, solutions

    vla = {'id': 'v', 'mcpId': 'actu', 'toolName': 'vla'}
    servo = {'id': 's', 'mcpId': 'driver', 'toolName': 'servo'}
    tap = {'id': 'r', 'mcpId': 'trace', 'toolName': 'audit_sink', 'topicIn': [{'format': '*'}]}
    cards = [vla, servo, tap]
    config_mod.main['canvas_layout'] = {'cards': cards, 'connections': [
        {'fromCardId': 'v', 'toCardId': 's', 'format': 'control/joint'},
        {'fromCardId': 's', 'toCardId': 'v', 'format': 'state/joint'},
        {'fromCardId': 'v', 'toCardId': 'r', 'format': 'control/joint'},
    ]}
    calls = []

    async def interrupt(mcp_id, tool, args):
        if via in ('canvas', 'solution'):
            assert not config_mod.main['canvas_layout']['connections']  # Already replaced.
        calls.append((tool, args['action']))
        return {'state': 'interrupted'}

    async def call(mcp_id, req, timeout_s=None):
        calls.append((req.tool, req.arguments['action']))
        data = {'state': 'idle'}
        if req.tool == 'vla' and req.arguments['action'] == 'info':
            data.update(state='paused', session_id='old', generation=1,
                        sync_lease_pending=('servo', 'stop') not in calls)
        return {'code': 200, 'data': data}

    monkeypatch.setattr('mcp_client.call_tool_direct', interrupt)
    monkeypatch.setattr('api.mcp_manage.mcp_call_tool', call)
    monkeypatch.setattr(canvas, 'notify_layout_changed', lambda *args: None)
    if via == 'canvas':
        monkeypatch.setattr(canvas, '_editor_session', None)
        monkeypatch.setattr(canvas, '_editor_last_seen', 0)
        assert run(canvas.save_layout(canvas.CanvasLayout(cards=[tap])))['code'] == 200
    elif via == 'solution':
        monkeypatch.setattr(canvas, 'delete_all_tool_configs', lambda: 0)
        run(solutions._apply_canvas({'cards': [dict(tap, deviceRef='d')]}, {'d': 'trace'}))
    elif via == 'empty':
        assert run(api_config.stop_removed_cards(cards, [tap], connections=[])) == 2
        assert sorted(calls) == [('servo', 'stop'), ('vla', 'stop')]
        return
    elif via.startswith('keep-'):
        keep, removed = (vla, servo) if via == 'keep-vla' else (servo, vla)
        assert run(api_config.stop_removed_cards(cards, [tap, keep])) == 1
        assert calls == [(removed['toolName'], 'stop')]
        return
    else:
        assert run(api_config.stop_removed_cards(cards, [tap])) == 2
    assert calls == [('vla', 'interrupt'), ('vla', 'info'), ('servo', 'stop'),
                     ('vla', 'info'), ('vla', 'stop')]
    assert not rig.events
