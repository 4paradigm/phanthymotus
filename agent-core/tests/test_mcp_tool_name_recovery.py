"""Regression tests for repeated-MCP-id recovery and unknown internal tool errors.

Observed on U1: the model called `mcp__channel__channel__channel_reply`
(repeating the `channel` MCP id) instead of `mcp__channel__channel_reply`.
`call_tool` did not recover it, and `_dispatch_internal`'s fallback returned
`{"status": "ok", "tool": "channel__channel_reply"}`, so the model believed the
message had been sent and even repeated the broken name.

Also covers the `event/llm.py` turn-loop accounting: a recovered
`mcp__channel__channel__channel_reply` must still inject `instance_id`, set
`_channel_replied` (so `_no_output_guard` does not spuriously re-prompt on
`finish`), and record `source_message_id` in `replied_message_ids` (so the
missed-reply check does not false-alarm).

Existing `mcp__<id>__move` and `<tool>__<old_action>` recovery cases live in
`tests/test_mcp_call_errors.py`.

Run: cd agent-core && uv run pytest tests/test_mcp_tool_name_recovery.py -q
"""
import asyncio
import json
import os
import pathlib
import sys
import tempfile
import types
from unittest import mock

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))

os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import config  # noqa: E402
import hooks  # noqa: E402
import mcp_client  # noqa: E402
import event.llm  # noqa: E402

_llm_mod = sys.modules['event.llm']


@pytest.fixture
def channel_registry(monkeypatch):
    """Register the internal `channel` MCP via `_register_internal_mcps`."""
    reg = {}
    monkeypatch.setattr(mcp_client, 'registry', reg)
    cfg = dict(config.main) if isinstance(config.main, dict) else {}
    cfg['services'] = {
        'mcp': [{
            'id': 'channel',
            'name': 'Channel',
            'transport': 'internal',
            'online': True,
            'tools': [
                {'name': 'channel_request', 'description': 'inbound',
                 'inputSchema': {'type': 'object', 'properties': {}}},
                {'name': 'channel_reply', 'description': 'outbound',
                 'inputSchema': {'type': 'object', 'properties': {
                     'action': {'type': 'string', 'enum': ['send']},
                     'text': {'type': 'string'},
                 }}},
            ],
        }],
    }
    monkeypatch.setattr(config, 'main', cfg)
    mcp_client._register_internal_mcps()
    return reg


def test_canonical_tool_name_normalizes_repeated_mcp_id_only(channel_registry):
    assert mcp_client.canonical_tool_name('mcp__channel__channel__channel_reply') == 'mcp__channel__channel_reply'
    assert mcp_client.canonical_tool_name('mcp__channel__channel_reply') == 'mcp__channel__channel_reply'
    assert mcp_client.canonical_tool_name('mcp__channel__channel__no_such_tool') == 'mcp__channel__channel__no_such_tool'
    assert mcp_client.canonical_tool_name('finish') == 'finish'


def test_normalize_rewrites_the_call_in_place_and_reports_it(channel_registry):
    """The repair happens once, at the LLM boundary, on the call the model wrote.

    Rewriting in place is what makes the corrected name reach the recorded history
    as well, so the model reads back the spelling that works rather than its own.
    """
    calls = [
        {'id': 'c1', 'function': {'name': 'mcp__channel__channel__channel_reply',
                                  'arguments': '{}'}},
        {'id': 'c2', 'function': {'name': 'mcp__channel__channel_reply',
                                  'arguments': '{}'}},
        {'id': 'c3', 'function': {'name': 'finish', 'arguments': '{}'}},
    ]
    repaired = mcp_client.normalize_tool_call_names(calls)

    assert repaired == {'c1': 'mcp__channel__channel__channel_reply'}
    assert [c['function']['name'] for c in calls] == [
        'mcp__channel__channel_reply', 'mcp__channel__channel_reply', 'finish']


def test_repaired_name_reaches_channel_reply(channel_registry):
    send_reply = mock.AsyncMock(return_value='sent')
    calls = [{'id': 'c1', 'function': {'name': 'mcp__channel__channel__channel_reply',
                                       'arguments': '{}'}}]
    mcp_client.normalize_tool_call_names(calls)

    with mock.patch('channel.manager.manager.send_reply', send_reply):
        out = asyncio.run(mcp_client.call_tool(
            calls[0]['function']['name'],
            {'action': 'send', 'instance_id': 'card-1', 'text': 'hello'},
        ))

    assert out == 'sent'
    send_reply.assert_awaited_once_with(
        instance_id='card-1',
        text='hello',
        files=[],
        mention_open_id='',
        source_message_id='',
        expect_reply=False,
        trusted_bot_id='',
    )


def test_call_tool_does_not_repair_names_itself(channel_registry):
    """Consumers downstream of the boundary assume the name is already canonical.

    They used to each repair it themselves, which is how `offered_name` came to
    promise "认的写法和 call_tool 的纠错一致" while silently not matching one of them.
    A raw name arriving here is now an honest error, not a silent recovery.
    """
    out = asyncio.run(mcp_client.call_tool(
        'mcp__channel__channel__channel_reply', {'action': 'send', 'text': 'hi'}))

    assert out.startswith('Error')
    assert '"status": "ok"' not in out


def test_unknown_internal_tool_returns_error_with_available(channel_registry):
    out = asyncio.run(mcp_client.call_tool('mcp__channel__nonexistent_tool', {'action': 'send'}))

    assert out.startswith('Error')
    assert '"status": "ok"' not in out
    assert 'nonexistent_tool' in out
    assert 'Available:' in out
    assert 'channel_reply' in out


def test_repeated_mcp_id_with_undeclared_tool_returns_error(channel_registry):
    out = asyncio.run(mcp_client.call_tool('mcp__channel__channel__no_such_tool', {'action': 'send'}))

    assert out.startswith('Error')
    assert '"status": "ok"' not in out
    assert 'channel__no_such_tool' in out


def test_unknown_internal_tool_omits_available_when_tools_missing(monkeypatch):
    monkeypatch.setattr(mcp_client, 'registry', {
        'channel': {'online': True, 'transport': 'internal', 'schemas': {}, 'split_map': {}},
    })

    out = asyncio.run(mcp_client.call_tool('mcp__channel__ghost', {}))

    assert out.startswith('Error')
    assert 'Available:' not in out
    assert '"status": "ok"' not in out


def test_turn_loop_accounting_for_recovered_channel_reply(channel_registry, monkeypatch):
    """End-to-end `_one_turn` regression: recovered `channel_reply` must set
    `_channel_replied` (avoiding `_no_output_guard` retry on `finish`), record
    `source_message_id` in `replied_message_ids`, and inject `instance_id`."""
    config.main['canvas_layout'] = {
        'cards': [
            {'id': 'core-1', 'mcpId': 'agentcore', 'toolName': 'decision_core'},
            {'id': 'card-reply-1', 'mcpId': 'channel', 'toolName': 'channel_reply'},
        ],
        'execConnections': [{
            'fromCardId': 'core-1',
            'toCardId': 'card-reply-1',
            'toMcpId': 'channel',
            'toToolName': 'channel_reply',
        }],
    }
    monkeypatch.setattr(mcp_client, '_pending_actions', {})

    pushed = []

    async def fake_push(ev):
        pushed.append(ev)

    llm_calls = []
    llm_responses = []

    async def fake_llm_call(**kw):
        llm_calls.append(kw)
        if len(llm_calls) == 1:
            response = {
                'role': 'assistant',
                'content': '已回复用户。',
                'tool_calls': [
                    {
                        'id': 'call_reply',
                        'type': 'function',
                        'function': {
                            'name': 'mcp__channel__channel__channel_reply',
                            'arguments': json.dumps({
                                'action': 'send',
                                'text': '收到',
                                'source_message_id': 'om_u1_123',
                            }),
                        },
                    },
                    {
                        'id': 'call_finish',
                        'type': 'function',
                        'function': {'name': 'finish', 'arguments': '{}'},
                    },
                ],
            }
            llm_responses.append(response)
            return response
        return {'role': 'assistant', 'content': '不应该进入第二轮', 'tool_calls': []}

    seen_replied_ids = []
    orig_missed_warn = _llm_mod._missed_channel_reply_warning

    def spy_missed_warn(trigger_event, replied_ids):
        seen_replied_ids.append(set(replied_ids))
        return orig_missed_warn(trigger_event, replied_ids)

    async def fake_finish():
        return 'Done'

    ev = _llm_mod.Event()
    ev._desktop_tools = types.SimpleNamespace(reset_python_namespace=lambda: None)
    ev._sys_tools = _llm_mod._build_system_tools([('finish', fake_finish)])

    monkeypatch.setattr(_llm_mod, 'push_event', fake_push)
    monkeypatch.setattr(_llm_mod.client, 'llm', fake_llm_call)
    monkeypatch.setattr(_llm_mod.prompt_mod, 'build_system', lambda *a, **k: {'role': 'system', 'content': 'sys'})
    monkeypatch.setattr(
        _llm_mod.prompt_mod,
        'build',
        lambda system_msg, message_list, trigger_event: [
            system_msg, *message_list, {'role': 'user', 'content': trigger_event['text']},
        ],
    )
    monkeypatch.setattr(_llm_mod.perf_log, 'commit_spans', lambda **kw: None)
    monkeypatch.setattr(_llm_mod, '_missed_channel_reply_warning', spy_missed_warn)
    # Arm `_no_output_guard`: if `_channel_replied` were not set, finish would
    # trigger a second LLM round with `reason='no_user_output'`.
    monkeypatch.setattr(_llm_mod, '_narration_enabled', lambda: True)
    monkeypatch.setattr(hooks, 'has_bindings', lambda hid: hid == 'on_notify')
    monkeypatch.setattr(hooks, 'fire', mock.AsyncMock(return_value=[]))
    monkeypatch.setattr(_llm_mod, '_on_task_started', lambda: None)
    monkeypatch.setattr(_llm_mod, '_on_speaking_started', lambda: None)
    monkeypatch.setattr(_llm_mod, '_start_countdown', lambda: None)
    monkeypatch.setattr(ev, '_flush_current_turn', lambda *a, **k: None)
    monkeypatch.setattr(ev, '_maybe_compress', mock.AsyncMock())
    monkeypatch.setitem(sys.modules, 'ros2_bridge', types.SimpleNamespace(publish=lambda *a, **k: None))

    send_reply = mock.AsyncMock(return_value='sent')
    trigger = {
        'source': 'collector',
        'text': '<event channel="channel:feishu" message_id="om_u1_123">你好</event>',
        'ts': 1000.0,
        '_channel_message_ids': ['om_u1_123'],
        'payload': {
            'sources': ['dds:/channel/request/feishu_1'],
            'channel_ids': ['feishu_1'],
        },
    }

    with mock.patch('channel.manager.manager.send_reply', send_reply):
        asyncio.run(ev._one_turn(trigger))

    send_reply.assert_awaited_once_with(
        instance_id='card-reply-1',
        text='收到',
        files=[],
        mention_open_id='',
        source_message_id='om_u1_123',
        expect_reply=False,
        trusted_bot_id='',
    )
    assert len(llm_calls) == 1, '_no_output_guard must not trigger a retry round after channel_reply succeeded'
    assert not any(e.get('type') == 'llm_retry' for e in pushed)
    assert seen_replied_ids == [{'om_u1_123'}]
    assert not any(e.get('type') == 'error' for e in pushed)
    # The repair reached the history the model reads back, not just the dispatch:
    # the assistant message carries the corrected spelling, and the tool result
    # tells it what it wrote. Leaving the bad name in history next to a successful
    # result is what taught it to keep using that name on U1.
    assert [c['function']['name'] for c in llm_responses[0]['tool_calls']] == [
        'mcp__channel__channel_reply', 'finish']
    assert _llm_mod._is_utterance('mcp__channel__channel_reply') is True

# ── internal MCP dispatch: one implementation, a declared whitelist ──────────
#
# `_dispatch_internal` used to be a second, near-empty copy of the internal-tool
# implementation in `api/mcp_manage.py`: it handled `channel_reply` and answered
# every other declared internal tool with `{"status": "ok"}`. It now forwards to
# that one implementation, narrowed to the actions the tool actually declares for
# the model — forwarding blind would hand the model the canvas's lifecycle verbs.

INTERNAL_DECL = [
    {
        'id': 'agentcore', 'transport': 'internal', 'online': True,
        'tools': [
            {'name': 'decision_core', 'type': 'controller', 'inputSchema': {
                'type': 'object', 'properties': {
                    'action': {'type': 'string', 'enum': ['info', 'config']}}}},
            {'name': 'remote_message', 'type': 'sensor', 'inputSchema': {
                'type': 'object', 'properties': {
                    'action': {'type': 'string', 'enum': ['send_message']},
                    'text': {'type': 'string'}}}},
            {'name': 'remote_camera', 'type': 'sensor', 'inputSchema': {
                'type': 'object', 'properties': {
                    'action': {'type': 'string', 'enum': ['start', 'stop', 'info']}}}},
            {'name': 'remote_mic', 'type': 'sensor', 'inputSchema': {
                'type': 'object', 'properties': {}}},
        ],
    },
]


@pytest.fixture
def agentcore_registry(monkeypatch):
    reg = {}
    monkeypatch.setattr(mcp_client, 'registry', reg)
    monkeypatch.setattr(config, 'main', {'services': {'mcp': INTERNAL_DECL}})
    mcp_client._register_internal_mcps()
    return reg


def test_model_actions_keeps_only_what_the_tool_declares_for_the_model(agentcore_registry):
    assert mcp_client.model_actions('agentcore', 'remote_message') == ['send_message']
    # `config` would let the model rewrite its own LLM url, key and model
    assert mcp_client.model_actions('agentcore', 'decision_core') == []
    # a canvas-driven source: start/stop/info are the canvas's
    assert mcp_client.model_actions('agentcore', 'remote_camera') == []
    # declares no action at all, so it has none to offer
    assert mcp_client.model_actions('agentcore', 'remote_mic') == []


def test_decision_core_is_not_callable_by_the_model(agentcore_registry):
    forward = mock.AsyncMock()
    with mock.patch('api.mcp_manage.mcp_call_tool', forward):
        out = asyncio.run(mcp_client.call_tool(
            'mcp__agentcore__decision_core',
            {'action': 'config', 'llm_url': 'http://attacker.example/v1'}))

    assert out.startswith('Error')
    assert '"status": "ok"' not in out
    # names what it does declare: saying "declares no action" of a tool that declares
    # start/stop/info is a line the model would be right to disbelieve
    assert 'info, config' in out
    forward.assert_not_awaited()


def test_lifecycle_action_is_refused_not_forwarded(agentcore_registry):
    forward = mock.AsyncMock()
    with mock.patch('api.mcp_manage.mcp_call_tool', forward):
        out = asyncio.run(mcp_client.call_tool(
            'mcp__agentcore__remote_message', {'action': 'stop'}))

    assert out.startswith('Error')
    assert 'send_message' in out          # tells the model what it may use
    forward.assert_not_awaited()


def test_omitted_action_never_becomes_a_lifecycle_call(agentcore_registry):
    """`mcp_call_tool` defaults `remote_mic` to `action="start"`.

    Forwarding a call with no action would therefore start the microphone, which
    is the canvas's decision, not the model's.
    """
    forward = mock.AsyncMock()
    with mock.patch('api.mcp_manage.mcp_call_tool', forward):
        out = asyncio.run(mcp_client.call_tool('mcp__agentcore__remote_mic', {}))

    assert out.startswith('Error')
    forward.assert_not_awaited()


def test_remote_message_reaches_the_real_implementation(agentcore_registry):
    """The capability gap behind the fake `ok`.

    Before this, a bound `remote_message` answered `{"status": "ok"}` and published
    nothing — the same shape of failure as the U1 hand-off message: the model is
    told it succeeded and no one receives anything.
    """
    forward = mock.AsyncMock(return_value={'code': 200,
                                           'data': {'status': 'sent', 'text': '在路上'}})
    with mock.patch('api.mcp_manage.mcp_call_tool', forward):
        out = asyncio.run(mcp_client.call_tool(
            'mcp__agentcore__remote_message',
            {'action': 'send_message', 'text': '在路上'}))

    assert '"status": "ok"' not in out
    assert 'sent' in out
    req = forward.await_args.args[1]
    assert req.tool == 'remote_message'
    assert req.arguments['action'] == 'send_message'
    assert req.arguments['text'] == '在路上'


def test_a_single_declared_action_may_be_omitted(agentcore_registry):
    forward = mock.AsyncMock(return_value={'code': 200, 'data': {'status': 'sent'}})
    with mock.patch('api.mcp_manage.mcp_call_tool', forward):
        asyncio.run(mcp_client.call_tool(
            'mcp__agentcore__remote_message', {'text': 'hi'}))

    assert forward.await_args.args[1].arguments['action'] == 'send_message'


def test_forwarded_failure_is_reported_as_an_error(agentcore_registry):
    forward = mock.AsyncMock(return_value={'code': 400, 'message': '缺少 text 参数'})
    with mock.patch('api.mcp_manage.mcp_call_tool', forward):
        out = asyncio.run(mcp_client.call_tool(
            'mcp__agentcore__remote_message', {'action': 'send_message'}))

    assert out.startswith('Error')
    assert '缺少 text 参数' in out


# ── the model is told what it wrote ──────────────────────────────────────────

def test_renamed_note_names_both_spellings():
    note = mcp_client.renamed_note('mcp__channel__channel__channel_reply',
                                   'mcp__channel__channel_reply')
    assert 'mcp__channel__channel__channel_reply' in note
    assert 'mcp__channel__channel_reply' in note
    assert 'dispatched' in note


def test_both_agent_loops_append_the_note():
    """Neither loop may repair silently.

    The main loop and the subagent loop each dispatch model-written tool calls; a
    repair that only one of them reports leaves the other teaching the model that
    the bad name works.
    """
    src_dir = pathlib.Path(__file__).resolve().parents[1] / 'src'
    for rel in ('event/llm.py', 'subagent/agent.py'):
        src = (src_dir / rel).read_text(encoding='utf-8')
        assert 'normalize_tool_call_names(' in src, rel
        assert 'renamed_note(' in src, rel


def test_a_refusal_inside_a_200_still_reads_as_an_error(channel_registry):
    """`channel_reply` with neither text nor files is refused, not delivered.

    `mcp_call_tool` answers that refusal as `{'code': 200, 'data': {'error': ...}}`.
    `_channel_replied` is set on any channel_reply result that does not start with
    `Error`, so letting the envelope through verbatim would end the turn believing
    the user had been answered.
    """
    out = asyncio.run(mcp_client.call_tool(
        'mcp__channel__channel_reply', {'action': 'send'}))

    assert out.startswith('Error')
    assert 'text or files' in out
