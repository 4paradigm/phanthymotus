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
                {'name': 'channel_request', 'description': 'inbound', 'inputSchema': {'type': 'object', 'properties': {}}},
                {'name': 'channel_reply', 'description': 'outbound', 'inputSchema': {'type': 'object', 'properties': {}}},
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


def test_repeated_mcp_id_recovers_to_channel_reply(channel_registry, capsys):
    assert 'channel_reply' in channel_registry['channel']['tools']
    send_reply = mock.AsyncMock(return_value='sent')

    with mock.patch('channel.manager.manager.send_reply', send_reply):
        out = asyncio.run(mcp_client.call_tool(
            'mcp__channel__channel__channel_reply',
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
    captured = capsys.readouterr().out
    assert 'resolved to channel_reply; the model repeated the MCP id' in captured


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

    async def fake_llm_call(**kw):
        llm_calls.append(kw)
        if len(llm_calls) == 1:
            return {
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
    assert _llm_mod._is_utterance('mcp__channel__channel__channel_reply') is True