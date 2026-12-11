"""Regression tests for repeated-MCP-id recovery and unknown internal tool errors.

Observed on U1: the model called `mcp__channel__channel__channel_reply`
(repeating the `channel` MCP id) instead of `mcp__channel__channel_reply`.
`call_tool` did not recover it, and `_dispatch_internal`'s fallback returned
`{"status": "ok", "tool": "channel__channel_reply"}`, so the model believed the
message had been sent and even repeated the broken name.

Existing `mcp__<id>__move` and `<tool>__<old_action>` recovery cases live in
`tests/test_mcp_call_errors.py`.

Run: cd agent-core && uv run pytest tests/test_mcp_tool_name_recovery.py -q
"""
import asyncio
import os
import pathlib
import sys
import tempfile
from unittest import mock

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))

os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import config  # noqa: E402
import mcp_client  # noqa: E402


@pytest.fixture
def channel_registry(monkeypatch):
    """Register the internal `channel` MCP via `_register_internal_mcps`."""
    reg = {}
    monkeypatch.setattr(mcp_client, 'registry', reg)
    monkeypatch.setitem(config.main, 'services', {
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
    })
    mcp_client._register_internal_mcps()
    return reg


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