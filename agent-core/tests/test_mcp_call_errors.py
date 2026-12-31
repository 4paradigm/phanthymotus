"""Regression: an MCP JSON-RPC error must reach the model, not become `"{}"`.

Observed on R1 2026-08-19. The model called `mcp__mcp-1782801833__move`, but the
real name of a split tool has four segments — `mcp__mcp-1782801833__loco__move`.
The three-segment fallback took `tool_name='move'` and injected no `action`, so
the driver correctly answered `-32601 Unknown tool: move`… and `_jrpc` dropped
the `error` object, `call_tool` stringified `{}`, and the transcript showed
`← "{}"`. The model read that as success, said "好的，我要转身了", called
stop_move, and finished. The robot never moved, and when told so it retried the
identical bad call because nothing said it had failed.

Run: cd agent-core && python3 -m pytest tests/test_mcp_call_errors.py
"""
import asyncio
import json
import os
import pathlib
import sys
import tempfile

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))

os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import mcp_client  # noqa: E402

MCP_ID = 'mcp-1782801833'
LOCO_MOVE = f'mcp__{MCP_ID}__loco__move'


@pytest.fixture
def r1_registry(monkeypatch):
    """A registry shaped like R1's: `loco` split into move / stop_move."""
    split_map = {
        LOCO_MOVE: {'tool': 'loco', 'action': 'move'},
        f'mcp__{MCP_ID}__loco__stop_move': {'tool': 'loco', 'action': 'stop_move'},
    }
    reg = {MCP_ID: {
        'url': 'http://localhost:15702/mcp',
        'tools': ['loco', 'switch_mode', 'arm'],
        'split_map': split_map,
        'tool_meta': {LOCO_MOVE: {'type': 'actuator'}},
        'schemas': {}, 'input_schemas': {}, 'tool_groups': {},
    }}
    monkeypatch.setattr(mcp_client, 'registry', reg)
    return reg


def _stub_jrpc(monkeypatch, response, seen):
    async def fake(session, url, method, params, req_id=1):
        seen.append(params)
        return response
    monkeypatch.setattr(mcp_client, '_jrpc', fake)


def test_jrpc_error_is_surfaced_not_swallowed(r1_registry, monkeypatch):
    seen = []
    _stub_jrpc(monkeypatch, {mcp_client.JRPC_ERROR_KEY:
                             {'code': -32601, 'message': 'Unknown tool: move'}}, seen)

    out = asyncio.run(mcp_client.call_tool(LOCO_MOVE, {'vyaw': 1.5}))

    assert isinstance(out, mcp_client.ToolCallError)
    assert out != '{}', 'the exact symptom: an error rendered as an empty result'
    assert 'Unknown tool: move' in out
    assert '-32601' in out
    assert '未执行任何动作' in out, 'the model must be told nothing happened'


def test_unknown_tool_error_lists_the_valid_names(r1_registry, monkeypatch):
    seen = []
    _stub_jrpc(monkeypatch, {mcp_client.JRPC_ERROR_KEY:
                             {'code': -32601, 'message': 'Unknown tool: move'}}, seen)

    out = asyncio.run(mcp_client.call_tool(LOCO_MOVE, {}))

    assert isinstance(out, mcp_client.ToolCallError)
    assert LOCO_MOVE in out, 'so the model can correct itself instead of retrying blind'


def test_three_segment_name_resolves_to_the_split_tool(r1_registry, monkeypatch):
    """`mcp__<id>__move` → tool `loco`, action `move`, with `action` injected."""
    seen = []
    _stub_jrpc(monkeypatch, {'content': [{'type': 'text', 'text': '{"ret": 0}'}]}, seen)

    out = asyncio.run(mcp_client.call_tool(f'mcp__{MCP_ID}__move', {'vyaw': 1.5}))

    assert seen, 'the call must actually be dispatched'
    assert seen[0]['name'] == 'loco', 'previously sent name="move", which no driver has'
    assert seen[0]['arguments']['action'] == 'move', 'action was previously not injected'
    assert seen[0]['arguments']['vyaw'] == 1.5
    assert not isinstance(out, mcp_client.ToolCallError)
    assert '{"ret": 0}' in out


def test_ambiguous_short_name_is_refused_with_the_options(monkeypatch):
    """Two tools sharing an action name must not be guessed between."""
    reg = {MCP_ID: {
        'url': 'http://x', 'tools': ['loco', 'arm'],
        'split_map': {
            f'mcp__{MCP_ID}__loco__stop': {'tool': 'loco', 'action': 'stop'},
            f'mcp__{MCP_ID}__arm__stop':  {'tool': 'arm',  'action': 'stop'},
        },
        'tool_meta': {}, 'schemas': {}, 'input_schemas': {}, 'tool_groups': {},
    }}
    monkeypatch.setattr(mcp_client, 'registry', reg)
    called = []
    _stub_jrpc(monkeypatch, {'content': []}, called)

    out = asyncio.run(mcp_client.call_tool(f'mcp__{MCP_ID}__stop', {}))

    assert isinstance(out, mcp_client.ToolCallError)
    assert not called, 'must not pick one of two tools at random'
    assert '不明确' in out
    assert f'mcp__{MCP_ID}__loco__stop' in out and f'mcp__{MCP_ID}__arm__stop' in out


def test_a_stale_action_name_is_passed_to_the_card_to_resolve(monkeypatch):
    """A **renamed** action, seen from here.

    A card's declaration is re-read only when a browser pings
    `/api/mcp/{id}/ping` — there is no backend timer — so after a card is
    redeployed the model can hold the previous action names for an arbitrarily
    long time. Every call it then makes keeps the tool segment but names an
    action that is no longer in `split_map`, so nothing injected `action` and the
    literal `<tool>__<old_action>` went out as the tool name.

    Measured on Orin5 2026-10-17: `phanthy_music__play` after `play` became
    `play_music`, answered `-32603 Tool phanthy_music__play does not handle
    action None`. The card's own `ALIAS_ACTIONS` could have resolved `play`, but
    it never saw it — aliases are undeclared, so they are absent from
    `x-action-params` and therefore from `split_map`.

    Splitting on the last `__` hands the decision to the card, the only party
    that knows its own aliases.
    """
    reg = {MCP_ID: {
        'url': 'http://x', 'tools': ['phanthy_music'],
        'split_map': {
            f'mcp__{MCP_ID}__phanthy_music__play_music':
                {'tool': 'phanthy_music', 'action': 'play_music'},
        },
        'tool_meta': {}, 'schemas': {}, 'input_schemas': {}, 'tool_groups': {},
    }}
    monkeypatch.setattr(mcp_client, 'registry', reg)
    seen = []
    _stub_jrpc(monkeypatch, {'content': [{'type': 'text', 'text': '{"ok": 1}'}]}, seen)

    out = asyncio.run(mcp_client.call_tool(
        f'mcp__{MCP_ID}__phanthy_music__play', {'query': 'ASMR'}))

    assert seen, 'the call must actually be dispatched'
    assert seen[0]['name'] == 'phanthy_music', \
        'previously sent name="phanthy_music__play", which no card has'
    assert seen[0]['arguments']['action'] == 'play', \
        'the old action must reach the card so its alias table can resolve it'
    assert seen[0]['arguments']['query'] == 'ASMR'
    assert '{"ok": 1}' in out


def test_a_stale_name_for_an_unknown_tool_is_still_refused(monkeypatch):
    """The recovery must not invent a tool. Only the *action* is in doubt."""
    reg = {MCP_ID: {
        'url': 'http://x', 'tools': ['phanthy_music'],
        'split_map': {}, 'tool_meta': {}, 'schemas': {},
        'input_schemas': {}, 'tool_groups': {},
    }}
    monkeypatch.setattr(mcp_client, 'registry', reg)
    seen = []
    _stub_jrpc(monkeypatch, {mcp_client.JRPC_ERROR_KEY:
                             {'code': -32601, 'message': 'Unknown tool'}}, seen)

    out = asyncio.run(mcp_client.call_tool(f'mcp__{MCP_ID}__no_such_card__play', {}))

    # Dispatched unchanged — the card does not exist, so there is nothing to
    # resolve and the driver's own "Unknown tool" is the honest answer.
    assert isinstance(out, mcp_client.ToolCallError)
    assert seen[0]['name'] == 'no_such_card__play'
    assert '-32601' in out


@pytest.mark.parametrize('suffix, args', [
    ('vla', {'action': 'reset_sync'}),
    ('vla__reset_sync', {}),
    ('vla_reset_sync', {}),
    ('vla_info', {'action': 'reset_sync'}),
])
@pytest.mark.parametrize('transport', ['http', 'peer'])
def test_model_cannot_send_operator_reset(monkeypatch, suffix, args, transport):
    from peer import mcp_bridge

    monkeypatch.setattr(mcp_client, 'registry', {
        MCP_ID: {'url': 'http://127.0.0.1:1/mcp', 'tools': ['vla'], 'transport': transport},
    })
    seen = []
    _stub_jrpc(monkeypatch, {'content': []}, seen)

    async def relay(*params):
        seen.append(params)
        return 'relayed'

    monkeypatch.setattr(mcp_bridge, 'call', relay)
    result = asyncio.run(mcp_client.call_tool(f'mcp__{MCP_ID}__{suffix}', args))
    assert seen == []
    assert '操作员' in result


@pytest.mark.parametrize('tool, action', [('vla', 'reset_sync'), ('vla', 'start'), ('other', 'reset_sync')])
def test_dashboard_skips_config_replay_only_for_vla_reset(monkeypatch, tool, action):
    from api import mcp_manage

    calls = []

    class Response:
        def __await__(self):
            async def response():
                return self
            return response().__await__()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def json(self, **kwargs):
            return {'result': {'content': [{'type': 'text', 'text': json.dumps({'state': 'paused'})}]}}

    class Session(Response):
        def post(self, url, *, json, headers):
            if json['method'] == 'tools/call':
                calls.append(json['params'])
            return Response()

    monkeypatch.setattr(mcp_manage.aiohttp, 'ClientSession', lambda **kwargs: Session())
    monkeypatch.setattr(mcp_manage.config, 'main', {
        'services': {'mcp': [{'id': MCP_ID, 'url': 'http://127.0.0.1:1/mcp', 'tools': [
            {'name': tool, 'configSchema': {'properties': {'topic': {'scope': 'instance'}}}},
        ]}]},
        f'tool_config:{MCP_ID}:{tool}:card-id': {'topic': '/saved/topic'},
    })
    args = {'action': action, 'instance_id': 'card-id', **({'confirm_stopped': True} if action == 'reset_sync' else {})}
    result = asyncio.run(mcp_manage.mcp_call_tool(MCP_ID, mcp_manage.MCPCallRequest(tool=tool, arguments=args)))
    assert result['code'] == 200
    assert calls[-1] == {'name': tool, 'arguments': args}
    if (tool, action) == ('vla', 'reset_sync'):
        assert len(calls) == 1
    else:
        assert calls[:-1] == [{'name': tool, 'arguments': {
            'action': 'config', 'instance_id': 'card-id', 'topic': '/saved/topic',
        }}]


@pytest.mark.parametrize('mode', ['replay', 'default', 'running', 'non-info', 'rpc-error', 'timeout', 'starts'])
def test_dashboard_info_replays_only_persisted_config_while_stopped(monkeypatch, tmp_path, caplog, capsys, mode):
    from api import mcp_manage

    cfg = mcp_manage.config
    monkeypatch.setattr(cfg, 'DB_PATH', str(tmp_path / 'replay.sqlite'))
    url = 'http://fixture.invalid/mcp'
    cfg.main['core'] = {'project_running': mode == 'running'}
    cfg.main['services'] = {'mcp': [{'id': MCP_ID, 'url': url, 'tools': [{
        'name': 'preview', 'configSchema': {'required': ['unsaved'], 'properties': {
            'api_key': {}, 'device_path': {}, 'unsaved': {}, 'channel': {'scope': 'instance'},
        }},
    }]}]}
    key = f'tool_config:{MCP_ID}:preview'
    saved = {'api_key': 'fixture-saved-key', 'device_path': '/dev/fixture-saved'}
    cfg.main[key] = {**saved, 'retired': 'ignore unknown schema key'}
    cfg.main[key + ':card-id'] = {'channel': 'fixture-saved-channel'}
    cfg.main[key + ':different-card'] = {'channel': 'different-channel'}
    cfg.main[f'tool_config:{MCP_ID}:other'] = {'api_key': 'different-tool-key'}
    cfg.main['tool_config:other:preview'] = {'api_key': 'different-target-key'}
    calls = []
    info_content = [{'type': 'text', 'text': '{"state":"idle"}'}]
    echo = {'error': {'message': 'remote replay failed: ' + saved['api_key']}}

    class Response:
        def __init__(self, data=None, error=None):
            self.data, self.error = data, error

        def __await__(self):
            return self.__aenter__().__await__()

        async def __aenter__(self):
            if self.error:
                raise self.error
            return self

        async def __aexit__(self, *exc):
            pass

        async def json(self, **kwargs):
            return self.data

    class Session(Response):
        def post(self, target_url, *, json, headers, **kwargs):
            assert target_url == url
            assert headers['Content-Type'] == 'application/json'
            if json['method'] == 'initialize':
                return Response()
            params = json['params']
            assert params['name'] == 'preview'
            args = params['arguments']
            calls.append(args)
            if args['action'] != 'config':
                return Response({'result': {'content': info_content}})
            assert kwargs.get('allow_redirects') is False
            assert 0 < kwargs['timeout'].total <= 2
            if 'instance_id' not in args:
                if mode == 'timeout':
                    return Response(error=TimeoutError(saved['api_key']))
                if mode == 'rpc-error':
                    return Response(echo)
                if mode == 'starts':
                    cfg.main['core'] = {'project_running': True}
            return Response({'result': {'content': [{'type': 'text', 'text': str(args)}]}})

    monkeypatch.setattr(mcp_manage.aiohttp, 'ClientSession', lambda **kwargs: Session())
    args = {'action': 'stop' if mode == 'non-info' else 'info', 'instance_id': 'card-id',
            'api_key': 'fixture-browser-key', 'device_path': '/dev/fixture-browser', 'channel': 'fixture-browser'}
    request = mcp_manage.MCPCallRequest(tool='preview', arguments=args,
                                        **({} if mode == 'default' else {'replay_config': True}))
    reply = asyncio.run(mcp_manage.mcp_call_tool(MCP_ID, request))
    assert reply == {'code': 200, 'data': info_content}
    expected = []
    if mode in ('replay', 'rpc-error', 'timeout', 'starts'):
        expected.append({'action': 'config', **saved})
        if mode != 'starts':
            expected.append({'action': 'config', 'instance_id': 'card-id', 'channel': 'fixture-saved-channel'})
    assert calls == [*expected, args]
    out = capsys.readouterr()
    assert saved['api_key'] not in str(reply) + caplog.text + out.out + out.err


def test_successful_call_is_unchanged(r1_registry, monkeypatch):
    seen = []
    _stub_jrpc(monkeypatch, {'content': [{'type': 'text',
                                          'text': '{"ret": 0, "vyaw": 1.5}'}]}, seen)

    out = asyncio.run(mcp_client.call_tool(LOCO_MOVE, {'vyaw': 1.5}))

    assert not isinstance(out, mcp_client.ToolCallError)
    assert out == '{"ret": 0, "vyaw": 1.5}'
    assert seen[0]['arguments']['action'] == 'move'


def test_empty_result_without_an_error_still_stringifies(r1_registry, monkeypatch):
    """A driver legitimately returning no content keeps its old behaviour."""
    seen = []
    _stub_jrpc(monkeypatch, {}, seen)

    out = asyncio.run(mcp_client.call_tool(LOCO_MOVE, {}))

    assert not isinstance(out, mcp_client.ToolCallError)
    assert out == '{}'
