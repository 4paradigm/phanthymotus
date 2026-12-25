"""Exercise one real decision turn with offline LLM, MCP and ROS stand-ins."""

import asyncio
import importlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


OBSERVE = 'mcp__fake__vision_pick_and_drop__observe'
READ = 'mcp__fake__read'
STATUS = 'mcp__fake__status'


@pytest.fixture
def rig(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # _one_turn writes request logs relative to cwd
    llm = importlib.import_module('event.llm')  # event.llm attribute is a singleton
    monkeypatch.setattr(llm.config, 'DB_PATH', str(tmp_path / 'test.db'))
    monkeypatch.setattr(llm.config, 'main', {})
    monkeypatch.setattr(llm.mcp_client, 'registry', {'fake': {
        'online': True,
        'schemas': {n: {'name': n} for n in (OBSERVE, READ, STATUS)},
        'tool_meta': {OBSERVE: {'type': 'processor'}, READ: {'type': 'resource'},
                      STATUS: {'type': 'sensor'}},
        'tool_groups': {'vision_pick_and_drop': [OBSERVE]},
        'split_map': {OBSERVE: {'tool': 'vision_pick_and_drop', 'action': 'observe'}},
    }})
    # Keep production system-tool registration, but don't start clients or restore work.
    monkeypatch.setattr(llm.mcp_client, 'init_all', AsyncMock())
    monkeypatch.setattr('subagent.SubagentManager.start', AsyncMock())
    monkeypatch.setattr('subagent._manager_instance', None)
    monkeypatch.setattr('task_store._tasks', {})
    monkeypatch.setattr('chat_history.get_last_session_turns', lambda **kw: None)
    monkeypatch.setattr(llm, '_event_instance', None)
    agent = asyncio.run(llm.Event().__aenter__())

    mcp = AsyncMock(return_value='offline MCP result')
    barrier = AsyncMock(return_value={'status': 'no_pending'})
    flag = Mock(wraps=llm.mcp_client.take_parallel_flag)
    monkeypatch.setattr(llm.mcp_client, 'call_tool', mcp)
    monkeypatch.setattr(llm.mcp_client, 'take_parallel_flag', flag)
    monkeypatch.setattr(llm.mcp_client, '_pending_actions', {})
    monkeypatch.setattr(llm, '_acp_barrier', barrier)
    monkeypatch.setattr(llm, 'push_event', AsyncMock())
    monkeypatch.setattr('hooks.fire', AsyncMock(return_value=[]))
    monkeypatch.setattr('ros2_bridge.publish', Mock())
    monkeypatch.setattr(llm, '_start_countdown', Mock())
    monkeypatch.setattr(llm.prompt_mod, 'build_system', lambda *_: {'role': 'system', 'content': ''})
    monkeypatch.setattr(llm.prompt_mod, '_env_dynamic', lambda: '')
    monkeypatch.setattr(llm.collector, '_steering_queue', asyncio.Queue())
    cancel = asyncio.Event()
    advertised = set()

    async def dispatch(name, *, bound=(), args=None, viewer=False, precancel=False):
        llm.config.main['canvas_layout'] = {
            'cards': [{'id': 'core', 'mcpId': 'agentcore'}],
            'execConnections': [{'fromCardId': 'core', 'toMcpId': 'fake',
                                 'toToolName': n.split('__')[2], 'toCardId': 'instance'}
                                for n in bound],
        }
        replies = iter([{'role': 'assistant', 'tool_calls': [{
            'id': 'call-17', 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(args or {})},
        }]}, {'role': 'assistant', 'content': ''}])

        async def model(**request):
            advertised.update(t['function']['name'] for t in request['tool_list'])
            if precancel:
                cancel.set()  # response races stop, after the pre-LLM checkpoint
            return next(replies)

        monkeypatch.setattr(llm.client, 'call', model)
        try:
            await agent._one_turn({'source': 'test', 'text': 'offline', 'ts': 1.0,
                                   '_viewer_channel_event': viewer}, cancel_event=cancel)
        except llm.TurnCancelled:
            assert cancel.is_set()
        else:
            assert not cancel.is_set(), 'cancelled turn reported normal completion'
        result, = (m for m in agent._current_turn if m['role'] == 'tool')
        assert result['tool_call_id'] == 'call-17'
        return result['content']

    return SimpleNamespace(dispatch=dispatch, llm=llm, agent=agent, mcp=mcp, flag=flag,
                           barrier=barrier, cancel=cancel, advertised=advertised)


@pytest.mark.parametrize(('name', 'bound', 'viewer'), [
    (OBSERVE, (STATUS, READ), False), (OBSERVE, (), False),
    (STATUS, (), True),  # read-only tools pass the viewer gate, not the canvas gate
])
def test_unbound_tool_never_reaches_mcp(rig, name, bound, viewer):
    error = asyncio.run(rig.dispatch(name, bound=bound, viewer=viewer))
    assert name not in rig.advertised
    assert name in error and 'not bound to decision_core' in error
    available = ', '.join(sorted(bound)) or 'none'
    assert f'available MCP tools: {available}' in error
    rig.flag.assert_not_called()
    rig.barrier.assert_not_awaited()
    rig.mcp.assert_not_awaited()


def test_bound_tool_reaches_the_canvas_instance(rig):
    assert asyncio.run(rig.dispatch(OBSERVE, bound=[OBSERVE])) == 'offline MCP result'
    assert OBSERVE in rig.advertised
    rig.mcp.assert_awaited_once()
    name, args = rig.mcp.await_args.args
    assert name == OBSERVE and args['instance_id'] == 'instance'


def test_registered_bash_still_dispatches_without_canvas_bindings(rig, tmp_path):
    args = {'command': 'printf offline', 'timeout': 5, 'cwd': str(tmp_path)}
    assert asyncio.run(rig.dispatch('Bash', args=args)) == 'offline'
    assert 'Bash' in rig.advertised
    rig.mcp.assert_not_awaited()


def assert_cancelled(content, name):
    result = json.loads(content)
    assert result['tool'] == name and result['status'] == 'not_dispatched'
    assert result['dispatched'] is False and '打断' in result['error']
    assert not result.get('retry')


@pytest.mark.parametrize('name', ['Bash', OBSERVE])
@pytest.mark.parametrize('when', ['model-return', 'dispatch-notification'])
def test_cancel_before_dispatch_prevents_calls(rig, name, when, monkeypatch):
    bash = AsyncMock()
    monkeypatch.setitem(rig.agent._sys_tools['Bash'], 'object', bash)

    async def notify(event):
        if event['type'] == 'mcp_call' and when == 'dispatch-notification':
            asyncio.get_running_loop().call_soon(rig.cancel.set)
            await asyncio.sleep(0)

    rig.llm.push_event.side_effect = notify
    content = asyncio.run(rig.dispatch(name, bound=[OBSERVE], precancel=when == 'model-return'))
    assert_cancelled(content, name)
    bash.assert_not_awaited()
    rig.barrier.assert_not_awaited()
    rig.mcp.assert_not_awaited()


@pytest.mark.parametrize('name', ['finish', OBSERVE])
def test_cancel_during_barrier_wins_over_no_pending(rig, name, monkeypatch):
    entered = asyncio.Event()
    finish = AsyncMock()
    monkeypatch.setitem(rig.agent._sys_tools['finish'], 'object', finish)

    async def wait_for_stop(tool, cancel_event, **kwargs):
        assert tool == name
        entered.set()
        await cancel_event.wait()
        return {'status': 'no_pending'}  # resource cleared while this turn was stopped

    rig.barrier.side_effect = wait_for_stop

    async def scenario():
        turn = asyncio.create_task(rig.dispatch(name, bound=[OBSERVE]))
        await asyncio.wait_for(entered.wait(), 2)
        rig.cancel.set()
        return await asyncio.wait_for(turn, 2)

    assert_cancelled(asyncio.run(scenario()), name)
    finish.assert_not_awaited()
    rig.mcp.assert_not_awaited()
