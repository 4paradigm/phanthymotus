import pytest

import config
import mcp_client
from api.mcp_manage import MCPCallRequest, mcp_call_tool
from canvas_binding import bound_libraries, is_bound


@pytest.fixture
def layout(monkeypatch):
    cards = [
        {'id': 'web', 'mcpId': 'agentcore', 'toolName': 'remote_message',
         'topicOut': [{'topic': '/remote_control/message'}]},
        {'id': 'mic', 'mcpId': 'perception', 'toolName': 'asr'},
        {'id': 'core', 'mcpId': 'agentcore', 'toolName': 'decision_core'},
        {'id': 'hotel', 'mcpId': 'agentcore', 'toolName': 'rag'},
    ]
    layout = {
        'cards': cards,
        'connections': [
            {'fromCardId': 'web', 'fromPortIdx': '0', 'toCardId': 'core'},
            {'fromCardId': 'mic', 'fromTopic': '/asr', 'toCardId': 'core'},
        ],
        'execConnections': [{'fromCardId': 'core', 'toCardId': 'hotel',
                             'toMcpId': 'agentcore', 'toToolName': 'rag'}],
    }
    monkeypatch.setattr(config, 'main', {'canvas_layout': layout})
    return layout


def test_only_enabled_libraries_on_one_unambiguous_core(layout):
    batch = ['dds:/remote_control/message', 'dds:/asr']
    assert bound_libraries(batch) == ('hotel',)
    assert not bound_libraries(batch + ['dds:/unwired'])
    config.main['tool_config:agentcore:rag:hotel'] = {'enabled': False}
    assert not bound_libraries(batch)
    config.main['tool_config:agentcore:rag:hotel'] = {'enabled': True}
    layout['cards'].append({'id': 'second', 'mcpId': 'agentcore', 'toolName': 'decision_core'})
    layout['connections'][1]['toCardId'] = 'second'
    assert not bound_libraries(batch)
    assert not bound_libraries(['dds:/asr'])
    assert bound_libraries(batch[:1]) == ('hotel',)
    layout['execConnections'].clear()
    assert not bound_libraries(batch[:1])


def test_only_the_core_can_authorize_tools(layout, monkeypatch):
    from event import llm
    name = 'mcp__device__read'
    monkeypatch.setattr(mcp_client, 'registry', {'device': {
        'online': True, 'schemas': {name: {'name': name, 'parameters': {}}},
    }})
    link = {'toMcpId': 'device', 'toToolName': 'read'}
    layout['execConnections'].append(link)
    for source in ('web', 'hotel', 'core'):
        link['fromCardId'] = source
        assert is_bound(name) == (source == 'core')
        assert bool(llm._get_bound_tool_schemas()) == (source == 'core')


async def test_resource_does_not_subscribe_or_dispatch_as_a_model_tool(layout, monkeypatch):
    from event import llm
    monkeypatch.setattr(mcp_client, 'registry', {'agentcore': {
        'transport': 'internal', 'online': True,
        'schemas': {'mcp__agentcore__rag': {'name': 'mcp__agentcore__rag'}},
        'input_schemas': {'mcp__agentcore__rag': {'properties': {
            'action': {'enum': ['start', 'stop', 'info', 'config']},
        }}},
    }})
    for action in ('config', 'start', 'info', 'stop'):
        req = MCPCallRequest(tool='rag', arguments={'action': action, 'instance_id': 'hotel'})
        result = await mcp_call_tool('agentcore', req)
        assert result['code'] == 200
        assert not result['data']['topic_out']
    assert not mcp_client.model_actions('agentcore', 'rag')
    assert not llm._get_bound_tool_schemas()
