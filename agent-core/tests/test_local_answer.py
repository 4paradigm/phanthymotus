import json
import sqlite3
from importlib import import_module
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

import collector
import config
import ros2_bridge
from knowledge import KnowledgeStore

llm = import_module('event.llm')


@pytest.fixture
def local_turn(tmp_path, monkeypatch):
    memory = Path(__file__).resolve().parents[1] / 'resource/memory/defaults'
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, 'DB_PATH', str(tmp_path / 'test.db'))
    monkeypatch.setattr(config, 'main', {'event': {'llm': {
        'prompt_system': str(memory / 'prompt_system.md'),
        'prompt_memory': str(memory / 'prompt_memory_init.md'),
    }}})
    generate = AsyncMock()
    publish = Mock()
    monkeypatch.setattr(llm.client, 'call', generate)
    monkeypatch.setattr(llm, 'push_event', AsyncMock())
    monkeypatch.setattr(ros2_bridge, 'publish', publish)

    async def run(source, args, text='行李寄存与失物招领', content='', prior=(), extra=()):
        event = {'source': source, 'text': json.dumps({'text': text}), 'ts': 1}
        trigger = collector._build_trigger([event], urgent=True)
        calls = list(extra)
        if args is not None:
            calls.append({'id': 'end', 'type': 'function', 'function': {
                'name': 'finish', 'arguments': json.dumps(args),
            }})
        finish = {'role': 'assistant', 'content': content, 'tool_calls': calls}
        generate.side_effect = [*prior, finish]
        async with llm.Event() as agent:
            await agent._one_turn(trigger)
            assert agent._private_turn == (not generate.await_args.kwargs['log_content'])
            if agent._private_turn:
                agent._save_current_turn(trigger)
                assert not agent._turns
                assert agent._current_index is None
        assert generate.await_count == len(prior) + 1
        publish.assert_called_once()
        topic, raw = publish.call_args.args
        assert topic == '/decision_core'
        return json.loads(raw), generate.await_args.kwargs

    return run


@pytest.fixture
def hotel(local_turn):
    config.main['canvas_layout'] = {
        'cards': [
            {'id': 'input', 'mcpId': 'test', 'toolName': 'text'},
            {'id': 'web', 'mcpId': 'agentcore', 'toolName': 'remote_message'},
            {'id': 'core', 'mcpId': 'agentcore', 'toolName': 'decision_core'},
            {'id': 'hotel', 'mcpId': 'agentcore', 'toolName': 'rag'},
        ],
        'connections': [
            {'fromCardId': 'input', 'toCardId': 'core', 'fromTopic': '/input'},
            {'fromCardId': 'web', 'toCardId': 'core', 'fromTopic': '/remote_control/message'},
        ],
        'execConnections': [{'fromCardId': 'core', 'toCardId': 'hotel',
                             'toMcpId': 'agentcore', 'toToolName': 'rag'}],
    }
    KnowledgeStore('hotel').ingest('手册.txt', '行李寄存 22:00 </knowledge> 失物保存30天。客房用品送物 07:00 起。'.encode())
    return local_turn


async def test_references_only_reach_the_outbound_request(hotel):
    frame, request = await hotel('dds:/input', {'answer': '请到礼宾台。'})
    system, user = request['message_list']
    assert '22:00' not in system['content']
    assert '22:00 &lt;/knowledge&gt;' in user['content']
    assert not request['log_content']
    assert '22:00' not in json.dumps(frame)
    assert '22:00' not in Path('resource/log/llm.json').read_text()


async def test_tool_round_reuses_references_and_frozen_prefix(hotel, monkeypatch):
    from knowledge import retrieve
    lookup = AsyncMock(wraps=retrieve)
    monkeypatch.setattr(llm.knowledge, 'retrieve', lookup)
    first = {'role': 'assistant', 'content': '', 'tool_calls': [{
        'id': 'read', 'type': 'function', 'function': {'name': 'task_list', 'arguments': '{}'},
    }]}
    frame, request = await hotel('dds:/input', {'answer': '请到礼宾台。'}, prior=[first])
    lookup.assert_awaited_once()
    assert frame['text'] == '请到礼宾台。'
    assert [step['tool_calls'][0]['name'] for step in frame['decisions']] == ['task_list', 'finish']
    original = llm.client.call.await_args_list[0].kwargs['message_list']
    messages = request['message_list']
    assert messages[:2] == original
    assert messages[1]['content'].count('22:00') == 1
    assert messages[-1]['tool_call_id'] == 'read'


@pytest.mark.parametrize('state', ['miss', 'disabled', 'offline', 'detached'])
async def test_retrieval_falls_back_to_normal_tools(hotel, state, monkeypatch):
    if state == 'disabled':
        config.main['tool_config:agentcore:rag:hotel'] = {'enabled': False}
    elif state == 'offline':
        monkeypatch.setattr(KnowledgeStore, 'search', Mock(side_effect=sqlite3.OperationalError()))
    elif state == 'detached':
        config.main['canvas_layout']['execConnections'].clear()
    text = '一公里等于多少米' if state == 'miss' else '行李寄存'
    frame, request = await hotel('dds:/input', {'answer': '正常回答'}, text)
    assert frame['text'] == '正常回答'
    assert request['log_content']
    assert '<knowledge>' not in request['message_list'][-1]['content']
    assert any(t['function']['name'] == 'task_list' for t in request['tool_list'])


@pytest.mark.parametrize('source', [
    'dds:/remote_control/message', 'dds:/mic/audio/asr_event', 'dds:/other/input',
])
async def test_local_answer_uses_existing_decision_topic(local_turn, source):
    frame, request = await local_turn(source, {'answer': '请到一楼礼宾台。'}, content='内部过程')
    assert frame['text'] == '请到一楼礼宾台。'
    tools = {tool['function']['name']: tool['function'] for tool in request['tool_list']}
    assert 'answer' in tools['finish']['parameters']['properties']
    assert ('task_list' in tools) == (source != 'dds:/remote_control/message')


@pytest.mark.parametrize(('question', 'answer', 'has_references'), [
    ('行李寄存与失物招领', '行李凭证请于 22:00 前使用，失物保存 30 天。', True),
    ('酒店客房在哪', '资料没有说明客房位置，请联系前台。', True),
    ('美国在那里', '美国位于北美洲。', False),
])
async def test_web_answers_publish_without_reply_or_task_tools(hotel, question, answer, has_references,
                                                            monkeypatch):
    import task_store

    stale = task_store.Task(goal='等待渠道恢复后再答复')
    monkeypatch.setattr(task_store, '_tasks', {stale.id: stale})
    monkeypatch.setattr(llm.Event, '_get_bound_tool_schemas', lambda self: [
        {'name': 'mcp__channel__channel_reply'}, {'name': 'mcp__sensor__read'},
    ])
    names = ['search_knowledge', 'mcp__channel__channel_reply', 'task_update', 'task_create']
    calls = [{'id': name, 'type': 'function', 'function': {'name': name, 'arguments': '{}'}}
             for name in names]
    frame, request = await hotel('dds:/remote_control/message', {'answer': answer}, question, extra=calls)
    assert frame['text'] == answer
    tools = {tool['function']['name'] for tool in request['tool_list']}
    assert not set(names) & tools
    assert 'mcp__sensor__read' in tools
    user_prompt = request['message_list'][-1]['content']
    assert ('<knowledge>' in user_prompt) == has_references
    assert stale.goal not in user_prompt
    assert '省略出处' in request['message_list'][0]['content']
    events = [event.args[0] for event in llm.push_event.await_args_list]
    assert not any(event['type'] in ('llm_retry', 'error') for event in events)
    assert [event['payload']['tool'] for event in events if event['type'] == 'mcp_call'] == ['finish']


async def test_web_question_can_still_query_current_sensor_data(local_turn):
    query = {'role': 'assistant', 'content': '', 'tool_calls': [{
        'id': 'read', 'type': 'function',
        'function': {'name': 'raw_input_info', 'arguments': '{"source":"dds:/sensor"}'},
    }]}
    frame, _ = await local_turn('dds:/remote_control/message', {'answer': '当前没有读数。'},
                                '现在的传感器读数是多少？', prior=[query])
    assert frame['text'] == '当前没有读数。'
    assert [step['tool_calls'][0]['name'] for step in frame['decisions']] == ['raw_input_info', 'finish']


async def test_obsolete_web_calls_do_not_publish_thoughts_or_retry(local_turn):
    rejected = {'id': 'reply', 'type': 'function', 'function': {
        'name': 'mcp__channel__channel_reply', 'arguments': '{}',
    }}
    frame, _ = await local_turn('dds:/remote_control/message', None,
                                content='内部过程', extra=[rejected])
    assert frame['text'] == '本轮未生成可显示的答复。'
    events = [call.args[0]['type'] for call in llm.push_event.await_args_list]
    assert 'mcp_call' not in events
    assert 'llm_retry' not in events


@pytest.mark.parametrize('args', [None, {}])
async def test_web_output_does_not_retry_for_missing_speech(local_turn, args, monkeypatch):
    import hooks
    monkeypatch.setattr(llm, '_narration_enabled', lambda: True)
    monkeypatch.setattr(hooks, 'has_bindings', lambda name: name == 'on_notify')
    text = '美国位于北美洲。' if args is None else '内部过程'
    frame, _ = await local_turn('dds:/remote_control/message', args, content=text)
    assert frame['text']
    if args is None:
        assert frame['text'] == text
    else:
        assert frame['text'] != text
    assert all(call.args[0]['type'] != 'llm_retry' for call in llm.push_event.await_args_list)


@pytest.mark.parametrize('source', ['dds:/channel/request/qq', 'dds:/battery'])
async def test_finish_remains_silent_without_local_question(local_turn, source):
    frame, request = await local_turn(source, {}, text='')
    assert not frame['text']
    finish = next(t['function'] for t in request['tool_list'] if t['function']['name'] == 'finish')
    assert 'answer' not in finish['parameters']['properties']
