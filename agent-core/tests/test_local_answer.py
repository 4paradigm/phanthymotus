import json
from importlib import import_module
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

import collector
import config
import ros2_bridge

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

    async def run(source, args, text='行李寄存与失物招领'):
        event = {'source': source, 'text': json.dumps({'text': text}), 'ts': 1}
        trigger = collector._build_trigger([event], urgent=True)
        generate.return_value = {'role': 'assistant', 'content': '', 'tool_calls': [{
            'id': 'end', 'type': 'function',
            'function': {'name': 'finish', 'arguments': json.dumps(args)},
        }]}
        async with llm.Event() as agent:
            await agent._one_turn(trigger)
        generate.assert_awaited_once()
        publish.assert_called_once()
        topic, raw = publish.call_args.args
        assert topic == '/decision_core'
        return json.loads(raw), generate.await_args.kwargs

    return run


@pytest.mark.parametrize('source', [
    'dds:/remote_control/message', 'dds:/mic/audio/asr_event', 'dds:/other/input',
])
async def test_local_answer_uses_existing_decision_topic(local_turn, source):
    frame, request = await local_turn(source, {'answer': '请到一楼礼宾台。'})
    assert frame['text'] == '请到一楼礼宾台。'
    tools = {tool['function']['name']: tool['function'] for tool in request['tool_list']}
    assert 'answer' in tools['finish']['parameters']['properties']
    assert 'task_list' in tools


@pytest.mark.parametrize('source', ['dds:/channel/request/qq', 'dds:/battery'])
async def test_finish_remains_silent_without_local_question(local_turn, source):
    frame, request = await local_turn(source, {}, text='')
    assert not frame['text']
    finish = next(t['function'] for t in request['tool_list'] if t['function']['name'] == 'finish')
    assert 'answer' not in finish['parameters']['properties']
