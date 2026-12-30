"""The `/ws/mic` endpoint records why a browser microphone was interrupted."""
import ast
import asyncio
import json
import pathlib
import sys
import types

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
import browser_mic  # noqa: E402


def _report(**kw):
    return json.dumps({'type': 'mic_reopened', 'reason': 'device_lost',
                       'attempts': 2, 'down_ms': 18600, **kw})


def test_a_report_becomes_one_readable_line():
    line = browser_mic.describe_reopen(_report())
    assert '麦克风被断开' in line and '19 秒' in line and '第 2 次' in line


@pytest.mark.parametrize('text', [
    None, '', 'x', '[]', '1', '{}', _report(type='other'), _report(reason='a\nfake line'),
    _report(reason=['device_lost']), _report(pad='x' * 600), '[' * 500,
])
def test_anything_else_is_ignored(text):
    assert browser_mic.describe_reopen(text) is None


@pytest.mark.parametrize('value', [None, 'x\ny', True, -5, float('nan'), float('inf'), 10 ** 30, {}])
def test_odd_numbers_never_reach_the_log(value):
    line = browser_mic.describe_reopen(_report(attempts=value, down_ms=value))
    assert line and '\n' not in line and len(line) < 120


def _endpoint(published):
    """start.py runs the server on import, so take only the endpoint from it."""
    tree = ast.parse((SRC / 'start.py').read_text(encoding='utf-8'))
    fn = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == '_ws_mic')
    fn.decorator_list = []
    pub = types.SimpleNamespace(publish=lambda m: published.append(bytes(m.data)))
    ns = {'fastapi': types.SimpleNamespace(WebSocket=object), 'browser_mic': browser_mic,
          '_mic_chunk_count': 0, '_mic_ws_connected': False, '_mic_ws_count': 0,
          '_mic_pub': pub, '_ensure_mic_pub': lambda: pub}
    exec(compile(ast.Module([fn], []), 'start.py', 'exec'), ns)
    return ns


class _Socket:
    client = types.SimpleNamespace(host='10.0.0.9')

    def __init__(self, messages, on_receive=lambda: None):
        self.messages, self.on_receive = list(messages), on_receive

    async def accept(self):
        pass

    async def receive(self):
        self.on_receive()
        if self.messages:
            return self.messages.pop(0)
        return {'type': 'websocket.disconnect'}


def _text(t):
    return {'type': 'websocket.receive', 'text': t}


def _pcm(b):
    return {'type': 'websocket.receive', 'bytes': b}


@pytest.fixture
def audio_msgs(monkeypatch):
    msg = types.ModuleType('audio_msgs.msg')
    msg.AudioChunk = type('AudioChunk', (), {})
    monkeypatch.setitem(sys.modules, 'audio_msgs', types.ModuleType('audio_msgs'))
    monkeypatch.setitem(sys.modules, 'audio_msgs.msg', msg)


def test_the_report_is_logged_and_the_sound_still_flows(audio_msgs, capsys):
    published = []
    ns = _endpoint(published)
    asyncio.run(ns['_ws_mic'](_Socket([_text(_report()), _pcm(b'\x01\x02' * 1000)])))
    assert b''.join(published) == b'\x01\x02' * 1000
    assert '麦克风被断开' in capsys.readouterr().out


def test_only_the_first_message_can_write_to_the_log(audio_msgs, capsys):
    ns = _endpoint([])
    asyncio.run(ns['_ws_mic'](_Socket([_pcm(b'\x01\x02')] + [_text(_report())] * 50)))
    assert '重新打开' not in capsys.readouterr().out


def test_connected_is_cleared_when_the_last_browser_leaves(audio_msgs):
    ns = _endpoint([])
    seen = []
    asyncio.run(ns['_ws_mic'](_Socket([_pcm(b'\x01\x02')],
                                      lambda: seen.append(ns['_mic_ws_connected']))))
    assert seen[0] is True
    assert ns['_mic_ws_connected'] is False and ns['_mic_ws_count'] == 0
