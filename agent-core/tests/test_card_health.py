"""test_card_health.py — 卡片中途坏了，先自己救，救不回来只叫一次人。

U1 前台 2026-12-27：ASR 报了 `state: "error"`，画布仍显示运行中，没有任何一处会在启动
之后再看它，机器人停听了 26 小时。这里守住的是：坏了要重启，重启用原来的参数；救不
回来只报一次，好了再报一次；操作者停掉的不算坏；会让机器人动起来的卡片不自动重启。

Run: cd agent-core && python3 -m pytest tests/test_card_health.py
"""
import asyncio
import os
import pathlib
import sys
import tempfile

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import card_health  # noqa: E402
import config  # noqa: E402
import hooks  # noqa: E402
import mcp_client  # noqa: E402
from api import config as config_api  # noqa: E402
from api import mcp_manage  # noqa: E402

TOOLS = [{'name': 'asr', 'type': 'processor'}, {'name': 'navi', 'type': 'processor'},
         {'name': 'arm', 'type': 'actuator'}, {'name': 'notice', 'type': 'actuator'}]


class Rig:
    """一台假设备：每张卡片的 info 答什么、收到过哪些调用、群里收到了什么。"""

    def __init__(self):
        self.info = {}
        self.calls = []
        self.sent = []
        self.now = 1000.0
        self.heals_on_start = True
        self.on_start = None
        self.hook_reply = {'status': 'queued', 'state': 'running', 'action_id': 'n-1'}

    async def call_card(self, mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        card, action = args.get('instance_id'), args['action']
        self.calls.append((action, card, args))
        if action == 'start':
            if self.on_start:
                self.on_start()
            if self.heals_on_start:
                self.info[card] = {'state': 'running'}
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'stop':
            return {'code': 200, 'data': {'state': 'idle'}}
        answer = self.info[card]
        if isinstance(answer, Exception):
            return {'code': 500, 'message': str(answer), 'data': None}
        return {'code': 200, 'data': answer}

    async def direct(self, mcp_id, tool, args):
        self.sent.append(args['text'])
        return self.hook_reply

    def actions(self, card='c-asr'):
        return [a for a, c, _ in self.calls if c == card and a != 'info']


@pytest.fixture
def rig(monkeypatch):
    r = Rig()
    monkeypatch.setattr(mcp_manage, 'call_card', r.call_card)
    monkeypatch.setattr(mcp_client, 'call_tool_direct', r.direct)
    monkeypatch.setattr(card_health.time, 'monotonic', lambda: r.now)
    monkeypatch.setattr(card_health, '_cards', {})
    monkeypatch.setattr(card_health, '_last_notify_try', -1e9)
    monkeypatch.setattr(hooks, '_registry', {})
    monkeypatch.setattr(config_api, '_start_project_task', None)
    monkeypatch.setattr(config_api, '_stop_teardown_task', None)
    monkeypatch.setitem(config.main, 'core', {'project_running': True})
    monkeypatch.setitem(config.main, 'services', {'mcp': [{'id': 'm', 'tools': TOOLS}]})
    monkeypatch.setitem(config.main, 'peer_settings', {'display_name': '前台 U1'})
    hooks.register('m', 'notice', {'on_card_fault': {'action': 'send'},
                                   'on_card_recovered': {'action': 'send'}})
    return r


async def start(rig, tool='asr', **extra):
    card = f'c-{tool}'
    await mcp_manage.mcp_call_tool('m', mcp_manage.MCPCallRequest(
        tool=tool, arguments={'action': 'start', 'instance_id': card,
                              'input_topic': '/mic', **extra}))
    rig.info[card] = {'state': 'running'}
    await card_health.check_once()
    rig.calls.clear()


async def ticks(rig, n, step=20):
    for _ in range(n):
        rig.now += step
        await card_health.check_once()


def test_a_faulty_card_is_restarted_with_its_original_arguments(rig):
    async def go():
        await start(rig)
        rig.info['c-asr'] = {'state': 'error', 'message': 'VAD 进程退出'}
        await ticks(rig, 2)
        assert rig.actions() == [], '短暂的 error 要留给服务自己恢复'
        await ticks(rig, 1)
        assert rig.actions() == ['stop', 'start']
        assert next(a for v, _, a in rig.calls if v == 'start') == {
            'action': 'start', 'instance_id': 'c-asr', 'input_topic': '/mic'}
        await ticks(rig, 10)
        assert rig.actions() == ['stop', 'start']
        assert rig.sent == [], '自己救回来了就不用叫人'
    asyncio.run(go())


def test_an_unfixable_card_is_reported_once_and_its_recovery_once(rig):
    async def go():
        await start(rig)
        rig.heals_on_start = False
        rig.info['c-asr'] = {'state': 'error', 'message': 'VAD 进程退出'}
        await ticks(rig, 40)
        assert rig.actions() == ['stop', 'start']
        assert len(rig.sent) == 1
        for part in ('前台 U1', 'asr', 'VAD 进程退出', '启动'):
            assert part in rig.sent[0]
        rig.info['c-asr'] = {'state': 'running'}
        await ticks(rig, 5)
        assert len(rig.sent) == 2 and '恢复正常' in rig.sent[1]
    asyncio.run(go())


def test_a_card_that_keeps_breaking_after_restarts_is_reported(rig):
    async def go():
        await start(rig)
        for _ in range(card_health.MAX_RESTARTS + 1):
            rig.info['c-asr'] = {'state': 'error'}
            await ticks(rig, 4)
        assert rig.actions().count('start') == card_health.MAX_RESTARTS
        assert len(rig.sent) == 1 and '反复出错' in rig.sent[0]
    asyncio.run(go())


@pytest.mark.parametrize('tool,extra', [
    ('arm', {}), ('navi', {'control_interface': {'schema': 'motus.control/1'}})])
def test_a_card_that_can_move_the_robot_is_never_restarted(rig, tool, extra):
    async def go():
        await start(rig, tool, **extra)
        rig.info[f'c-{tool}'] = {'state': 'error'}
        await ticks(rig, 10)
        assert rig.actions(f'c-{tool}') == []
        assert len(rig.sent) == 1
    asyncio.run(go())


def test_a_card_whose_server_restarted_is_started_again(rig):
    async def go():
        await start(rig)
        rig.info['c-asr'] = ConnectionError('refused')
        await ticks(rig, 10)
        assert rig.actions() == [], '服务不在，重启卡片没有意义'
        assert len(rig.sent) == 1 and '没有应答' in rig.sent[0]
        rig.info['c-asr'] = {'state': 'idle'}
        await ticks(rig, 2)
        assert rig.actions() == ['stop', 'start']
        assert len(rig.sent) == 2 and '恢复正常' in rig.sent[1]
    asyncio.run(go())


def test_a_card_the_operator_stopped_is_not_faulty(rig):
    async def go():
        await start(rig)
        await mcp_manage.mcp_call_tool('m', mcp_manage.MCPCallRequest(
            tool='asr', arguments={'action': 'stop', 'instance_id': 'c-asr'}))
        rig.calls.clear()
        rig.info['c-asr'] = {'state': 'error'}
        await ticks(rig, 10)
        assert rig.calls == [] and rig.sent == []
    asyncio.run(go())


def test_nothing_is_checked_while_the_project_is_stopped(rig):
    async def go():
        await start(rig)
        config.main['core'] = {'project_running': False}
        rig.info['c-asr'] = {'state': 'error'}
        await ticks(rig, 10)
        assert rig.calls == [] and rig.sent == []
    asyncio.run(go())


def test_a_stop_pressed_during_the_restart_wins(rig):
    async def go():
        await start(rig)
        rig.info['c-asr'] = {'state': 'error'}
        rig.on_start = lambda: card_health.note_stop(
            {'action': 'stop', 'instance_id': 'c-asr'})
        await ticks(rig, 3)
        assert rig.actions() == ['stop', 'start', 'stop']
    asyncio.run(go())


@pytest.mark.parametrize('answer', [
    {'error': 'unknown action: info'}, {}, {'state': 'idle'}, {'state': 'ready'}])
def test_ordinary_answers_are_not_faults(rig, answer):
    async def go():
        await start(rig)
        rig.info['c-asr'] = answer
        await ticks(rig, 10)
        assert rig.actions() == [] and rig.sent == []
    asyncio.run(go())


def test_a_card_that_never_answered_info_is_not_offline(rig):
    async def go():
        await mcp_manage.mcp_call_tool('m', mcp_manage.MCPCallRequest(
            tool='asr', arguments={'action': 'start', 'instance_id': 'c-asr'}))
        rig.info['c-asr'] = RuntimeError('no such action')
        await ticks(rig, 10)
        assert rig.sent == []
    asyncio.run(go())


def test_a_refused_notification_is_retried_but_not_every_check(rig):
    async def go():
        await start(rig, 'arm')
        rig.hook_reply = {'status': 'failed', 'state': 'error', 'error': '上一条正在发送'}
        rig.info['c-arm'] = {'state': 'error'}
        await ticks(rig, 6)          # 第 3、6 次检查各试一次
        assert len(rig.sent) == 2
        rig.hook_reply = {'status': 'queued', 'action_id': 'n-2'}
        await ticks(rig, 10)
        assert len(rig.sent) == 3
    asyncio.run(go())


def test_the_notification_receipt_does_not_wake_the_model(rig):
    async def go():
        await start(rig, 'arm')
        rig.info['c-arm'] = {'state': 'error'}
        await ticks(rig, 3)
        assert mcp_client.completion_is_silent('n-1')
        assert 'n-1' not in mcp_client._pending_actions, '没有人在等它，不能挡住别的动作'
    asyncio.run(go())
