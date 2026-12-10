"""WeCom uses the manager's single-session startup and configuration checks."""

import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import config
from api import channel as channel_api
from channel import manager as channel_manager
from channel.adapters.wecom import WecomAdapter


@pytest.fixture
def pending_start(monkeypatch):
    monkeypatch.setattr(config, 'main', {'channel_configs': [{
        'id': 'wecom-test', 'platform': 'wecom', 'enabled': True,
        'config': {'bot_id': 'test-bot', 'secret': 'test-secret'},
    }]})
    # ConfigDB normally returns a freshly decoded snapshot on each read.
    monkeypatch.setattr(channel_manager, '_get_channel_configs',
                        lambda: copy.deepcopy(config.main['channel_configs']))
    runtime = channel_manager.ChannelManager()
    runtime._push_error = AsyncMock()
    monkeypatch.setattr(channel_api, 'manager', runtime)
    created, stopped = [], []
    gate = asyncio.Event()

    async def start(adapter):
        created.append(adapter)
        await gate.wait()
        adapter._client = SimpleNamespace(is_connected=True)
        adapter._running = adapter._authenticated = True

    async def stop(adapter):
        stopped.append(adapter)
        adapter._client = None
        adapter._running = adapter._authenticated = False

    monkeypatch.setattr(WecomAdapter, 'start', start)
    monkeypatch.setattr(WecomAdapter, 'stop', stop)
    return runtime, created, stopped, gate


@pytest.mark.parametrize('second_start', ['watchdog', 'restart'])
def test_pending_connection_cannot_be_started_twice(pending_start, second_start):
    runtime, created, _stopped, gate = pending_start

    async def run():
        first = asyncio.create_task(runtime.restart_adapter('wecom-test', retries=1))
        await asyncio.sleep(0)
        second = asyncio.create_task(
            runtime._check_one('wecom-test') if second_start == 'watchdog'
            else runtime.restart_adapter('wecom-test', retries=1))
        await asyncio.sleep(0)
        gate.set()
        try:
            await asyncio.gather(first, second)
            assert len(created) == 1
            assert runtime._adapters['wecom-test'] is created[0]
            assert not runtime._starting
        finally:
            await runtime.stop()

    asyncio.run(run())


@pytest.mark.parametrize('action', ['stop', 'delete', 'credentials'])
def test_configuration_change_during_authentication_discards_connection(pending_start, action):
    runtime, created, stopped, gate = pending_start

    async def run():
        connecting = asyncio.create_task(runtime.restart_adapter('wecom-test', retries=1))
        await asyncio.sleep(0)
        try:
            if action == 'stop':
                assert await channel_api.stop_channel('wecom-test') == {'status': 'stopped'}
            elif action == 'delete':
                assert await channel_api.delete_channel('wecom-test') == {'deleted': 'wecom-test'}
            else:
                await asyncio.wait_for(channel_api.update_channel(
                    'wecom-test', channel_api.UpdateChannelReq(
                        config={'bot_id': 'test-bot', 'secret': 'replacement-secret'})), timeout=5)
        finally:
            gate.set()
            await connecting
        try:
            assert len(created) == 1
            assert stopped == created
            assert 'wecom-test' not in runtime._adapters
            assert not runtime._starting
            if action == 'stop':
                current = channel_manager.get_channel_config('wecom-test')
                assert current['enabled'] is False
                assert current['status'] == 'stopped'
            elif action == 'delete':
                assert channel_manager.get_channel_config('wecom-test') is None
            else:
                await runtime.restart_adapter('wecom-test', retries=1)
                assert len(created) == 2
                assert runtime._adapters['wecom-test'].config['secret'] == 'replacement-secret'
        finally:
            await runtime.stop()

    asyncio.run(run())
