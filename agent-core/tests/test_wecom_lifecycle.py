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


@pytest.mark.parametrize('action', ['stop', 'delete'])
def test_configuration_change_during_authentication_discards_connection(pending_start, action):
    runtime, created, stopped, gate = pending_start

    async def run():
        connecting = asyncio.create_task(runtime.restart_adapter('wecom-test', retries=1))
        await asyncio.sleep(0)
        try:
            if action == 'stop':
                assert await channel_api.stop_channel('wecom-test') == {'status': 'stopped'}
            else:
                assert await channel_api.delete_channel('wecom-test') == {'deleted': 'wecom-test'}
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
            else:
                assert channel_manager.get_channel_config('wecom-test') is None
        finally:
            await runtime.stop()

    asyncio.run(run())


@pytest.mark.parametrize('initial_failure', [False, True], ids=['authenticates', 'auth-fails'])
@pytest.mark.parametrize('secrets', [
    ['replacement-secret'], ['intermediate-secret', 'latest-secret'],
], ids=['one-update', 'coalesced-updates'])
def test_credential_updates_automatically_start_latest_configuration(
        pending_start, monkeypatch, initial_failure, secrets):
    runtime, created, stopped, gate = pending_start
    original_start = WecomAdapter.start

    async def start(adapter):
        await original_start(adapter)
        if initial_failure and adapter.config['secret'] == 'test-secret':
            raise ConnectionError('old credentials rejected')

    monkeypatch.setattr(WecomAdapter, 'start', start)

    async def run():
        connecting = asyncio.create_task(runtime.restart_adapter('wecom-test', retries=1))
        await asyncio.sleep(0)
        try:
            for secret in secrets:
                result = await asyncio.wait_for(channel_api.update_channel(
                    'wecom-test', channel_api.UpdateChannelReq(
                        config={'bot_id': 'test-bot', 'secret': secret})), timeout=5)
                assert result['channel']['config']['secret'] == secret
                assert len(created) == 1
        finally:
            gate.set()
            await asyncio.wait_for(connecting, timeout=5)
        try:
            # Neither a manual restart nor a watchdog tick is needed after saving.
            assert len(created) == 2
            assert stopped == [created[0]]
            assert runtime._adapters['wecom-test'] is created[1]
            assert created[1].config['secret'] == secrets[-1]
            assert created[1].status() == 'connected'
            assert channel_manager.get_channel_config('wecom-test')['status'] == 'connected'
            assert not runtime._starting
        finally:
            await runtime.stop()

    asyncio.run(run())


@pytest.mark.parametrize('action', ['stop', 'delete'])
@pytest.mark.parametrize('initial_failure', [False, True], ids=['authenticates', 'auth-fails'])
def test_stop_or_delete_after_credential_update_prevents_replacement(
        pending_start, monkeypatch, action, initial_failure):
    runtime, created, stopped, gate = pending_start
    original_start = WecomAdapter.start

    async def start(adapter):
        await original_start(adapter)
        if initial_failure:
            raise ConnectionError('old credentials rejected')

    monkeypatch.setattr(WecomAdapter, 'start', start)

    async def run():
        connecting = asyncio.create_task(runtime.restart_adapter('wecom-test', retries=1))
        await asyncio.sleep(0)
        try:
            await channel_api.update_channel('wecom-test', channel_api.UpdateChannelReq(
                config={'bot_id': 'test-bot', 'secret': 'replacement-secret'}))
            if action == 'stop':
                await channel_api.stop_channel('wecom-test')
            else:
                await channel_api.delete_channel('wecom-test')
        finally:
            gate.set()
            await asyncio.wait_for(connecting, timeout=5)
        assert len(created) == 1
        assert stopped == created
        assert not runtime._adapters and not runtime._starting
        current = channel_manager.get_channel_config('wecom-test')
        if action == 'stop':
            assert current['enabled'] is False and current['status'] == 'stopped'
        else:
            assert current is None

    asyncio.run(run())


@pytest.mark.parametrize('action', ['latest-credentials', 'original-credentials', 'stop', 'delete'])
def test_changes_during_old_connection_cleanup_are_honored(pending_start, monkeypatch, action):
    runtime, created, stopped, gate = pending_start
    original_stop = WecomAdapter.stop

    async def run():
        cleaning, finish_cleanup = asyncio.Event(), asyncio.Event()

        async def stop(adapter):
            await original_stop(adapter)
            cleaning.set()
            await finish_cleanup.wait()

        monkeypatch.setattr(WecomAdapter, 'stop', stop)
        connecting = asyncio.create_task(runtime.restart_adapter('wecom-test', retries=1))
        await asyncio.sleep(0)
        try:
            await channel_api.update_channel('wecom-test', channel_api.UpdateChannelReq(
                config={'bot_id': 'test-bot', 'secret': 'intermediate-secret'}))
            gate.set()
            await asyncio.wait_for(cleaning.wait(), timeout=5)
            if action in ('stop', 'delete'):
                await getattr(channel_api, action + '_channel')('wecom-test')
            else:
                secret = 'test-secret' if action == 'original-credentials' else 'latest-secret'
                await channel_api.update_channel('wecom-test', channel_api.UpdateChannelReq(
                    config={'bot_id': 'test-bot', 'secret': secret}))
            # Replacement must wait until the old connection has finished closing.
            assert len(created) == 1
        finally:
            gate.set()
            finish_cleanup.set()
            await asyncio.wait_for(connecting, timeout=5)
        try:
            assert stopped == [created[0]]
            assert not runtime._starting
            if action in ('stop', 'delete'):
                assert len(created) == 1 and not runtime._adapters
            else:
                assert len(created) == 2
                assert runtime._adapters['wecom-test'] is created[1]
                assert created[1].config['secret'] == secret
                assert created[1].status() == 'connected'
        finally:
            await runtime.stop()

    asyncio.run(run())


def test_failed_replacement_returns_to_normal_watchdog_recovery(pending_start, monkeypatch):
    runtime, created, stopped, gate = pending_start
    original_start, original_stop = WecomAdapter.start, WecomAdapter.stop
    failing = {'replacement': True}

    async def start(adapter):
        # Yield even after the gate opens so an accidental retry loop times out.
        await asyncio.sleep(0)
        await original_start(adapter)
        if adapter.config['secret'] == 'replacement-secret' and failing['replacement']:
            await original_stop(adapter)
            raise ConnectionError('replacement credentials rejected')

    monkeypatch.setattr(WecomAdapter, 'start', start)

    async def run():
        connecting = asyncio.create_task(runtime.restart_adapter('wecom-test', retries=1))
        while not created:
            await asyncio.sleep(0)
        try:
            await channel_api.update_channel('wecom-test', channel_api.UpdateChannelReq(
                config={'bot_id': 'test-bot', 'secret': 'replacement-secret'}))
        finally:
            gate.set()
            await asyncio.wait_for(connecting, timeout=5)
        try:
            assert len(created) == 2 and stopped == created
            assert not runtime._adapters and not runtime._starting
            assert runtime._health['wecom-test'] == (False, 'replacement credentials rejected')
            assert channel_manager.get_channel_config('wecom-test')['status'] == 'error'
            failing['replacement'] = False
            await runtime._check_one('wecom-test')
            assert len(created) == 3
            assert runtime._adapters['wecom-test'] is created[2]
            assert created[2].status() == 'connected'
        finally:
            await runtime.stop()

    asyncio.run(run())
