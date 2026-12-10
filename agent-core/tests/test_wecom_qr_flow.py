"""Offline tests for WeCom QR setup and channel-ID reservation."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, Response

import config
from api import channel as channel_api
from channel import wecom_qr_onboarding as setup


@pytest.fixture(autouse=True)
def isolate_channel_config(monkeypatch):
    monkeypatch.setattr(config, 'main', {'channel_configs': []})


def test_same_channel_id_cannot_start_two_concurrent_sessions(monkeypatch):
    monkeypatch.setattr(setup, '_SESSIONS', {})
    monkeypatch.setattr(setup, '_get_channel_configs', lambda: [])

    async def wait_for_cancel(_session):
        await asyncio.Event().wait()

    monkeypatch.setattr(setup, '_run', wait_for_cancel)

    async def run():
        results = await asyncio.gather(setup.start('wecom'), setup.start('wecom'),
                                       return_exceptions=True)
        try:
            assert sum(isinstance(item, dict) for item in results) == 1
            assert sum(isinstance(item, ValueError) for item in results) == 1
        finally:
            tasks = [session.task for session in setup._SESSIONS.values()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


def test_cancelled_session_releases_channel_id(monkeypatch):
    monkeypatch.setattr(setup, '_SESSIONS', {})
    monkeypatch.setattr(setup, '_get_channel_configs', lambda: [])

    async def wait_for_cancel(_session):
        await asyncio.Event().wait()

    monkeypatch.setattr(setup, '_run', wait_for_cancel)

    async def run():
        first = await setup.start('wecom')
        setup.get(first['session_id']).cancel()
        second = await setup.start('wecom')
        try:
            assert second['session_id'] != first['session_id']
        finally:
            tasks = [session.task for session in setup._SESSIONS.values()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


def test_cancel_before_task_assignment_is_safe():
    session = setup.Session(requested_channel_id='wecom')
    session.cancel()
    assert session.state == 'cancelled'
    assert session.qr == ''


def test_conflict_after_scan_is_reported_without_connecting(monkeypatch):
    monkeypatch.setattr(setup, '_get_channel_configs', lambda: [
        {'id': 'wecom', 'platform': 'telegram', 'config': {}},
    ])
    def reject_duplicate(*_args, **_kwargs):
        raise ValueError('Channel ID already exists')

    monkeypatch.setattr(setup, 'add_channel_config', reject_duplicate)
    monkeypatch.setattr(setup, '_scan', AsyncMock(return_value=('bot-id', 'secret')))
    restart = AsyncMock()
    monkeypatch.setattr(setup.manager, 'restart_adapter', restart)

    async def run():
        monkeypatch.setattr(setup, '_SETUP_LOCK', asyncio.Lock())
        session = setup.Session(requested_channel_id='wecom')
        await setup._run(session)
        assert session.state == 'id_conflict'
        assert session.qr == ''
        assert 'secret' not in str(session.snapshot())
        restart.assert_not_awaited()

    asyncio.run(run())


def test_existing_bot_is_reported_as_duplicate(monkeypatch):
    monkeypatch.setattr(setup, '_get_channel_configs', lambda: [
        {'id': 'existing', 'platform': 'wecom', 'config': {'bot_id': 'bot-id'}},
    ])
    assert setup._save('new-id', 'bot-id', 'secret') == ('existing', False)


def test_bot_name_is_saved_with_qr_credentials(monkeypatch):
    monkeypatch.setattr(setup, '_SESSIONS', {})
    monkeypatch.setattr(setup, '_scan', AsyncMock(return_value=('bot-id', 'secret')))
    runtime = SimpleNamespace(_adapters={}, restart_adapter=AsyncMock())
    monkeypatch.setattr(setup, 'manager', runtime)

    async def run():
        monkeypatch.setattr(setup, '_SETUP_LOCK', asyncio.Lock())
        snapshot = await setup.start(' wecom ', ' 小助手 ')
        session = setup.get(snapshot['session_id'])
        await session.task
        assert session.state == 'saved'
        assert config.main['channel_configs'][0]['config'] == {
            'bot_id': 'bot-id', 'secret': 'secret', 'bot_name': '小助手',
        }
        assert 'secret' not in str(session.snapshot())

    asyncio.run(run())


def test_qr_api_requires_auth_and_passes_optional_bot_name(monkeypatch):
    monkeypatch.setattr(channel_api.auth, 'is_enabled', lambda: False)
    with pytest.raises(HTTPException) as error:
        channel_api._wecom_setup()
    assert error.value.status_code == 403

    backend = SimpleNamespace(start=AsyncMock(return_value={'session_id': 'session'}))
    monkeypatch.setattr(channel_api, '_wecom_setup', lambda: backend)

    async def run():
        response = Response()
        result = await channel_api.start_wecom_qr(
            channel_api.WecomQRStartReq(channel_id='wecom', bot_name='小助手'), response)
        assert result == {'session_id': 'session'}
        assert response.headers['cache-control'] == 'no-store'
        backend.start.assert_awaited_once_with('wecom', '小助手')

        backend.start.reset_mock()
        await channel_api.start_wecom_qr(channel_api.WecomQRStartReq(channel_id='wecom'), Response())
        backend.start.assert_awaited_once_with('wecom', '')

    asyncio.run(run())


def test_scan_rejects_missing_credentials_without_exposing_them(monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(setup.aiohttp, 'ClientSession', lambda **_kwargs: FakeClient())
    monkeypatch.setattr(setup, '_get_json', AsyncMock(side_effect=[
        {'data': {'scode': 'scan-code', 'auth_url': 'https://example.test/qr'}},
        {'data': {'status': 'success', 'bot_info': {'botid': 'bot-id', 'secret': ''}}},
    ]))

    async def run():
        with pytest.raises(ValueError, match='credentials'):
            await setup._scan(setup.Session(requested_channel_id='wecom'))

    asyncio.run(run())
