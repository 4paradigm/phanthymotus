"""Offline regression tests for the WeCom channel adapter."""

import asyncio
import base64
import json
from unittest.mock import AsyncMock

import pytest
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

import config
from api import inspection, motus_stream
from channel import acl
from channel.adapter import Attachment
from channel.adapters import wecom
from channel.manager import ChannelManager


def adapter(on_message=None):
    return wecom.WecomAdapter('wecom-test', 'wecom', {}, on_message or AsyncMock())


@pytest.mark.parametrize('body', [
    {'from': 'invalid', 'msgtype': 'text', 'text': {}},
    {'from': {'userid': 'user'}, 'msgtype': 'text', 'text': 'invalid'},
    {'from': {'userid': 'user'}, 'msgtype': 'voice', 'voice': 1},
    {'from': {'userid': 'user'}, 'msgtype': 'mixed', 'mixed': 'invalid'},
    {'from': {'userid': 'user'}, 'msgtype': 'mixed', 'mixed': {'msg_item': None}},
    {'from': {'userid': 'user'}, 'msgtype': 'mixed', 'mixed': {'msg_item': 1}},
])
def test_malformed_optional_payload_fields_do_not_raise(body):
    assert isinstance(adapter()._extract_inbound(body), dict)


def test_mixed_message_skips_invalid_parts_and_keeps_valid_parts():
    image = {'url': 'https://example.test/image'}
    parsed = adapter()._extract_inbound({
        'from': {'userid': 'user'}, 'msgtype': 'mixed',
        'mixed': {'msg_item': [None, 'invalid',
                  {'msgtype': 'text', 'text': {'content': 'hello'}},
                  {'msgtype': 'text', 'text': 1},
                  {'msgtype': 'image', 'image': image}]},
    })
    assert parsed['user_id'] == 'user'
    assert parsed['text'] == 'hello'
    assert parsed['images'] == [image]


def test_image_decryption_checks_key_and_ciphertext():
    key = bytes(range(32))
    raw = b'\x89PNG\r\n\x1a\nexample image bytes'
    pad = 32 - len(raw) % 32
    encryptor = Cipher(algorithms.AES(key), modes.CBC(key[:16])).encryptor()
    encrypted = encryptor.update(raw + bytes([pad]) * pad) + encryptor.finalize()
    encoded_key = base64.b64encode(key).decode('ascii').rstrip('=')
    assert wecom._decrypt_image(encrypted, encoded_key) == raw
    assert wecom._image_type(raw) == ('image/png', '.png')
    with pytest.raises(wecom.WecomError):
        wecom._decrypt_image(encrypted[:-1], encoded_key)
    with pytest.raises(wecom.WecomError):
        wecom._decrypt_image(encrypted, 'invalid-key')
    with pytest.raises(wecom.WecomError):
        wecom._image_type(b'not an image')


def test_image_download_rejects_unapproved_host_and_oversized_response(monkeypatch):
    class Response:
        status = 200
        content = None

        async def __aenter__(self):
            self.content = self
            return self

        async def __aexit__(self, *_args):
            return False

        async def iter_chunked(self, _size):
            yield b'x' * 41

    class Session:
        closed = False
        calls = 0

        def get(self, *_args, **_kwargs):
            self.calls += 1
            return Response()

    async def run():
        channel = adapter()
        channel._session = Session()
        with pytest.raises(wecom.WecomError, match='approved HTTPS'):
            await channel._download_image({'url': 'https://example.test/image'})
        assert channel._session.calls == 0
        monkeypatch.setattr(wecom, 'IMAGE_MAX_BYTES', 8)
        with pytest.raises(wecom.WecomError, match='limit'):
            await channel._download_image({'url': f'https://{wecom.WECOM_IMAGE_HOST}/image'})

    asyncio.run(run())


@pytest.fixture
def inbound_harness(monkeypatch):
    monkeypatch.setattr(config, 'main', {
        'channel_configs': [{'id': 'wecom-test', 'platform': 'wecom'}],
        'channel_settings': {'auto_approve': False, 'default_role': 'viewer'},
    })
    principal = {'user': {'role': 'viewer'}}
    monkeypatch.setattr(acl, 'get_user', lambda *_args: principal['user'])
    monkeypatch.setattr(acl, 'check_permission',
                        lambda *_args, **_kwargs: (
                            bool(principal['user'] and principal['user']['role'] != 'blocked'),
                            'blocked'))
    manager = ChannelManager()
    manager._active_input_channels.add('wecom-test')
    monkeypatch.setattr(manager, 'sync_from_canvas', lambda: None)
    monkeypatch.setattr(manager, '_set_last_context', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(manager, '_record_chat_exchange', lambda *_args, **_kwargs: None)
    publish = AsyncMock()
    monkeypatch.setattr(inspection, 'publish_to_topic', publish)
    monkeypatch.setattr(motus_stream, 'push_event', AsyncMock())
    channel = adapter(manager._on_inbound_message)
    manager._adapters['wecom-test'] = channel
    channel._download_image = AsyncMock(return_value=Attachment(
        kind='image', path='/tmp/image.png', name='image.png', mime='image/png', size=8))
    return channel, manager, principal, publish


def image_body(message_id='message-1'):
    return {'msgid': message_id, 'from': {'userid': 'person'}, 'chattype': 'single',
            'msgtype': 'image', 'image': {'url': 'https://example.test/image'}}


def test_blocked_and_inactive_users_do_not_trigger_image_download(inbound_harness):
    channel, manager, principal, publish = inbound_harness

    async def run():
        principal['user'] = {'role': 'blocked'}
        await channel._process_message({'headers': {'req_id': 'req-1'}}, image_body())
        principal['user'] = {'role': 'viewer'}
        manager._active_input_channels.clear()
        await channel._process_message({'headers': {'req_id': 'req-2'}}, image_body('message-2'))
        channel._download_image.assert_not_awaited()
        publish.assert_not_awaited()

    asyncio.run(run())


def test_pending_approval_replies_without_downloading_image(inbound_harness):
    channel, _manager, principal, publish = inbound_harness
    principal['user'] = None
    channel.send_message = AsyncMock()

    async def run():
        await channel._process_message({'headers': {'req_id': 'req-1'}}, image_body())
        channel._download_image.assert_not_awaited()
        publish.assert_not_awaited()
        assert channel.send_message.await_args.args[0].reply_to_message_id == 'message-1'

    asyncio.run(run())


def test_approved_message_downloads_before_publication(inbound_harness):
    channel, _manager, _principal, publish = inbound_harness

    async def run():
        await channel._process_message({'headers': {'req_id': 'req-1'}}, image_body())
        channel._download_image.assert_awaited_once()
        payload = json.loads(publish.await_args.args[1])
        assert payload['files'][0]['path'] == '/tmp/image.png'
        assert 'message-1' in channel._msgid_to_req

    asyncio.run(run())


def test_permission_revoked_during_download_is_rechecked(inbound_harness):
    channel, _manager, principal, publish = inbound_harness

    async def download(_image):
        principal['user'] = {'role': 'blocked'}
        return Attachment(kind='image', path='/tmp/image.png')

    channel._download_image.side_effect = download

    async def run():
        await channel._process_message({'headers': {'req_id': 'req-1'}}, image_body())
        publish.assert_not_awaited()
        assert 'message-1' not in channel._msgid_to_req

    asyncio.run(run())


def test_duplicate_inbound_message_is_dispatched_once():
    handler = AsyncMock(return_value=True)
    channel = adapter(handler)
    body = {'msgid': 'message-1', 'from': {'userid': 'person'},
            'msgtype': 'text', 'text': {'content': 'hello'}}

    async def run():
        await channel._process_message({'headers': {'req_id': 'req-1'}}, body)
        await channel._process_message({'headers': {'req_id': 'req-1'}}, body)
        handler.assert_awaited_once()

    asyncio.run(run())


def test_group_name_prefix_only_strips_exact_bot_name():
    handler = AsyncMock(return_value=True)
    channel = wecom.WecomAdapter('wecom-test', 'wecom', {'bot_name': '小助手'}, handler)

    async def run():
        for message_id, text in [('1', '@小助手 你好'), ('2', '@其他人 你好')]:
            body = {'msgid': message_id, 'from': {'userid': 'person'}, 'chattype': 'group',
                    'chatid': 'group', 'msgtype': 'text', 'text': {'content': text}}
            await channel._process_message({'headers': {'req_id': message_id}}, body)
        assert handler.await_args_list[0].args[0].text == '你好'
        assert handler.await_args_list[1].args[0].text == '@其他人 你好'

    asyncio.run(run())


class FakeClient:
    def __init__(self):
        self.is_connected = True
        self.disconnect_started = asyncio.Event()

    def disconnect(self):
        self.disconnect_started.set()


def test_same_request_id_replies_are_serialized():
    async def run():
        channel = adapter()
        client = FakeClient()
        channel._client = client
        channel._running = channel._authenticated = True
        active = 0
        maximum = 0

        async def send(_client):
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            await asyncio.sleep(0.01)
            active -= 1
            return {'errcode': 0, 'headers': {'req_id': 'req-1'}}

        await asyncio.gather(channel._send_request('req-1', send),
                             channel._send_request('req-1', send))
        assert maximum == 1
        assert not channel._reply_locks

    asyncio.run(run())


def test_repeated_cancellation_waits_for_disconnect(monkeypatch):
    monkeypatch.setattr(wecom, 'DISCONNECT_TIMEOUT', 0.5)

    async def run():
        channel = adapter()
        client = FakeClient()
        channel._client = client
        channel._running = channel._authenticated = True
        sending = asyncio.Event()

        async def send(_client):
            sending.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(channel._send_request('req-1', send))
        await sending.wait()
        task.cancel()
        await client.disconnect_started.wait()
        task.cancel()
        try:
            await asyncio.sleep(0.02)
            assert not task.done()
        finally:
            client.is_connected = False
            result = await asyncio.gather(task, return_exceptions=True)
        assert isinstance(result[0], asyncio.CancelledError)
        assert channel._client is None

    asyncio.run(run())


def test_disconnect_timeout_does_not_replace_cancellation(monkeypatch):
    monkeypatch.setattr(wecom, 'DISCONNECT_TIMEOUT', 0.01)

    async def run():
        channel = adapter()
        client = FakeClient()
        channel._client = client
        channel._running = channel._authenticated = True
        sending = asyncio.Event()

        async def send(_client):
            sending.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(channel._send_request('req-1', send))
        await sending.wait()
        task.cancel()
        result = await asyncio.gather(task, return_exceptions=True)
        assert isinstance(result[0], asyncio.CancelledError)

    asyncio.run(run())


def test_reply_timeout_reports_unknown_delivery_even_if_close_times_out(monkeypatch):
    monkeypatch.setattr(wecom, 'REPLY_ACK_TIMEOUT', 0.01)
    monkeypatch.setattr(wecom, 'DISCONNECT_TIMEOUT', 0.01)

    async def run():
        channel = adapter()
        channel._client = FakeClient()
        channel._running = channel._authenticated = True

        async def send(_client):
            await asyncio.Event().wait()

        with pytest.raises(wecom.WecomError, match='delivery is unknown'):
            await channel._send_request('req-1', send)
        assert channel.status() == 'disconnected'

    asyncio.run(run())


def test_invalid_reply_ack_is_rejected():
    async def run():
        channel = adapter()
        channel._client = FakeClient()
        channel._running = channel._authenticated = True
        send = AsyncMock(return_value={'errcode': 0, 'headers': {'req_id': 'wrong'}})
        with pytest.raises(wecom.WecomError, match='invalid or rejected ACK'):
            await channel._send_request('req-1', send)

    asyncio.run(run())


def test_connection_takeover_disables_watchdog_reconnect():
    async def run():
        channel = adapter()
        channel._client = FakeClient()
        channel._running = channel._authenticated = True
        channel._handle_event({'body': {'event': {'eventtype': 'disconnected_event'}}})
        assert channel.status() == 'disconnected'
        assert not channel.should_auto_reconnect()
        assert channel._client.disconnect_started.is_set()

    asyncio.run(run())
