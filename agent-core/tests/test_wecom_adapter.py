"""WeCom protocol, admission, delivery, lifecycle and QR regressions."""
import asyncio
import base64
import copy
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from contextlib import nullcontext

import pytest
from fastapi import HTTPException, Response

import config
from api import channel as api, inspection, motus_stream
from channel import acl, wecom_qr_onboarding as qr
from channel import manager as cm
from channel.adapter import Attachment, InboundMessage, OutboundMessage, PartialSendError
from channel.adapters import wecom as w

pytestmark = pytest.mark.asyncio
PNG = b'\x89PNG\r\n\x1a\nimage bytes'
CFG = {'id': 'test', 'platform': 'wecom', 'enabled': True, 'config': {'bot_id': 'bot', 'secret': 'old'}}


class Client:
    def __init__(self, fail_at=None, error=None):
        self.is_connected, self.hold_close = True, False
        self.closed, self.texts, self.commands = asyncio.Event(), [], []
        self.fail_at, self.error = fail_at, error

    def disconnect(self):
        self.closed.set()
        if not self.hold_close:
            self.is_connected = False

    async def reply_stream(self, frame, *, stream_id, content, finish):
        assert finish and len(content.encode()) <= w.TEXT_MAX_BYTES
        self.texts.append((content, stream_id, frame['headers']['req_id']))
        if len(self.texts) == self.fail_at:
            raise self.error
        return dict(errcode=0, headers=frame['headers'])

    async def reply(self, frame, body, cmd=None):
        self.commands.append((cmd, body))
        return dict(errcode=0, headers=frame['headers'], body={'upload_id': 'upload', 'media_id': 'media'})


def adapter(client=None, callback=None):
    value = w.WecomAdapter('test', 'wecom', {}, callback or AsyncMock(return_value=True))
    value._client, value._running = client or Client(), True
    value._msgid_to_req['message'] = w._ReplyContext('request', time.time())
    return value


def body(message='message', kind='text', text='hello', **fields):
    return dict(msgid=message, chattype='single', **{'from': {'userid': 'person'}},
                msgtype=kind, **{kind: {'content': text}}, **fields)


def outgoing(text='', **fields):
    return OutboundMessage('chat', text, reply_to_message_id='message', **fields)


class TestProtocol:
    @pytest.mark.parametrize('payload', [
        {'from': 'bad'}, {'text': 'bad'}, {'voice': 1, 'msgtype': 'voice'},
        {'mixed': 'bad', 'msgtype': 'mixed'}, {'mixed': {'msg_item': None}, 'msgtype': 'mixed'},
        {'mixed': {'msg_item': 1}, 'msgtype': 'mixed'},
    ])
    async def test_malformed_payload(self, payload):
        assert isinstance(adapter()._extract_inbound(body() | payload)[0], InboundMessage)

    async def test_mixed_prefix_and_dedup(self):
        channel = adapter()
        image = {'url': 'https://example.test/image'}
        mixed = body(kind='mixed') | {'mixed': {'msg_item': [None, 'bad',
            {'msgtype': 'text', 'text': {'content': 'hello'}}, {'msgtype': 'text', 'text': 1},
            {'msgtype': 'image', 'image': image}]}}
        message, images = channel._extract_inbound(mixed)
        assert message.text == 'hello' and images == [image]
        for index, text in enumerate(['你好', '@其他人 你好']):
            payload = body(str(index), text=text, chatid='group') | {'chattype': 'group'}
            await channel._process_message({'headers': {'req_id': str(index)}}, payload)
            await channel._process_message({'headers': {'req_id': str(index)}}, payload)
        assert [c.args[0].text for c in channel._on_message.await_args_list] == ['你好', '@其他人 你好']

    async def test_image_decryption_and_bounds(self):
        encrypted = base64.b64decode('xBUDIFYR4mXrnd6W80u3cHNW0AVJ3FdsPHAr1PA8490=')
        aeskey = 'AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8'
        assert w._decrypt_image(encrypted, aeskey) == PNG
        for data, secret in [(encrypted[:-1], aeskey), (encrypted, 'bad!'), (b'', aeskey)]:
            with pytest.raises(w.WecomError):
                w._decrypt_image(data, secret)

        async def chunks(_size):
            yield b'x' * (w.IMAGE_MAX_BYTES + 33)
        channel = adapter()
        response = SimpleNamespace(status=200, content=SimpleNamespace(iter_chunked=chunks))
        channel._session = SimpleNamespace(closed=False, get=lambda *a, **kw: nullcontext(response))
        for url, reason in [('https://evil.test/image', 'HTTPS'),
                            (f'https://{w.WECOM_IMAGE_HOST}/image', '10 MiB')]:
            with pytest.raises(w.WecomError, match=reason):
                await channel._download_image({'url': url})

    @pytest.mark.parametrize('state', ['blocked', 'inactive', 'pending', 'approved', 'revoked'])
    async def test_admission_before_media(self, monkeypatch, state):
        monkeypatch.setattr(config, 'main', {'channel_configs': [CFG], 'channel_settings': {'auto_approve': False}})
        user = {'role': 'blocked' if state == 'blocked' else 'viewer'}
        monkeypatch.setattr(acl, 'get_user', lambda *a: None if state == 'pending' else user)
        monkeypatch.setattr(acl, 'check_permission', lambda *a, **kw: (user['role'] != 'blocked', 'blocked'))
        runtime = cm.ChannelManager()
        runtime.sync_from_canvas = lambda: None
        runtime._active_input_channels = set() if state == 'inactive' else {'test'}
        runtime._set_last_context = runtime._record_chat_exchange = lambda *a, **kw: None
        publish = AsyncMock()
        monkeypatch.setattr(inspection, 'publish_to_topic', publish)
        monkeypatch.setattr(motus_stream, 'push_event', AsyncMock())
        channel = adapter(callback=runtime._on_inbound_message)
        runtime._adapters['test'] = channel
        async def download(_image):
            if state == 'revoked':
                user['role'] = 'blocked'
            return Attachment(kind='image', path='/tmp/image.png')
        channel._download_image, channel.send_message = AsyncMock(side_effect=download), AsyncMock()
        await channel._process_message({'headers': {'req_id': 'request'}}, body(kind='image'))
        assert channel._download_image.await_count == int(state in ('approved', 'revoked'))
        assert publish.await_count == int(state == 'approved')
        if state == 'pending':
            assert channel.send_message.await_args.args[0].reply_to_message_id == 'message'
        if state == 'approved':
            assert json.loads(publish.await_args.args[1])['files'][0]['path'] == '/tmp/image.png'

    async def test_reply_serialization_and_ack(self):
        channel, active, maximum = adapter(), 0, 0
        async def send(_client):
            nonlocal active, maximum
            active += 1
            maximum = max(active, maximum)
            await asyncio.sleep(0)
            active -= 1
            return {'errcode': 0, 'headers': {'req_id': 'request'}}
        await asyncio.gather(*(channel._send_request('request', send) for _ in range(3)))
        assert maximum == 1 and not channel._reply_locks
        with pytest.raises(w.WecomError, match='ACK'):
            await channel._send_request('request', AsyncMock(return_value={'errcode': 0}))
        channel._handle_event({'body': {'event': {'eventtype': 'disconnected_event'}}})
        assert not channel.should_auto_reconnect() and channel.status() == 'disconnected'

    @pytest.mark.parametrize('mode', ['cancel', 'repeated-cancel', 'close-timeout', 'ack-timeout'])
    async def test_failed_send_cleanup(self, monkeypatch, mode):
        monkeypatch.setattr(w, 'DISCONNECT_TIMEOUT', 0.05)
        monkeypatch.setattr(w, 'REPLY_ACK_TIMEOUT', 0.05)
        channel = adapter()
        client = channel._client
        client.hold_close = True
        task = asyncio.create_task(channel._send_request('request', lambda _client: asyncio.sleep(60)))
        await asyncio.sleep(0)
        if mode != 'ack-timeout':
            task.cancel()
        await asyncio.wait_for(client.closed.wait(), timeout=5)
        if mode == 'repeated-cancel':
            task.cancel()
            await asyncio.sleep(0.01)
            assert not task.done()
        if mode in ('cancel', 'repeated-cancel'):
            client.is_connected = False
        result, = await asyncio.gather(task, return_exceptions=True)
        assert isinstance(result, w.WecomError if mode == 'ack-timeout' else asyncio.CancelledError)
        if mode == 'ack-timeout':
            assert 'delivery is unknown' in str(result)
        assert channel._client is None

    @pytest.mark.parametrize('text', ['a' * 20480, 'a' * 20481, '汉' * 7000,
        'a' * 20479 + '😀汉尾', '汉' * 6826 + 'ab', '😀' * 10241])
    async def test_text_chunks(self, text):
        client = Client()
        await adapter(client).send_message(outgoing(text))
        assert ''.join(p[0] for p in client.texts) == text
        assert len({p[1] for p in client.texts}) == len(client.texts)
        assert all(p[2] == 'request' for p in client.texts)

    async def test_caption_and_media_commands(self, tmp_path):
        path = tmp_path / 'image.png'
        path.write_bytes(PNG)
        client = Client()
        await adapter(client).send_message(outgoing('说明', files=[Attachment(
            kind='image', path=str(path), caption='汉' * 7000)]))
        assert ''.join(p[0] for p in client.texts) == '说明\n' + '汉' * 7000
        assert [c[0] for c in client.commands] == [
            'aibot_upload_media_init', 'aibot_upload_media_chunk', 'aibot_upload_media_finish', None]
        assert base64.b64decode(client.commands[1][1]['base64_data']) == PNG

    @pytest.mark.parametrize('failure', ['first', 'later', 'timeout', 'image'])
    async def test_partial_delivery(self, failure):
        error = TimeoutError() if failure == 'timeout' else RuntimeError('Reply ack error: errcode=40058, errmsg=no')
        client = Client(fail_at=1 if failure == 'first' else 2, error=error)
        channel = adapter(client)
        channel._upload_reply_image = AsyncMock(side_effect=w.WecomError('upload failed'))
        if failure == 'image':
            client.fail_at = None
        text = 'a' * (20481 if failure in ('first', 'image') else 40961)
        with pytest.raises(w.WecomError if failure == 'first' else PartialSendError) as caught:
            await channel.send_message(outgoing(text, image_bytes=PNG))
        if failure == 'first':
            assert 'errcode=40058' in str(caught.value)
        else:
            assert caught.value.sent == (['text part 1/2', 'text part 2/2'] if failure == 'image'
                                         else ['text part 1/3'])
            assert 'image 1' in str(caught.value)
            if failure != 'image':
                assert 'text part 3/3: not sent' in str(caught.value)
        if failure == 'timeout':
            assert 'delivery is unknown' in str(caught.value) and channel.status() == 'disconnected'
        if failure != 'image':
            channel._upload_reply_image.assert_not_awaited()

    async def test_python310_timeouts(self, monkeypatch):
        class LegacyTimeoutError(Exception):
            pass
        # Python 3.10's asyncio timeout is distinct from the built-in exception.
        monkeypatch.setattr(asyncio, 'TimeoutError', LegacyTimeoutError)
        channel = adapter()
        client = channel._client
        with pytest.raises(w.WecomError, match='delivery is unknown'):
            await channel._send_request('request', AsyncMock(side_effect=LegacyTimeoutError()))
        assert channel._client is None
        client.on = lambda *args: None
        client.connect = AsyncMock(side_effect=LegacyTimeoutError())
        channel.config.update(CFG['config'])
        monkeypatch.setattr(channel, '_create_client', lambda *args: client)
        with pytest.raises(w.WecomError, match='subscription timed out'):
            await channel.start()
        monkeypatch.setattr(qr, '_scan', AsyncMock(side_effect=LegacyTimeoutError()))
        session = qr.WecomSession(requested_channel_id='timeout')
        await qr._run(session)
        assert session.state == 'expired'


@pytest.fixture
def lifecycle(monkeypatch):
    monkeypatch.setattr(config, 'main', {'channel_configs': [copy.deepcopy(CFG)]})
    monkeypatch.setattr(cm, '_get_channel_configs', lambda: copy.deepcopy(config.main['channel_configs']))
    runtime = cm.ChannelManager()
    monkeypatch.setattr(api, 'manager', runtime)
    state = SimpleNamespace(runtime=runtime, created=[], stopped=[], failures=set(),
                            auth=asyncio.Event(), cleaning=asyncio.Event(), cleanup=asyncio.Event())
    state.cleanup.set()
    async def stop(channel):
        channel._client, channel._running = None, False
        state.stopped.append(channel)
        state.cleaning.set()
        await state.cleanup.wait()
    async def start(channel):
        state.created.append(channel)
        await state.auth.wait()
        channel._client, channel._running = Client(), True
        if channel.config['secret'] in state.failures:
            state.failures.discard('old')
            await stop(channel)
            raise ConnectionError('credentials rejected')
    monkeypatch.setattr(w.WecomAdapter, 'start', start)
    monkeypatch.setattr(w.WecomAdapter, 'stop', stop)
    return state


async def change(action):
    if action in ('stop', 'delete'):
        await getattr(api, action + '_channel')('test')
    else:
        await api.update_channel('test', api.UpdateChannelReq(config={'bot_id': 'bot', 'secret': action}))


class TestLifecycle:
    @pytest.mark.parametrize('old_fails', [False, True])
    @pytest.mark.parametrize('updates,cleanup', [
        (['stop'], None), (['delete'], None), (['new'], None), (['mid', 'new'], None),
        (['new', 'stop'], None), (['new', 'delete'], None), (['rejected'], None),
        (['mid'], 'new'), (['mid'], 'old'), (['mid'], 'stop'), (['mid'], 'delete'),
    ])
    async def test_configuration_changes(self, lifecycle, old_fails, updates, cleanup):
        s = lifecycle
        if old_fails:
            s.failures.add('old')
        if updates == ['rejected']:
            s.failures.add('rejected')
        if cleanup:
            s.cleanup.clear()
        task = asyncio.create_task(s.runtime.restart_adapter('test'))
        await asyncio.sleep(0)
        await (s.runtime._check_one('test') if old_fails else s.runtime.restart_adapter('test'))
        assert len(s.created) == 1
        for action in updates:
            await change(action)
        s.auth.set()
        if cleanup:
            await s.cleaning.wait()
            assert len(s.created) == 1
            await change(cleanup)
            s.cleanup.set()
        await asyncio.wait_for(task, 2)
        current = cm.get_channel_config('test')
        assert not s.runtime._starting and all(not a._running for a in s.stopped)
        if current and current['enabled']:
            if not s.runtime._adapters:
                assert current['status'] == 'error'
                s.failures.clear()
                await s.runtime._check_one('test')
            assert len(s.created) == (3 if updates == ['rejected'] else 2)
            assert s.runtime._adapters['test'].config['secret'] == current['config']['secret']
            assert s.runtime._adapters['test'].status() == 'connected'
        else:
            assert len(s.created) == 1 and not s.runtime._adapters
            assert current is None or current['status'] == 'stopped'
        await s.runtime.stop()


class TestQR:
    async def test_qr_session_reservation(self, monkeypatch):
        monkeypatch.setattr(config, 'main', {'channel_configs': []})
        monkeypatch.setattr(qr, '_SESSIONS', {})
        async def wait(_session):
            await asyncio.Event().wait()
        monkeypatch.setattr(qr, '_run', wait)
        first, second = await asyncio.gather(qr.start('test'), qr.start('test'), return_exceptions=True)
        assert isinstance(first, dict) and isinstance(second, ValueError)
        qr.get(first['session_id']).cancel()
        replacement = await qr.start('test')
        assert replacement['session_id'] != first['session_id']
        qr.get(replacement['session_id']).cancel()
        await asyncio.gather(*(s.task for s in qr._SESSIONS.values()), return_exceptions=True)
        session = qr.WecomSession(requested_channel_id='test')
        session.cancel()
        assert session.state == 'cancelled' and not session.qr

    @pytest.mark.parametrize('existing,status', [(None, 'saved'), ('same-id', 'id_conflict'), ('same-bot', 'duplicate')])
    async def test_qr_save(self, monkeypatch, existing, status):
        entries = [] if not existing else [dict(CFG, id='test' if existing == 'same-id' else 'existing',
                                               config={'bot_id': 'bot' if existing == 'same-bot' else 'other'})]
        monkeypatch.setattr(config, 'main', {'channel_configs': entries})
        monkeypatch.setattr(qr, '_scan', AsyncMock(return_value=('bot', 'secret')))
        runtime = SimpleNamespace(_adapters={}, restart_adapter=AsyncMock())
        monkeypatch.setattr(qr, 'manager', runtime)
        monkeypatch.setattr(qr, '_SETUP_LOCK', asyncio.Lock())
        session = qr.WecomSession(requested_channel_id='test')
        await qr._run(session)
        assert session.state == status and not session.qr and 'secret' not in str(session.snapshot())
        assert runtime.restart_adapter.await_count == int(existing is None)
        if not existing:
            assert entries[0]['config'] == {'bot_id': 'bot', 'secret': 'secret'}

    async def test_qr_api_and_invalid_credentials(self, monkeypatch):
        monkeypatch.setattr(api.auth, 'is_enabled', lambda: False)
        with pytest.raises(HTTPException) as denied:
            api._wecom_setup()
        assert denied.value.status_code == 403
        setup = SimpleNamespace(start=AsyncMock(return_value={'session_id': 'session'}),
                                get=lambda _id: None)
        monkeypatch.setattr(api, '_wecom_setup', lambda: setup)
        response = Response()
        await api.start_wecom_qr(api.WecomQRStartReq(channel_id='test'), response)
        setup.start.assert_awaited_with('test')
        assert response.headers['cache-control'] == 'no-store'
        # The status/cancel route is shared with QQ; an unknown platform or session is a 404.
        for platform in ('wecom', 'nope'):
            with pytest.raises(HTTPException) as missing:
                await api.qr_session(platform, 'status', api.QRSessionRef(session_id='s' * 43), Response())
            assert missing.value.status_code == 404
        monkeypatch.setattr(qr.aiohttp, 'ClientSession', lambda **kw: nullcontext())
        monkeypatch.setattr(qr, '_get_json', AsyncMock(side_effect=[
            {'scode': 'code', 'auth_url': 'https://example.test'},
            {'status': 'success', 'bot_info': {'botid': 'bot', 'secret': ''}},
        ]))
        with pytest.raises(ValueError, match='credentials'):
            await qr._scan(qr.WecomSession(requested_channel_id='test'))
