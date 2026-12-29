"""Fanshi+ webhook and native channel transport regressions."""

import base64
from contextlib import asynccontextmanager
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

from api import channel  # noqa: E402
from channel import media  # noqa: E402
from channel.adapter import ChannelConfigError, OutboundMessage, PartialSendError  # noqa: E402
from channel.adapters.fanshi import FanshiAdapter, MAX_CALLBACK_BYTES  # noqa: E402
from channel.manager import ChannelManager, _ADAPTER_CLASSES  # noqa: E402


AES_KEY = bytes(range(24))
PATH_KEY = 'x' * 48
GROUP_ID = '9007199254740991'


def _settings():
    return {
        'robot_account': 'test-robot',
        'group_id': GROUP_ID,
        'webhook_url': 'https://www.qingzhouim.com/bot/webhook/test',
        'callback_key': PATH_KEY,
        'encoding_aes_key': base64.b64encode(AES_KEY).decode('ascii'),
    }


def _encrypted_event(group, message_id):
    event = {'eventtype': 'MESSAGE_RECEIVE', 'groupid': int(group), 'message': {
        'header': {
            'totype': 'GROUP', 'toid': int(group), 'fromuserid': 'alice',
            'messageid': message_id,
        },
        'body': [{'type': 'AT'}, {'type': 'TEXT', 'content': '你好'}],
    }}
    padder = padding.PKCS7(128).padder()
    raw = padder.update(json.dumps(event).encode()) + padder.finalize()
    encryptor = Cipher(algorithms.AES(AES_KEY), modes.ECB()).encryptor()
    return base64.b64encode(encryptor.update(raw) + encryptor.finalize())


class FanshiWebhookTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = FastAPI()
        app.include_router(channel.router, prefix='/api')
        self.client = AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False), base_url='http://test')
        self.addAsyncCleanup(self.client.aclose)
        self.received = mock.AsyncMock(return_value=True)
        self.secondary = mock.AsyncMock(return_value=True)
        self.adapter = FanshiAdapter('qa', 'fanshi', _settings(), self.received)
        self.other = FanshiAdapter('other', 'fanshi', {
            **_settings(), 'group_id': '31', 'callback_key': 'y' * 48,
        }, self.secondary)
        for adapter in (self.adapter, self.other):
            await adapter.start()
            self.addAsyncCleanup(adapter.stop)
        patch = mock.patch.dict(channel.manager._adapters, {'qa': self.adapter, 'other': self.other})
        patch.start()
        self.addCleanup(patch.stop)
        self.url = f'/api/channel/webhook/fanshi/qa/test-robot/{PATH_KEY}'

    async def test_add_multiple_groups_without_returning_credentials(self):
        with mock.patch.object(channel.config, 'main', {}):
            for group_id in ('31', '32'):
                response = await self.client.post('/api/channel/add', json={
                    'id': 'group-' + group_id, 'platform': 'fanshi',
                    'config': {**_settings(), 'group_id': group_id},
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()['channel']['config'], {
                    'robot_account': 'test-robot', 'group_id': group_id,
                })
            response = await self.client.get('/api/channel/list')
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                [entry['detail']['group_id']['value'] for entry in response.json()['channels']], ['31', '32'],
            )
            first = response.json()['channels'][0]
            self.assertEqual(first['platform_label'], '范式+')
            self.assertEqual(first['detail'], {
                'group_id': {'label': '群 ID', 'value': '31'},
                'robot_account': {'label': '机器人', 'value': 'test-robot'},
            })
            self.assertNotIn('group_id', first)
            self.assertNotIn('robot_account', first)
            for secret in ('webhook_url', 'callback_key', 'encoding_aes_key'):
                self.assertNotIn(secret, response.text)
            response = await self.client.put('/api/channel/group-31', json={
                'config': {**_settings(), 'webhook_url': 'https://wrong.example/private'},
            })
            self.assertEqual(response.status_code, 400)
            self.assertEqual(channel.get_channel_config('group-31')['config']['group_id'], '31')

            response = await self.client.post('/api/channel/add', json={
                'id': 'bad-webhook', 'platform': 'fanshi',
                'config': {**_settings(), 'webhook_url': 'https://attacker.example/hook'},
            })
            self.assertEqual(response.status_code, 400)
            self.assertNotIn(PATH_KEY, response.text)

    async def test_group_id_range_is_enforced_on_add_and_update(self):
        with mock.patch.object(channel.config, 'main', {}):
            for group_id in ('1', '1234567', GROUP_ID):
                response = await self.client.post('/api/channel/add', json={
                    'id': 'group-' + group_id, 'platform': 'fanshi',
                    'config': {**_settings(), 'group_id': group_id},
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()['channel']['config']['group_id'], group_id)

            for group_id in ('0', '9007199254740992', '9007199254740993'):
                with self.subTest(group_id=group_id):
                    config = {**_settings(), 'group_id': group_id}
                    response = await self.client.post('/api/channel/add', json={
                        'id': 'invalid', 'platform': 'fanshi', 'config': config,
                    })
                    self.assertEqual(response.status_code, 400)
                    self.assertIn(GROUP_ID, response.json()['detail'])
                    self.assertIsNone(channel.get_channel_config('invalid'))

                    response = await self.client.put('/api/channel/group-1', json={'config': config})
                    self.assertEqual(response.status_code, 400)
                    self.assertIn(GROUP_ID, response.json()['detail'])
                    self.assertEqual(channel.get_channel_config('group-1')['config']['group_id'], '1')

    async def test_unsafe_stored_group_id_cannot_start(self):
        adapter = FanshiAdapter('legacy', 'fanshi', {
            **_settings(), 'group_id': '9007199254740993',
        }, mock.AsyncMock())
        with self.assertRaisesRegex(ChannelConfigError, GROUP_ID):
            await adapter.start()
        self.assertFalse(adapter.is_running)
        self.assertIsNone(adapter._session)

    async def test_update_uses_registered_adapter_and_keeps_credentials_private(self):
        with mock.patch.object(channel.config, 'main', {}), mock.patch.dict(
            _ADAPTER_CLASSES, {'another': FanshiAdapter},
        ):
            channel.add_channel_config('group', 'another', _settings())
            response = await self.client.put('/api/channel/group', json={
                'config': {**_settings(), 'group_id': '0031'},
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['channel']['config'],
                             {'robot_account': 'test-robot', 'group_id': '31'})
            self.assertEqual(channel.get_channel_config('group')['config']['callback_key'], PATH_KEY)
            response = await self.client.put('/api/channel/group', json={'platform': 'telegram'})
            self.assertEqual(response.status_code, 400)
            self.assertNotIn(PATH_KEY, response.text)

    async def test_registered_adapter_redacts_added_and_updated_config_by_default(self):
        channel_id = 'test-telegram'
        original_config = {'bot_token': 'test-original-token'}
        updated_config = {'bot_token': 'test-updated-token'}

        with mock.patch.object(channel.config, 'main', {}):
            response = await self.client.post('/api/channel/add', json={
                'id': channel_id, 'platform': 'telegram',
                'config': original_config, 'enabled': False,
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['channel']['config'], {})
            self.assertEqual(channel.get_channel_config(channel_id)['config'], original_config)

            response = await self.client.put(f'/api/channel/{channel_id}', json={
                'config': updated_config,
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['channel']['config'], {})
            self.assertEqual(channel.get_channel_config(channel_id)['config'], updated_config)

    async def test_missing_adapter_never_exposes_saved_config(self):
        with mock.patch.object(channel.config, 'main', {}), mock.patch.dict(_ADAPTER_CLASSES):
            channel.add_channel_config('group', 'fanshi', _settings())
            del _ADAPTER_CLASSES['fanshi']
            response = await self.client.put('/api/channel/group', json={'enabled': False})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['channel']['config'], {})
            listing = await self.client.get('/api/channel/list')
            self.assertEqual(listing.status_code, 200)
            self.assertNotIn(PATH_KEY, listing.text)
            self.assertEqual(listing.json()['channels'][0]['detail'], {})
            self.assertEqual(channel.get_channel_config('group')['config'], _settings())

    async def test_adapter_list_details_cannot_shadow_channel_status(self):
        from channel.adapter import ChannelAdapter

        class StatusAdapter(ChannelAdapter):
            STATUS_CONFIG_FIELDS = {'id': 'Local ID', 'platform': 'Local platform',
                                    'status': 'Local status', 'enabled': 'Local enabled'}

            @classmethod
            def public_config(cls, config):
                return {**config, 'unlisted': 'must stay private'}

        with mock.patch.object(channel.config, 'main', {}), mock.patch.dict(
            _ADAPTER_CLASSES, {'test-status': StatusAdapter},
        ):
            values = {'id': 'local', 'platform': 'local-platform',
                      'status': 'local-status', 'enabled': True}
            channel.add_channel_config('test', 'test-status', values)
            listing = await self.client.get('/api/channel/list')
            self.assertEqual(listing.status_code, 200)
            entry = listing.json()['channels'][0]
            self.assertEqual(entry['id'], 'test')
            self.assertEqual(entry['platform'], 'test-status')
            self.assertEqual(entry['status'], 'disconnected')
            self.assertFalse(entry['enabled'])
            self.assertEqual(entry['detail'], {
                key: {'label': label, 'value': values[key]}
                for key, label in StatusAdapter.STATUS_CONFIG_FIELDS.items()
            })
            self.assertNotIn('unlisted', listing.text)

    async def test_degraded_listener_reports_its_reason_and_connected_lan_stays_clear(self):
        manager = ChannelManager()
        manager._adapters['qa'] = self.adapter
        manager._health['lan'] = (True, 'no peers paired')
        with mock.patch.object(channel.config, 'main', {}):
            channel.add_channel_config('qa', 'fanshi', _settings(), enabled=True)
            channel.add_channel_config('lan', 'lan', {})
            self.assertEqual(await manager.ensure_connected('qa'), (True, ''))
            listener, lan = manager.get_status()
            self.assertEqual(listener['status'], 'degraded')
            self.assertEqual(listener['health_error'],
                             'webhook listener; inbound reachability unverified')
            self.assertEqual(lan['health_error'], '')
            manager._health['lan'] = (False, 'offline')
            self.assertEqual(manager.get_status()[1]['health_error'], 'offline')

    async def test_challenge_echo_requires_matching_account_and_key(self):
        for method, kwargs in (
            ('GET', {'params': {'echostr': 'hello+你好'}}),
            ('POST', {'data': {'echostr': 'hello+你好'}}),
        ):
            response = await self.client.request(method, self.url, **kwargs)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, 'hello+你好'.encode())
            self.assertEqual(response.headers['cache-control'], 'no-store')

        for path in (self.url.replace(PATH_KEY, 'z' * 48),
                     self.url.replace('test-robot', 'other-robot'),
                     self.url.replace('/qa/', '/other/')):
            response = await self.client.get(path, params={'echostr': 'echo'})
            self.assertEqual(response.status_code, 404)
        response = await self.client.post(self.url, content=b'bad ciphertext')
        self.assertEqual(response.status_code, 400)
        response = await self.client.post(self.url, content=b'x' * (MAX_CALLBACK_BYTES + 1))
        self.assertEqual(response.status_code, 413)
        self.received.assert_not_awaited()
        self.secondary.assert_not_awaited()

    async def test_group_and_message_identity_survive_native_routing(self):
        await self.adapter.accept_event({
            'eventtype': 'MESSAGE_RECEIVE', 'groupid': int(GROUP_ID), 'message': {
                'header': {
                    'totype': 'GROUP', 'toid': int(GROUP_ID), 'fromuserid': 'test-robot',
                    'fromtype': 'BOT', 'messageid': 'self-message',
                },
                'body': [{'type': 'TEXT', 'content': 'robot reply'}],
            },
        })
        self.received.assert_not_awaited()

        response = await self.client.post(self.url, content=_encrypted_event('31', 2))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.adapter.status(), 'degraded')
        self.assertEqual(self.adapter._drop_counts['wrong group'], 1)
        self.received.assert_not_awaited()

        body = _encrypted_event(GROUP_ID, 9007199254740997)
        for payload in (body, body):
            response = await self.client.post(self.url, content=payload)
            self.assertEqual(response.status_code, 200)

        self.assertEqual(self.adapter.status(), 'connected')
        self.received.assert_awaited_once()
        message = self.received.await_args.args[0]
        self.assertEqual((message.channel_id, message.chat_id, message.message_id),
                         ('qa', GROUP_ID, '9007199254740997'))
        self.assertEqual((message.user_id, message.text), ('alice', '你好'))
        self.secondary.assert_not_awaited()

    async def test_unadmitted_message_keeps_listener_unverified(self):
        self.received.return_value = None
        response = await self.client.post(self.url, content=_encrypted_event(GROUP_ID, 8))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.adapter.status(), 'degraded')

    async def test_invalid_config_fails_once_without_retry(self):
        class BadConfigAdapter(FanshiAdapter):
            starts = 0

            async def start(self):
                type(self).starts += 1
                raise ChannelConfigError('bad fanshi config')

        manager = ChannelManager()
        manager._push_error = mock.AsyncMock()
        with mock.patch.object(channel.config, 'main', {}), \
             mock.patch.dict(_ADAPTER_CLASSES, {'bad-fanshi': BadConfigAdapter}):
            await manager._start_adapter_once(
                {'id': 'bad', 'platform': 'bad-fanshi', 'config': {}}, retries=3, delay=0)
        self.assertEqual(BadConfigAdapter.starts, 1)
        self.assertEqual(manager._health['bad'], (False, 'bad fanshi config'))
        self.assertNotIn('bad', manager._adapters)

    async def test_internal_value_error_is_not_reported_as_bad_request(self):
        self.received.side_effect = ValueError('inbound processing failed')
        response = await self.client.post(self.url, content=_encrypted_event(GROUP_ID, 7))
        self.assertEqual(response.status_code, 500)


class MultiChannelReplyTest(unittest.IsolatedAsyncioTestCase):
    async def test_proactive_bot_routes_only_to_a_unique_wired_owner(self):
        manager = ChannelManager()
        peer = {'id': 'peer', 'chat_id': 'oc_target', 'open_id': 'ou_peer'}
        other = {'id': 'other', 'platform': 'feishu', 'trusted_bots': [{'id': 'another'}]}
        settings = {
            'channel_configs': [
                {'id': 'owner', 'platform': 'feishu', 'trusted_bots': [peer],
                 'bot_to_bot_enabled': True},
                {'id': 'fanshi', 'platform': 'fanshi'}, other,
            ],
            'tool_config:channel:channel_reply:a': {'channel_id': 'owner'},
            'tool_config:channel:channel_reply:b': {'channel_id': 'fanshi'},
            'tool_config:channel:channel_reply:c': {'channel_id': 'other'},
        }
        sender = mock.AsyncMock()
        manager._adapters['owner'] = mock.Mock(platform='feishu', send_message=sender)
        with mock.patch.object(channel.config, 'main', settings):
            for cards in (['a', 'b'], ['b', 'a'], ['a', 'c'], ['c', 'a']):
                self.assertEqual(manager.resolve_reply_instance(cards, trusted_bot_id='peer'),
                                 ('a', ''))
            result = await manager.send_reply('a', text='任务', trusted_bot_id='peer')
            self.assertIn('Reply sent to owner', result)
            self.assertEqual(sender.await_args.args[0].chat_id, 'oc_target')
            self.assertIn('unknown trusted_bot_id', manager.resolve_reply_instance(
                ['b', 'c'], trusted_bot_id='peer')[1])
            self.assertIn('not both', manager.resolve_reply_instance(
                ['a', 'b'], 'msg', trusted_bot_id='peer')[1])
            other['trusted_bots'] = [{**peer, 'chat_id': 'oc_different'}]
            self.assertIn('multiple channels', manager.resolve_reply_instance(
                ['a', 'c'], trusted_bot_id='peer')[1])
            sender.assert_awaited_once()

    async def test_route_replies_to_source_channel_in_either_binding_order(self):
        manager = ChannelManager()
        settings = {
            'channel_configs': [{'id': 'fanshi', 'platform': 'fanshi'},
                                {'id': 'feishu', 'platform': 'feishu'}],
            'tool_config:channel:channel_reply:card-fanshi': {'channel_id': 'fanshi'},
            'tool_config:channel:channel_reply:card-feishu': {'channel_id': 'feishu'},
        }
        fanshi_id = '9007199254740997'
        feishu_id = 'om_feishu'
        send_fanshi, send_feishu = mock.AsyncMock(), mock.AsyncMock()
        manager._adapters = {
            'fanshi': mock.Mock(platform='fanshi', send_message=send_fanshi),
            'feishu': mock.Mock(platform='feishu', send_message=send_feishu),
        }

        with mock.patch.object(channel.config, 'main', settings):
            manager._set_last_context('fanshi', '31', 'alice', message_id=fanshi_id)
            manager._set_last_context('feishu', 'oc_group', 'bob', message_id=feishu_id)
            cards = ['card-fanshi', 'card-feishu']
            for order in (cards, cards[::-1]):
                for platform, message_id in (('fanshi', fanshi_id), ('feishu', feishu_id)):
                    card, error = manager.resolve_reply_instance(order, message_id)
                    self.assertEqual((card, error), (f'card-{platform}', ''))
                    result = await manager.send_reply(
                        card, text=f'{platform} reply', source_message_id=message_id)
                    self.assertIn(f'Reply sent to {platform}', result)

            self.assertIn('no channel_reply card',
                          manager.resolve_reply_instance(['card-feishu'], fanshi_id)[1])
            self.assertIn('unknown or expired',
                          manager.resolve_reply_instance(cards, 'unknown')[1])
            manager._set_last_context('feishu', 'oc_group', 'bob', message_id=fanshi_id)
            self.assertIn('matches multiple channels',
                          manager.resolve_reply_instance(cards, fanshi_id)[1])

        for sender, chat_id, message_id in ((send_fanshi, '31', fanshi_id),
                                            (send_feishu, 'oc_group', feishu_id)):
            self.assertEqual(sender.await_count, 2)
            self.assertEqual(
                [(call.args[0].chat_id, call.args[0].reply_to_message_id)
                 for call in sender.await_args_list], [(chat_id, message_id)] * 2)


class FanshiReplyTest(unittest.IsolatedAsyncioTestCase):
    def test_image_limit_is_checked_before_sending(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            'event.desktop._ALLOWED_DIRS', [str(pathlib.Path(directory).resolve())],
        ):
            path = pathlib.Path(directory) / 'image.png'
            path.write_bytes(b'x' * 749_997)
            files, errors = media.resolve_outbound([str(path)], 'fanshi')
            self.assertEqual((len(files), errors), (1, []))
            path.write_bytes(b'x' * 749_998)
            files, errors = media.resolve_outbound([str(path)], 'fanshi')
            self.assertEqual(files, [])
            self.assertIn('749997 bytes', errors[0])

    async def test_reply_targets_saved_group_and_reports_partial_delivery(self):
        adapter = FanshiAdapter('qa', 'fanshi', _settings(), mock.AsyncMock())
        await adapter.start()
        self.addAsyncCleanup(adapter.stop)
        posted = []

        @asynccontextmanager
        async def post(url, *, json, allow_redirects):
            self.assertEqual(url, _settings()['webhook_url'])
            self.assertFalse(allow_redirects)
            posted.append(json)
            response = mock.Mock(status=200)
            result = b'{"errcode":0}' if len(posted) == 1 else b'{"errcode":0,"data":{"fail":[1]}}'
            response.content.iter_chunked.return_value = _chunks(result)
            yield response

        with mock.patch.object(adapter._session, 'post', side_effect=post):
            with self.assertRaises(ValueError):
                await adapter.send_message(OutboundMessage(chat_id='31', text='你好'))
            self.assertEqual(posted, [])
            with self.assertRaises(PartialSendError) as failure:
                await adapter.send_message(OutboundMessage(
                    chat_id=GROUP_ID, text='你好', image_bytes=b'\x89PNG\r\n\x1a\nimage',
                ))
            self.assertEqual(failure.exception.sent, ['文本'])

        messages = [payload['message'] for payload in posted]
        self.assertEqual([message['header']['toid'] for message in messages], [[int(GROUP_ID)]] * 2)
        for payload in posted:
            self.assertIn(f'"toid": [{GROUP_ID}]', json.dumps(payload))
        self.assertEqual([message['body'][0]['type'] for message in messages], ['TEXT', 'IMAGE'])


async def _chunks(body):
    yield body
