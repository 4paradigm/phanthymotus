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
from channel.adapter import OutboundMessage, PartialSendError  # noqa: E402
from channel.adapters.fanshi import FanshiAdapter, MAX_CALLBACK_BYTES  # noqa: E402


AES_KEY = bytes(range(24))
PATH_KEY = 'x' * 48
GROUP_ID = '9007199254740993'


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
        self.client = AsyncClient(transport=ASGITransport(app=app), base_url='http://test')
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
                [entry['group_id'] for entry in response.json()['channels']], ['31', '32'],
            )
            response = await self.client.put('/api/channel/group-31', json={
                'config': {**_settings(), 'webhook_url': 'https://wrong.example/private'},
            })
            self.assertEqual(response.status_code, 400)
            self.assertEqual(channel.get_channel_config('group-31')['config']['group_id'], '31')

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
        body = _encrypted_event(GROUP_ID, 9007199254740997)
        for payload in (body, body, _encrypted_event('31', 2)):
            response = await self.client.post(self.url, content=payload)
            self.assertEqual(response.status_code, 200)

        self.received.assert_awaited_once()
        message = self.received.await_args.args[0]
        self.assertEqual((message.channel_id, message.chat_id, message.message_id),
                         ('qa', GROUP_ID, '9007199254740997'))
        self.assertEqual((message.user_id, message.text), ('alice', '你好'))
        self.secondary.assert_not_awaited()


class FanshiReplyTest(unittest.IsolatedAsyncioTestCase):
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
        self.assertEqual([message['body'][0]['type'] for message in messages], ['TEXT', 'IMAGE'])


async def _chunks(body):
    yield body
