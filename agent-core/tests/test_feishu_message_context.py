"""Feishu group images are context for a later @ request."""

import json
import asyncio
import os
import pathlib
import sys
import unittest
import tempfile
from contextlib import ExitStack
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
with patch.dict(os.environ, DB_PATH=':memory:'):
    import config

import collector  # noqa: E402
from api import channel as channel_api  # noqa: E402
from api import inspection, motus_stream  # noqa: E402
from channel import acl, store  # noqa: E402
from channel.adapter import Attachment, InboundMessage, KIND_IMAGE  # noqa: E402
from channel.adapters.feishu import FeishuAdapter  # noqa: E402
from channel.manager import ChannelManager  # noqa: E402


_CHANNEL_ID = 'feishu_test'
_CHAT_ID = 'oc_group'
_CURRENT_TIME = 1_700_000_000_500


def _adapter(on_message, **settings):
    adapter = FeishuAdapter(_CHANNEL_ID, 'feishu', settings, on_message)
    adapter._request = AsyncMock()
    adapter._download = AsyncMock(return_value=Attachment(kind=KIND_IMAGE, path='/photo.jpg'))
    return adapter


def _inbound(*, sender_type='user', chat_type='group'):
    return InboundMessage(
        platform='feishu', channel_id=_CHANNEL_ID, chat_id=_CHAT_ID,
        user_id='ou_alice', display_name='Alice', text='请看上面的图片',
        message_id='om_current', sender_type=sender_type, chat_type=chat_type,
        create_time=str(_CURRENT_TIME),
    )


def _history_item(message_id, age_ms, *, chat_id=_CHAT_ID, image_key='', deleted=False):
    content = {'image_key': image_key} if image_key else {'text': message_id}
    return {
        'message_id': message_id, 'create_time': str(_CURRENT_TIME - age_ms),
        'chat_id': chat_id, 'msg_type': 'image' if image_key else 'text',
        'sender': {'id': 'ou_bob', 'id_type': 'open_id', 'sender_type': 'user'},
        'body': {'content': json.dumps(content)}, 'deleted': deleted,
    }


class FeishuMessageContextAdapterTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.adapter = _adapter(AsyncMock(), context_message_limit=3)

    async def test_only_earlier_messages_in_this_group_are_returned_oldest_first(self):
        self.adapter._request.side_effect = [
            {'items': [
                _history_item('future', -1), _history_item('same_time', 0),
                _history_item('om_current', 10), _history_item('other', 20, chat_id='oc_other'),
            ], 'has_more': True, 'page_token': 'page-2'},
            {'items': [_history_item('caption', 100)], 'has_more': True, 'page_token': 'page-3'},
            {'items': [
                _history_item('caption', 100), _history_item('image', 200, image_key='img_1'),
                _history_item('deleted', 300, deleted=True), _history_item('older', 400),
            ]},
        ]

        context = await self.adapter.get_message_context(_inbound())

        self.assertNotIn('error', context)
        params = self.adapter._request.await_args.kwargs['params']
        self.assertEqual(params['page_token'], 'page-3')
        self.assertEqual(params['container_id'], _CHAT_ID)
        self.assertEqual(params['end_time'], str(_CURRENT_TIME // 1000 + 1))
        messages = context['messages']
        self.assertEqual([m['message_id'] for m in messages], ['deleted', 'image', 'caption'])
        self.assertEqual(messages[0]['text'], '[消息已撤回或删除]')
        self.assertEqual(messages[1]['user_id'], 'ou_bob')
        self.assertEqual(messages[1]['files'][0]['path'], '/photo.jpg')
        self.assertEqual(self.adapter._download.await_args.args[:2], ('image', 'img_1'))

    async def test_read_context_images_downloads_standalone_images_only(self):
        post = _history_item('post', 100)
        post['msg_type'] = 'post'
        post['body']['content'] = json.dumps({'content': [[
            {'tag': 'text', 'text': '富文本'}, {'tag': 'img', 'image_key': 'img_1'},
        ]]})
        self.adapter._request.return_value = {
            'items': [_history_item('image', 200, image_key='img_0'), post],
        }

        context = await self.adapter.get_message_context(_inbound())

        self.assertTrue(context['read_context_images'])
        self.assertEqual([m['text'] for m in context['messages']], ['[post]', '[图片]'])
        self.assertEqual(sum(len(m['files']) for m in context['messages']), 1)
        self.adapter._download.assert_awaited_once()
        self.assertEqual(self.adapter._download.await_args.args[:2], ('image', 'img_0'))

    async def test_disabled_image_reading_keeps_text_but_downloads_nothing(self):
        self.adapter.config['read_context_images'] = False
        self.adapter._request.return_value = {
            'items': [_history_item('image', 200, image_key='img_0')],
        }

        context = await self.adapter.get_message_context(_inbound())

        self.assertFalse(context['read_context_images'])
        self.assertEqual(context['messages'][0]['text'], '[图片]')
        self.assertEqual(context['messages'][0]['files'], [])
        self.adapter._download.assert_not_awaited()

    async def test_invalid_image_switch_skips_history_request(self):
        self.adapter.config['read_context_images'] = 'true'
        context = await self.adapter.get_message_context(_inbound())
        self.assertIn('布尔值', context['error'])
        self.adapter._request.assert_not_awaited()

    async def test_event_instructions_match_image_switch(self):
        legacy = {'message_context': {'limit': 15}}
        legacy_text = collector.format_event_text({'text': json.dumps(legacy), 'source': '/channel/request/feishu'})
        self.assertIn('不要默认读取全部图片', legacy_text)
        for enabled, expected in ((True, '所有含 files 的图片'), (False, '上文读图已关闭')):
            with self.subTest(enabled=enabled):
                payload = {'message_context': {
                    'read_context_images': enabled,
                    'messages': [{'files': [{'path': '/photo.jpg'}]}] if enabled else [],
                }}
                text = collector.format_event_text({'text': json.dumps(payload), 'source': '/channel/request/feishu'})
                self.assertIn(expected, text)
                self.assertNotIn('不要默认读取全部图片', text)

        no_images = collector.format_event_text({
            'text': json.dumps({'message_context': {'read_context_images': True, 'messages': []}}),
            'source': '/channel/request/feishu',
        })
        self.assertIn('没有可用图片', no_images)

    async def test_invalid_limit_skips_history_request(self):
        for limit in (0, 51, True, '15'):
            with self.subTest(limit=limit):
                self.adapter.config['context_message_limit'] = limit
                context = await self.adapter.get_message_context(_inbound())
                self.assertIn('error', context)
        self.adapter._request.assert_not_awaited()

    async def test_incomplete_history_is_reported_without_partial_messages(self):
        first = {'items': [_history_item('recent', 10)], 'has_more': True, 'page_token': 'repeat'}
        for failure, reason in ((first, '分页未能继续'), (RuntimeError('offline'), 'offline')):
            with self.subTest(reason=reason):
                self.adapter._request.side_effect = [first, failure]
                context = await self.adapter.get_message_context(_inbound())
                self.assertIn(reason, context['error'])
                self.assertEqual(context['messages'], [])

    async def test_private_and_bot_messages_skip_group_history(self):
        for msg in (_inbound(chat_type='p2p'), _inbound(sender_type='bot')):
            self.assertEqual(await self.adapter.get_message_context(msg), {})
        self.adapter._request.assert_not_awaited()


class FeishuImageCacheTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        root = patch.object(store, '_ROOT', pathlib.Path(self.tempdir.name))
        root.start()
        self.addCleanup(root.stop)
        self.adapter = FeishuAdapter(_CHANNEL_ID, 'feishu', {}, AsyncMock())
        self.started = asyncio.Event()
        self.release = asyncio.Event()

        async def download(*args, **kwargs):
            self.started.set()
            await self.release.wait()
            return b'image-data', {'Content-Type': 'image/jpeg'}

        self.adapter._request = AsyncMock(side_effect=download)

    async def test_concurrent_downloads_share_one_file_and_request(self):
        tasks = [asyncio.create_task(self.adapter._download(
            'om_image', 'img_1', 'image', KIND_IMAGE, name='image.jpg')) for _ in range(2)]
        await self.started.wait()
        self.release.set()
        first, second = await asyncio.gather(*tasks)

        self.assertEqual(first.path, second.path)
        self.assertEqual(pathlib.Path(first.path).read_bytes(), b'image-data')
        self.assertEqual(self.adapter._request.await_count, 1)
        self.assertEqual(len(list(pathlib.Path(self.tempdir.name).rglob('*.jpg'))), 1)
        self.assertEqual(self.adapter._resource_locks, {})

    async def test_deleted_cache_is_downloaded_again(self):
        self.release.set()
        first = await self.adapter._download('om_image', 'img_1', 'image', KIND_IMAGE, name='image.jpg')
        second = await self.adapter._download('om_image', 'img_1', 'image', KIND_IMAGE, name='image.jpg')
        self.assertEqual(first.path, second.path)
        self.assertEqual(self.adapter._request.await_count, 1)

        pathlib.Path(first.path).unlink()
        restored = await self.adapter._download('om_image', 'img_1', 'image', KIND_IMAGE, name='image.jpg')
        self.assertTrue(pathlib.Path(restored.path).is_file())
        self.assertEqual(self.adapter._request.await_count, 2)


class FeishuGroupRequestTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(config, 'main', {}))
        self.user = stack.enter_context(patch.object(acl, 'get_user'))
        self.user.return_value = {'role': 'operator'}
        self.publish = stack.enter_context(patch.object(inspection, 'publish_to_topic'))
        self.push = stack.enter_context(patch.object(motus_stream, 'push_event'))
        self.manager = ChannelManager()
        self.manager.active_input_channels.add(_CHANNEL_ID)
        self.manager.sync_from_canvas = Mock()
        self.adapter = _adapter(self.manager._on_inbound_message)
        self.adapter._bot_open_id = 'ou_self'
        self.manager._adapters[_CHANNEL_ID] = self.adapter

    async def test_only_the_mention_triggers_a_request_and_owns_the_reply(self):
        image = _history_item('om_image', 200, image_key='img_1')
        self.adapter._request.return_value = {'items': [image]}
        group = {'chat_id': _CHAT_ID, 'chat_type': 'group', 'sender_type': 'user'}
        await self.adapter._process_event({
            **group, 'sender_id': 'ou_bob', 'message_id': 'om_image', 'message_type': 'image',
            'create_time': image['create_time'], 'content': image['body']['content'],
        })
        self.adapter._request.assert_not_awaited()
        self.adapter._download.assert_not_awaited()
        self.publish.assert_not_awaited()

        await self.adapter._process_event({
            **group, 'sender_id': 'ou_alice', 'message_id': 'om_current', 'message_type': 'text',
            'create_time': str(_CURRENT_TIME), 'mentions': [{'open_id': 'ou_self'}],
            'content': json.dumps({'text': '请看上面的图片'}),
        })

        self.publish.assert_awaited_once()
        topic, body = self.publish.await_args.args
        payload = json.loads(body)
        self.assertEqual(payload['message_id'], 'om_current')
        self.assertNotIn('files', payload)
        photo, = payload['message_context']['messages']
        self.assertEqual(photo['message_id'], 'om_image')
        self.assertEqual(photo['files'][0]['path'], '/photo.jpg')
        self.assertEqual(list(config.main['channel_message_contexts'][_CHANNEL_ID]), ['om_current'])
        event = {'source': f'dds:{topic}', 'text': body, 'ts': 1}
        trigger = collector._build_trigger([event], urgent=True)
        self.assertEqual(trigger['_channel_message_ids'], ['om_current'])
        self.assertNotIn('<chat_history', trigger['text'])
        self.assertIn('source_message_id', trigger['text'])

    async def test_update_preserves_context_limit_when_disabling_images(self):
        current = {'platform': 'feishu', 'config': {'app_id': 'app', 'context_message_limit': 20}}
        with (
            patch.object(channel_api, 'get_channel_config', return_value=current),
            patch.object(channel_api, 'update_channel_config', return_value=current) as update,
            patch.object(channel_api.manager, 'restart_adapter', new=AsyncMock()),
        ):
            await channel_api.update_channel(
                'feishu_test', channel_api.UpdateChannelReq(read_context_images=False))
        self.assertEqual(update.call_args.kwargs['config'], {
            'app_id': 'app', 'context_message_limit': 20, 'read_context_images': False,
        })

    async def test_status_defaults_image_reading_on_for_existing_channels(self):
        channel = {'id': _CHANNEL_ID, 'platform': 'feishu', 'config': {}, 'enabled': True}
        with patch('channel.manager._get_channel_configs', return_value=[channel]):
            status, = self.manager.get_status()
        self.assertIs(status['read_context_images'], True)
        self.assertEqual(status['context_message_limit'], 15)

    async def test_permission_revoked_during_history_read_prevents_publication(self):
        async def revoke(*args, **kwargs):
            self.user.return_value = {'role': 'blocked'}
            return {'items': []}

        self.adapter._request.side_effect = revoke
        admitted = await self.manager._on_inbound_message(_inbound())

        self.assertFalse(admitted)
        self.adapter._request.assert_awaited_once()
        self.assertNotIn('channel_message_contexts', config.main)
        self.publish.assert_not_awaited()
        self.push.assert_not_awaited()
