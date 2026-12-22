"""Feishu image requests can refer to earlier pictures or wait for new ones."""

import asyncio
import json
import os
import pathlib
import sys
import tempfile
import unittest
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
from channel.adapters import feishu  # noqa: E402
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


def _inbound(text='请看上面的图片', *, sender_type='user', chat_type='group'):
    return InboundMessage(
        platform='feishu', channel_id=_CHANNEL_ID, chat_id=_CHAT_ID,
        user_id='ou_alice', display_name='Alice', text=text,
        message_id='om_current', sender_type=sender_type, chat_type=chat_type,
        create_time=str(_CURRENT_TIME),
    )


def _history_item(message_id, age_ms, *, chat_id=_CHAT_ID, kind='image', deleted=False):
    content = {'image_key': f'img_{message_id}'} if kind == 'image' else {'text': message_id}
    return {
        'message_id': message_id, 'create_time': str(_CURRENT_TIME - age_ms),
        'chat_id': chat_id, 'msg_type': kind,
        'sender': {'id': 'ou_bob', 'id_type': 'open_id', 'sender_type': 'user'},
        'body': {'content': json.dumps(content)}, 'deleted': deleted,
    }


def _event(mid, *, text='', sender='ou_alice', chat=_CHAT_ID, offset=1):
    return {
        'message_id': mid, 'sender_type': 'user', 'sender_id': sender,
        'chat_id': chat, 'chat_type': 'group', 'create_time': str(_CURRENT_TIME + offset),
        'message_type': 'text' if text else 'image',
        'content': json.dumps({'text': text} if text else {'image_key': f'img_{mid}'}),
        'mentions': [{'open_id': 'ou_self'}] if text else [],
    }


class FeishuMessageContextAdapterTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.adapter = _adapter(AsyncMock(), context_message_limit=2)

    async def test_limit_counts_only_valid_group_images_across_pages(self):
        self.adapter._request.side_effect = [
            {'items': [
                _history_item('future', -1), _history_item('same_time', 0),
                _history_item('om_current', 10), _history_item('other', 20, chat_id='oc_other'),
                _history_item('private caption', 30, kind='text'), _history_item('new', 40),
            ], 'has_more': True, 'page_token': 'page-2'},
            {'items': [
                _history_item('new', 40), _history_item('deleted', 50, deleted=True),
                _history_item('file', 60, kind='file'), _history_item('post', 70, kind='post'),
                _history_item('old', 80), _history_item('older', 90),
            ], 'has_more': True, 'page_token': 'unused'},
        ]
        context = await self.adapter.get_message_context(_inbound())

        self.assertNotIn('error', context)
        params = self.adapter._request.await_args.kwargs['params']
        self.assertEqual(params['page_token'], 'page-2')
        self.assertEqual(params['container_id'], _CHAT_ID)
        self.assertEqual(params['end_time'], str(_CURRENT_TIME // 1000 + 1))
        self.assertEqual([m['message_id'] for m in context['messages']], ['old', 'new'])
        self.assertEqual(context['messages'][0]['user_id'], 'ou_bob')
        self.assertNotIn('private caption', json.dumps(context))
        self.assertEqual(self.adapter._download.await_count, 2)

    async def test_own_image_filter_applies_before_the_count(self):
        mine = _history_item('mine', 20)
        mine['sender']['id'] = 'ou_alice'
        self.adapter._request.return_value = {
            'items': [_history_item('other', 10), mine, _history_item('older', 30)],
        }
        context = await self.adapter.get_message_context(_inbound('请看我刚发的最后一张图片'))
        self.assertEqual([m['message_id'] for m in context['messages']], ['mine'])
        self.adapter._download.assert_awaited_once()

    async def test_only_ambiguous_timeout_falls_back_to_earlier_images(self):
        self.adapter._request.return_value = {'items': [_history_item('old', 10)]}
        with patch.object(feishu, '_IMAGE_WAIT', 0), patch.object(feishu, '_EXPLICIT_IMAGE_WAIT', 0):
            for text in ('请读我稍后发的图片', '请看下图'):
                late = await self.adapter.get_message_context(_inbound(text))
                self.assertEqual(late['messages'], [])
                self.assertIn('超时', late['error'])
            self.adapter._request.assert_not_awaited()
            for text in ('帮我看看图片', '分析下图片', '识别图中的文字'):
                fallback = await self.adapter.get_message_context(_inbound(text))
                self.assertEqual(fallback['direction'], 'before')
                self.assertEqual(fallback['messages'][0]['message_id'], 'old')
        self.assertFalse(self.adapter._image_waits)

    async def test_partial_followup_does_not_mix_in_old_images(self):
        with patch.object(feishu, '_IMAGE_WAIT', 0.05):
            request = asyncio.create_task(self.adapter.get_message_context(_inbound('比较两张图片')))
            await asyncio.sleep(0)
            await self.adapter._process_event(_event('new'))
            context = await request
        self.assertIn('1/2', context['error'])
        self.assertEqual([m['message_id'] for m in context['messages']], ['new'])
        self.adapter._request.assert_not_awaited()

    async def test_disabled_or_invalid_image_settings_skip_io(self):
        for key in ('read_all_context_images', 'read_context_images'):
            adapter = _adapter(AsyncMock(), **{key: False})
            context = await adapter.get_message_context(_inbound('帮我看看图片'))
            self.assertFalse(context['read_context_images'])
            adapter._request.assert_not_awaited()
            adapter._download.assert_not_awaited()
        for settings in [{'read_context_images': 'true'}] + [
                {'context_message_limit': n} for n in (0, 51, True, '15')]:
            self.adapter.config = settings
            self.assertIn('error', await self.adapter.get_message_context(_inbound()))
        self.adapter._request.assert_not_awaited()

    async def test_total_size_and_page_budget_bound_each_request(self):
        self.adapter._request.return_value = {
            'items': [_history_item('new', 10), _history_item('old', 20)],
            'has_more': True, 'page_token': 'next',
        }
        self.adapter._download.return_value.size = 4
        with patch.object(feishu, '_IMAGE_TOTAL_BYTES', 4):
            context = await self.adapter.get_message_context(_inbound())
        self.assertIn('上限', context['error'])
        self.assertEqual([m['message_id'] for m in context['messages']], ['new'])
        self.adapter._request.return_value['items'] = [_history_item('skip', 10, kind='text')]
        with patch.object(feishu, '_IMAGE_MAX_PAGES', 1):
            context = await self.adapter.get_message_context(_inbound())
        self.assertIn('页数', context['error'])
        self.adapter._download.assert_awaited_once()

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

    async def test_cache_survives_midnight_respects_budget_and_recovers_after_deletion(self):
        self.release.set()
        args = ('om_image', 'img_1', 'image', KIND_IMAGE)
        with patch.object(store.time, 'strftime', return_value='20261214'):
            first = await self.adapter._download(*args, name='image.jpg')
        with patch.object(store.time, 'strftime', return_value='20261215'):
            second = await self.adapter._download(*args, name='image.jpg')
        with self.assertRaises(ValueError):
            await self.adapter._download(*args, name='image.jpg', max_bytes=2)
        self.assertEqual(first.path, second.path)
        self.assertEqual(self.adapter._request.await_count, 1)

        pathlib.Path(first.path).unlink()
        restored = await self.adapter._download(*args, name='image.jpg')
        self.assertTrue(pathlib.Path(restored.path).is_file())
        self.assertEqual(self.adapter._request.await_count, 2)


class FeishuGroupRequestTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(config, 'main', {'event': {'llm': {'vision_input': True}}}))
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

    async def test_earlier_images_stay_out_of_activity_and_dashboard(self):
        self.adapter._request.return_value = {'items': [_history_item('photo', 200)]}
        await self.adapter._process_event(_event('photo', sender='ou_bob', offset=-200))
        self.adapter._download.assert_not_awaited()
        self.publish.assert_not_awaited()

        await self.adapter._process_event(_event('request', text='请看上面的图片'))
        self.publish.assert_awaited_once()
        topic, body = self.publish.await_args.args
        payload = json.loads(body)
        self.assertNotIn('files', payload)
        photo, = payload['message_context']['messages']
        self.assertEqual(photo['user_id'], 'ou_bob')
        self.assertEqual(photo['files'][0]['path'], '/photo.jpg')
        trigger = collector._build_trigger([{'source': f'dds:{topic}', 'text': body, 'ts': 1}], True)
        self.assertEqual(trigger['_channel_message_ids'], ['request'])
        self.assertNotIn('<chat_history', trigger['text'])
        self.assertIn('source_message_id', trigger['text'])
        self.assertIn('/photo.jpg', trigger['text'])
        self.assertEqual(trigger['_activity_text'], '请看上面的图片')
        activity = self.push.await_args.args[0]['payload']
        self.assertNotIn('message_context', activity)
        self.assertEqual(activity['context_image_count'], 1)
        with patch.dict(inspection._last_frame, {}):
            await inspection._push_factory(topic)(body.encode(), 'data/json')
            snapshot = json.loads(inspection._last_frame[topic])
        self.assertNotIn('message_context', snapshot)
        self.assertEqual(snapshot['text'], payload['text'])

    async def test_later_images_must_match_request_and_publish_only_once(self):
        process = self.adapter._process_event
        request = asyncio.create_task(process(_event('request', text='请比较接下来两张图片')))
        await asyncio.sleep(0)
        await process(_event('wrong_user', sender='ou_bob'))
        await process(_event('wrong_group', chat='oc_other'))
        await process(_event('old', offset=-1))
        await process(_event('too_late', offset=60_000))
        await process(_event('first', offset=2))
        await process(_event('first', offset=2))
        self.publish.assert_not_awaited()
        await process(_event('second', offset=3))
        await asyncio.wait_for(request, 1)
        await process(_event('extra', offset=4))

        self.adapter._request.assert_not_awaited()
        self.publish.assert_awaited_once()
        payload = json.loads(self.publish.await_args.args[1])
        self.assertEqual(payload['message_id'], 'request')
        self.assertEqual(list(config.main['channel_message_contexts'][_CHANNEL_ID]), ['request'])
        context = payload['message_context']
        self.assertEqual(context['direction'], 'after')
        self.assertEqual([m['message_id'] for m in context['messages']], ['first', 'second'])
        self.assertIn('补发', collector.format_event_text({
            'source': 'dds:/channel/request/feishu_test', 'text': self.publish.await_args.args[1],
        }))

    async def test_ambiguous_request_prefers_new_image_and_new_mention_cancels_wait(self):
        process = self.adapter._process_event
        old = asyncio.create_task(process(_event('old', text='请看图片', offset=0)))
        await asyncio.sleep(0)
        latest = asyncio.create_task(process(_event('latest', text='帮我看看图片')))
        await asyncio.sleep(0)
        await process(_event('new', offset=2))
        await asyncio.wait_for(latest, 1)
        with self.assertRaises(asyncio.CancelledError):
            await old
        self.adapter._request.assert_not_awaited()
        self.publish.assert_awaited_once()
        self.assertEqual(json.loads(self.publish.await_args.args[1])['message_id'], 'latest')

    async def test_no_image_io_for_plain_text_or_unavailable_vision(self):
        await self.manager._on_inbound_message(_inbound('今天星期几'))
        self.user.return_value = {'role': 'viewer'}
        await self.manager._on_inbound_message(_inbound())
        self.user.return_value = {'role': 'operator'}
        with patch.object(config, 'main', {}):
            await self.manager._on_inbound_message(_inbound())
        self.adapter._request.assert_not_awaited()
        self.adapter._download.assert_not_awaited()
        self.assertEqual(self.publish.await_count, 3)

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
        channel['config']['read_all_context_images'] = False
        with patch('channel.manager._get_channel_configs', return_value=[channel]):
            self.assertFalse(self.manager.get_status()[0]['read_context_images'])
        self.assertFalse(channel_api.UpdateChannelReq(read_all_context_images=False).read_context_images)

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

    async def test_revoked_access_while_waiting_prevents_download(self):
        process = self.adapter._process_event
        request = asyncio.create_task(process(_event('request', text='帮我看看图片')))
        await asyncio.sleep(0)
        self.user.return_value = {'role': 'blocked'}
        await process(_event('photo', offset=2))
        await asyncio.wait_for(request, 1)
        self.adapter._request.assert_not_awaited()
        self.adapter._download.assert_not_awaited()
        self.publish.assert_not_awaited()
