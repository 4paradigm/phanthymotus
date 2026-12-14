"""Coverage for Feishu group history and image context admitted with an @ request."""

import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock
from unittest.mock import AsyncMock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import collector  # noqa: E402
import config  # noqa: E402
from api import inspection, motus_stream  # noqa: E402
from api.channel import AddChannelReq, UpdateChannelReq  # noqa: E402
from channel import acl, manager as channel_manager_module  # noqa: E402
from channel.adapter import Attachment, InboundMessage, KIND_IMAGE  # noqa: E402
from channel.adapters.feishu import FeishuAdapter  # noqa: E402
from channel.manager import ChannelManager  # noqa: E402
from pydantic import ValidationError  # noqa: E402


_CHANNEL_ID = 'feishu_context_test'
_CHAT_ID = 'oc_context_test'
_CURRENT_ID = 'om_current'
_CURRENT_TIME = 1_700_000_000_500


def _inbound(*, message_id=_CURRENT_ID, sender_type='user', chat_type='group'):
    return InboundMessage(
        platform='feishu', channel_id=_CHANNEL_ID, user_id='ou_alice',
        chat_id=_CHAT_ID, display_name='Alice', text='请看我刚才的图片',
        message_id=message_id, sender_type=sender_type, chat_type=chat_type,
        create_time=str(_CURRENT_TIME),
    )


def _history_item(message_id, created, *, chat_id=_CHAT_ID, msg_type='text',
                  content=None, deleted=False, user_id='ou_alice'):
    if content is None:
        content = {'text': f'text for {message_id}'}
    return {
        'message_id': message_id,
        'create_time': str(created),
        'chat_id': chat_id,
        'msg_type': msg_type,
        'sender': {'id': user_id, 'id_type': 'open_id', 'sender_type': 'user'},
        'body': {'content': json.dumps(content, ensure_ascii=False)},
        'deleted': deleted,
        'mentions': [],
    }


class FeishuMessageContextAdapterTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.adapter = FeishuAdapter(
            _CHANNEL_ID, 'feishu', {'context_message_limit': 3}, AsyncMock(),
        )
        self.adapter._request = AsyncMock()

    async def test_pages_and_filters_history_before_ordering_it_oldest_first(self):
        pages = [
            {
                'items': [
                    _history_item('future', _CURRENT_TIME + 1),
                    _history_item('same_millisecond', _CURRENT_TIME),
                    _history_item(_CURRENT_ID, _CURRENT_TIME - 10),
                    _history_item('other_chat', _CURRENT_TIME - 20, chat_id='oc_other'),
                ],
                'has_more': True,
                'page_token': 'page-2',
            },
            {
                'items': [
                    _history_item(
                        'om_image', _CURRENT_TIME - 100, msg_type='image',
                        content={'image_key': 'img_om_image'},
                    ),
                    _history_item('om_caption', _CURRENT_TIME - 200),
                ],
                'has_more': True,
                'page_token': 'page-3',
            },
            {
                'items': [
                    _history_item('om_deleted', _CURRENT_TIME - 300, deleted=True),
                    _history_item('om_older', _CURRENT_TIME - 400),
                ],
                'has_more': True,
                'page_token': 'page-4',
            },
        ]
        request_params = []

        async def request(_method, _path, *, params, **_kwargs):
            request_params.append(dict(params))
            return pages.pop(0)

        self.adapter._request = AsyncMock(side_effect=request)
        self.adapter._download = AsyncMock(return_value=Attachment(
            kind=KIND_IMAGE, path='/channel/photo.jpg', name='image.jpg',
        ))

        context = await self.adapter.get_message_context(_inbound())

        self.assertNotIn('error', context)
        self.assertEqual(context['limit'], 3)
        self.assertEqual(
            [message['message_id'] for message in context['messages']],
            ['om_image', 'om_caption', 'om_deleted'],
        )
        self.assertEqual(context['messages'][0]['text'], '[图片]')
        self.assertEqual(context['messages'][0]['files'][0]['path'], '/channel/photo.jpg')
        self.assertEqual(context['messages'][0]['user_id'], 'ou_alice')
        self.assertEqual(context['messages'][-1]['text'], '[消息已撤回或删除]')
        self.assertEqual(self.adapter._request.await_count, 3)
        self.assertEqual(
            [params.get('page_token') for params in request_params],
            [None, 'page-2', 'page-3'],
        )
        self.assertTrue(all(params['container_id'] == _CHAT_ID for params in request_params))
        self.assertTrue(all(params['end_time'] == str(_CURRENT_TIME // 1000 + 1)
                            for params in request_params))
        self.adapter._download.assert_awaited_once_with(
            'om_image', 'img_om_image', 'image', KIND_IMAGE,
            name='image.jpg', fallback_ext='.jpg',
        )

    async def test_out_of_range_limits_are_rejected_before_a_history_request(self):
        for limit in (0, 51, True, '15'):
            with self.subTest(limit=limit):
                self.adapter.config['context_message_limit'] = limit
                self.adapter._request.reset_mock()

                context = await self.adapter.get_message_context(_inbound())

                self.assertIn('1 到 50', context['error'])
                self.adapter._request.assert_not_awaited()

    async def test_repeated_page_token_returns_an_explicit_incomplete_context(self):
        self.adapter._request = AsyncMock(side_effect=[
            {'items': [_history_item('om_recent', _CURRENT_TIME - 10)],
             'has_more': True, 'page_token': 'repeat'},
            {'items': [], 'has_more': True, 'page_token': 'repeat'},
        ])

        context = await self.adapter.get_message_context(_inbound())

        self.assertIn('分页未能继续', context['error'])
        self.assertEqual(context['messages'], [])
        self.assertEqual(self.adapter._request.await_count, 2)

    async def test_history_api_failure_is_exposed_as_context_error(self):
        self.adapter._request = AsyncMock(side_effect=RuntimeError('history unavailable'))

        context = await self.adapter.get_message_context(_inbound())

        self.assertIn('history unavailable', context['error'])
        self.assertEqual(context['messages'], [])

    async def test_private_and_bot_messages_do_not_request_human_group_history(self):
        self.assertEqual(await self.adapter.get_message_context(
            _inbound(chat_type='p2p'),
        ), {})
        self.assertEqual(await self.adapter.get_message_context(
            _inbound(sender_type='bot'),
        ), {})
        self.adapter._request.assert_not_awaited()


class FeishuMessageContextPipelineTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._config_patch = mock.patch.object(config, 'main', {
            'channel_configs': [{
                'id': _CHANNEL_ID,
                'platform': 'feishu',
                'enabled': True,
                'config': {'context_message_limit': 2},
            }],
            'channel_settings': {'auto_approve': False},
        })
        self._config_patch.start()
        self.addCleanup(self._config_patch.stop)
        self.manager = ChannelManager()
        self.manager._active_input_channels.add(_CHANNEL_ID)
        self.manager.sync_from_canvas = mock.Mock()
        self.context = {
            'limit': 2,
            'messages': [{'message_id': 'om_image', 'user_id': 'ou_alice',
                          'text': '[图片]', 'files': [
                              {'kind': 'image', 'path': '/channel/photo.jpg'}]}],
        }
        self.adapter = FeishuAdapter(
            _CHANNEL_ID, 'feishu', {'context_message_limit': 2}, AsyncMock(),
        )
        self.adapter.get_message_context = AsyncMock(return_value=self.context)
        self.manager._adapters[_CHANNEL_ID] = self.adapter

    async def test_admitted_group_context_keeps_current_message_for_reply_routing(self):
        with (
            mock.patch.object(acl, 'get_user', return_value={'role': 'operator'}),
            mock.patch.object(acl, 'check_permission', return_value=(True, '')) as check,
            mock.patch.object(inspection, 'publish_to_topic', new_callable=AsyncMock) as publish,
            mock.patch.object(motus_stream, 'push_event', new_callable=AsyncMock) as pushed,
        ):
            admitted = await self.manager._on_inbound_message(_inbound())

        self.assertTrue(admitted)
        self.adapter.get_message_context.assert_awaited_once()
        self.assertEqual(check.call_count, 2)
        event_payload = json.loads(publish.await_args.args[1])
        self.assertEqual(event_payload['message_id'], _CURRENT_ID)
        self.assertEqual(event_payload['message_context'], self.context)
        self.assertNotIn('files', event_payload)
        self.assertEqual(
            pushed.await_args.args[0]['payload']['message_id'], _CURRENT_ID,
        )
        self.assertEqual(
            config.main['channel_message_contexts'][_CHANNEL_ID][_CURRENT_ID]['message_id'],
            _CURRENT_ID,
        )

    async def test_revoked_role_after_history_read_prevents_publication(self):
        self.manager._set_last_context = mock.Mock()
        with (
            mock.patch.object(acl, 'get_user', side_effect=[
                {'role': 'operator'}, {'role': 'blocked'},
            ]),
            mock.patch.object(acl, 'check_permission', side_effect=[
                (True, ''), (False, 'blocked'),
            ]),
            mock.patch.object(inspection, 'publish_to_topic', new_callable=AsyncMock) as publish,
            mock.patch.object(motus_stream, 'push_event', new_callable=AsyncMock) as pushed,
        ):
            admitted = await self.manager._on_inbound_message(_inbound())

        self.assertFalse(admitted)
        self.adapter.get_message_context.assert_awaited_once()
        self.manager._set_last_context.assert_not_called()
        publish.assert_not_awaited()
        pushed.assert_not_awaited()

    async def test_context_api_constraints_match_the_documented_range(self):
        self.assertEqual(
            AddChannelReq(id=_CHANNEL_ID, platform='feishu').context_message_limit, 15,
        )
        for limit in (1, 50):
            with self.subTest(limit=limit):
                self.assertEqual(
                    UpdateChannelReq(context_message_limit=limit).context_message_limit, limit,
                )
        for limit in (0, 51, True, '15'):
            with self.subTest(limit=limit), self.assertRaises(ValidationError):
                UpdateChannelReq(context_message_limit=limit)


class FeishuMessageContextPromptTest(unittest.TestCase):
    def test_explicit_platform_context_replaces_older_local_chat_recap(self):
        manager = ChannelManager()
        manager._record_chat_exchange(
            _CHANNEL_ID, _CHAT_ID, 'user', 'old local recap', user_label='Alice',
        )
        payload = {
            'channel_id': _CHANNEL_ID,
            'chat_id': _CHAT_ID,
            'message_id': _CURRENT_ID,
            'user_id': 'ou_alice',
            'user_role': 'operator',
            'message_context': {'limit': 2, 'messages': []},
        }
        event = {
            'source': f'dds:/channel/request/{_CHANNEL_ID}',
            'text': json.dumps(payload, ensure_ascii=False),
            'ts': 1,
        }

        with mock.patch.object(channel_manager_module, 'manager', manager):
            self.assertEqual(collector._chat_history_blocks([event]), '')
            formatted = collector.format_event_text(event)

        self.assertIn('message_context.messages', formatted)
        self.assertIn('source_message_id', formatted)
        self.assertNotIn('old local recap', formatted)


if __name__ == '__main__':
    unittest.main()
