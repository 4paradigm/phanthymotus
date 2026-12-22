"""Offline Feishu group image requests, from received events to reply routing."""

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

with patch.dict(os.environ, DB_PATH=':memory:'):
    import config

import collector
from api import channel, inspection, motus_stream
from channel import acl, manager as channels, store
from channel.adapters import feishu
from channel.manager import ChannelManager


NOW = 1_700_000_000_500
PHOTO = (b'jpeg', {'Content-Type': 'image/jpeg'})


def event(mid, text='', *, ms=0, sender='alice', chat='group'):
    return dict(message_id=mid, sender_type='user', sender_id=sender, chat_id=chat,
                chat_type='group', create_time=str(NOW + ms), message_type='text' if text else 'image',
                content=json.dumps({'text': text} if text else {'image_key': mid}),
                mentions=[{'open_id': 'bot'}] if text else [])


def photo(mid, age=1, **overrides):
    return dict(message_id=mid, msg_type='image', chat_id='group', sender={'id': 'bob'},
                create_time=str(NOW - age), body={'content': json.dumps({'image_key': mid})}) | overrides


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.setattr(config, 'main', {'event': {'llm': {'vision_input': True}}})
    monkeypatch.setattr(acl, 'get_user', Mock(return_value={'role': 'operator'}))
    monkeypatch.setattr(inspection, 'publish_to_topic', AsyncMock())
    monkeypatch.setattr(motus_stream, 'push_event', AsyncMock())
    manager = ChannelManager()
    manager.sync_from_canvas = Mock()
    manager.active_input_channels.add('fs')
    adapter = feishu.FeishuAdapter('fs', 'feishu', {'context_message_limit': 2}, manager._on_inbound_message)
    manager._adapters['fs'] = adapter
    adapter._bot_open_id = 'bot'
    adapter._request = AsyncMock(return_value=PHOTO)
    with TemporaryDirectory() as root:
        monkeypatch.setattr(store, '_ROOT', Path(root))
        monkeypatch.setattr(store, '_last_prune', 0)
        yield adapter


def context():
    return json.loads(inspection.publish_to_topic.await_args.args[1])['message_context']


@pytest.mark.parametrize('command', ['向前走两步', '拍一张照片发给我', '帮我截图', '发一张图片给我'])
async def test_single_command_does_not_wait_for_input_images(bot, command):
    bot._wait_for_images = AsyncMock(return_value=[])
    await bot._process_event(event('ask', '@_user_1 ' + command))
    bot._wait_for_images.assert_not_awaited()
    bot._request.assert_not_awaited()
    inspection.publish_to_topic.assert_awaited_once()
    assert 'message_context' not in json.loads(inspection.publish_to_topic.await_args.args[1])


async def test_incomplete_probe_keeps_verified_identity_for_one_command(bot):
    bot._request.side_effect = [{}, {'bot': {'open_id': 'bot'}}, {}]
    assert (await bot._probe())[0]  # 周期探测缺字段时只重试一次
    assert not (await bot._probe(force=True))[0]
    await bot._process_event(event('ask', '@_user_1 报告状态'))
    inspection.publish_to_topic.assert_awaited_once()


async def test_unverified_mention_does_not_consume_message_id(bot):
    command = event('ask', '@_user_1 报告状态')
    bot._request.return_value = {'items': []}
    await bot._process_event(command | {'mentions': [{'open_id': 'other'}]})
    bot._request.assert_not_awaited()
    await bot._process_event(command | {'mentions': [{'open_id': ''}]})
    await bot._process_event(command | {'mentions': []})
    inspection.publish_to_topic.assert_not_awaited()
    await bot._process_event(command)
    await bot._process_event(command)
    inspection.publish_to_topic.assert_awaited_once()


async def test_missing_mention_requires_server_confirmation(bot):
    command = event('ask', '@_user_1 报告状态') | {'mentions': []}
    item = dict(message_id='ask', chat_id='group', sender={'id': 'alice'}, msg_type='text',
                mentions=[{'key': '@_user_1', 'id_type': 'open_id', 'id': 'bot'}])
    for override in ({'deleted': True}, {'updated': True}, {'chat_id': 'other'}, {'sender': {'id': 'other'}},
                     {'mentions': [{'id_type': 'open_id', 'id': 'other'}]}, {}):
        bot._request.return_value = {'items': [item | override]}
        await bot._process_event(command)
        assert inspection.publish_to_topic.await_count == (0 if override else 1)
    assert json.loads(inspection.publish_to_topic.await_args.args[1])['mentions'][0]['is_self']


async def test_concurrent_channel_start_connects_once(monkeypatch):
    config_entry = dict(id='fs', platform='feishu', enabled=True, config={})
    monkeypatch.setattr(config, 'main', {'channel_configs': [config_entry]})
    monkeypatch.setitem(channels._ADAPTER_CLASSES, 'feishu', feishu.FeishuAdapter)
    async def start():
        await asyncio.sleep(0)
    started = AsyncMock(side_effect=start)
    monkeypatch.setattr(feishu.FeishuAdapter, 'start', started)
    runtime = ChannelManager()
    await asyncio.gather(runtime.restart_adapter('fs'), runtime.restart_adapter('fs'))
    started.assert_awaited_once()
    assert 'fs' in runtime._adapters


async def test_sdk_delivers_single_mention_and_closes_old_connection(bot, monkeypatch):
    sdk = SimpleNamespace()
    ws = SimpleNamespace(client=sdk)
    for key, module in [('lark_oapi', SimpleNamespace(ws=ws)), ('lark_oapi.ws', ws), ('lark_oapi.ws.client', sdk)]:
        monkeypatch.setitem(sys.modules, key, module)
    message = event('once', '@_user_1 报告状态')
    message['mentions'] = [SimpleNamespace(id=SimpleNamespace(open_id='bot'), key='@_user_1')]
    sender = SimpleNamespace(sender_type='user', sender_id=SimpleNamespace(open_id='alice'))
    frame = SimpleNamespace(event=SimpleNamespace(message=SimpleNamespace(**message), sender=sender))
    delivered = asyncio.Event()
    motus_stream.push_event.side_effect = lambda *_: delivered.set()

    async def receive():
        bot._handle_message_event(frame)
        await asyncio.Future()

    client = SimpleNamespace(start=lambda: sdk.loop.run_until_complete(receive()), _disconnect=AsyncMock())
    bot._client, bot._loop, bot._running = client, asyncio.get_running_loop(), True
    bot._thread = threading.Thread(target=bot._thread_target, daemon=True)
    bot._thread.start()
    try:
        await asyncio.wait_for(delivered.wait(), 2)
        inspection.publish_to_topic.assert_awaited_once()
        bot._request.assert_not_awaited()
    finally:
        await bot.stop()
    client._disconnect.assert_awaited_once()


async def test_history_counts_only_images_and_keeps_paths_private(bot):
    bot._request.side_effect = [
        dict(items=[photo('future', -1), photo('same', 0), photo('other', chat_id='other'),
                    photo('text', msg_type='text'), photo('new')], has_more=True, page_token='p2'),
        dict(items=[photo('new'), photo('deleted', deleted=True), photo('post', msg_type='post'),
                    photo('old', 2), photo('extra', 3)]), PHOTO, PHOTO,
    ]
    await bot._process_event(event('new', ms=-1))
    bot._request.assert_not_awaited()
    await bot._process_event(event('ask', '请看上面的图片'))
    assert [m['message_id'] for m in context()['messages']] == ['old', 'new']
    assert all(m['files'][0]['size'] == len(PHOTO[0]) for m in context()['messages'])
    assert bot._request.await_args_list[1].kwargs['params']['page_token'] == 'p2'
    topic, body = inspection.publish_to_topic.await_args.args
    trigger = collector._build_trigger([dict(source=f'dds:{topic}', text=body, ts=1)], True)
    assert trigger['_channel_message_ids'] == ['ask'] and '<chat_history' not in trigger['text']
    assert 'source_message_id' in trigger['text'] and trigger['_activity_text'] == '请看上面的图片'
    assert 'message_context' not in motus_stream.push_event.await_args.args[0]['payload']
    with patch.dict(inspection._last_frame):
        await inspection._push_factory(topic)(body.encode(), 'data/json')
        assert 'message_context' not in json.loads(inspection._last_frame[topic])


async def test_own_image_filter_precedes_count(bot):
    bot._request.side_effect = [dict(items=[photo('other'), photo('mine', 2, sender={'id': 'alice'})]), PHOTO]
    await bot._process_event(event('ask', '我刚发的最后一张图片'))
    assert [m['message_id'] for m in context()['messages']] == ['mine']


async def test_new_mention_replaces_wait_and_matches_same_sender_and_group(bot):
    send = bot._process_event
    old = asyncio.create_task(send(event('old', '请看图片', ms=-1)))
    await asyncio.sleep(0)
    request = asyncio.create_task(send(event('ask', '请比较接下来两张图片')))
    await asyncio.sleep(0)
    for item in (event('other', sender='bob', ms=1), event('cross', chat='other', ms=1),
                 event('before', ms=-1), event('late', ms=60_000), event('a', ms=1), event('a', ms=1)):
        await send(item)
    inspection.publish_to_topic.assert_not_awaited()
    await send(event('b', ms=2))
    await asyncio.wait_for(request, 1)
    await send(event('extra', ms=3))
    assert old.cancelled() and not bot._image_waits
    inspection.publish_to_topic.assert_awaited_once()
    assert json.loads(inspection.publish_to_topic.await_args.args[1])['message_id'] == 'ask'
    assert [m['message_id'] for m in context()['messages']] == ['a', 'b']


@pytest.mark.parametrize('text,expected', [
    ('帮我看看图片', ['old']), ('分析下图片', ['old']), ('@_user_1 帮我看看截图', ['old']),
    ('请看下图', []), ('请读我稍后发的图片', []),
])
async def test_only_ambiguous_timeout_uses_history(bot, monkeypatch, text, expected):
    monkeypatch.setattr(feishu, '_IMAGE_WAIT', 0)
    monkeypatch.setattr(feishu, '_EXPLICIT_IMAGE_WAIT', 0)
    bot._request.side_effect = [dict(items=[photo('old')]), PHOTO]
    await bot._process_event(event('ask', text))
    assert [m['message_id'] for m in context()['messages']] == expected
    if not expected:
        bot._request.assert_not_awaited()
        assert '超时' in context()['error']


@pytest.mark.parametrize('count', [1, 2])
async def test_new_images_never_mix_with_history(bot, monkeypatch, count):
    monkeypatch.setattr(feishu, '_IMAGE_WAIT', 0.05)
    request = asyncio.create_task(bot._process_event(event('ask', f'帮我看看{count}张图片')))
    await asyncio.sleep(0)
    await bot._process_event(event('new', ms=1))
    await asyncio.wait_for(request, 1)
    bot._request.assert_awaited_once()
    assert context()['direction'] == 'after'
    assert [m['message_id'] for m in context()['messages']] == ['new']
    assert ('1/2' in context().get('error', '')) == (count == 2)


async def test_revoke_during_wait_blocks_download_and_publish(bot):
    request = asyncio.create_task(bot._process_event(event('ask', '帮我看看图片')))
    await asyncio.sleep(0)
    acl.get_user.return_value = {'role': 'blocked'}
    await bot._process_event(event('new', ms=1))
    await asyncio.wait_for(request, 1)
    bot._request.assert_not_awaited()
    inspection.publish_to_topic.assert_not_awaited()


@pytest.mark.parametrize('settings', [{'read_all_context_images': False}, {'read_context_images': False},
                                     {'context_message_limit': 0}, {'context_message_limit': 51}])
async def test_disabled_or_invalid_settings_skip_io(bot, settings):
    bot.config = settings
    await bot._process_event(event('ask', '看上图'))
    assert context()['error']
    bot._request.assert_not_awaited()


async def test_no_image_io_for_text_private_chat_viewer_or_disabled_vision(bot):
    await bot._process_event(event('text', '今天星期几'))
    assert 'message_context' not in json.loads(inspection.publish_to_topic.await_args.args[1])
    await bot._process_event(event('private', '看上图') | {'chat_type': 'p2p'})
    acl.get_user.return_value = {'role': 'viewer'}
    await bot._process_event(event('viewer', '看上图'))
    acl.get_user.return_value = {'role': 'operator'}
    config.main['event']['llm']['vision_input'] = False
    await bot._process_event(event('off', '看上图'))
    bot._request.assert_not_awaited()
    assert inspection.publish_to_topic.await_count == 4


async def test_image_and_page_budgets(bot, monkeypatch):
    monkeypatch.setattr(feishu, '_IMAGE_TOTAL_BYTES', len(PHOTO[0]))
    monkeypatch.setattr(feishu, '_IMAGE_MAX_PAGES', 1)
    bot._request.side_effect = [dict(items=[photo('a'), photo('b')]), PHOTO,
                                dict(items=[], has_more=True, page_token='p2')]
    await bot._process_event(event('ask', '看上图'))
    assert len(context()['messages']) == 1 and '上限' in context()['error']
    await bot._process_event(event('again', '看上图'))
    assert '页数' in context()['error']


async def test_cache_reuses_concurrent_downloads_and_checks_size(bot):
    async def fetch(*args, **kwargs):
        await asyncio.sleep(0)
        return PHOTO

    bot._request.side_effect = fetch
    async def download(**kwargs):
        return await bot._download('photo', 'key', 'image', 'image', name='image.jpg', **kwargs)

    first, second = await asyncio.gather(download(), download())
    assert first.path == second.path
    with pytest.raises(ValueError):
        await download(max_bytes=1)
    bot._request.assert_awaited_once()
    os.unlink(first.path)
    await download()
    assert bot._request.await_count == 2


def test_legacy_switch_and_default_limit():
    assert channel.UpdateChannelReq(read_all_context_images=False).read_context_images is False
    assert feishu.context_image_settings({}) == {'read_context_images': True, 'context_message_limit': 15}
