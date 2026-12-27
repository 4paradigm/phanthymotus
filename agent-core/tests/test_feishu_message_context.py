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
from channel.adapters import feishu, feishu_images
from channel.manager import ChannelManager


NOW = 1_700_000_000_500
PHOTO = (b'jpeg', {'Content-Type': 'image/jpeg'})
POST = json.dumps({'content': [[{'tag': 'img', 'image_key': key} for key in ('a', 'b')]]})
MENTION = dict(message_id='ask', chat_id='group', sender={'id': 'alice'}, msg_type='text',
               mentions=[{'key': '@_user_1', 'id_type': 'open_id', 'id': 'bot'}])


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


def published():
    return json.loads(inspection.publish_to_topic.await_args.args[1])


def context():
    return published()['message_context']


def image_ids():
    return [m['message_id'] for m in context()['messages']]


async def follow_up(bot, command, *photos, **fields):
    """先登记 @，再依次投递补图。收齐后只应发布原始请求一次。"""
    task = asyncio.create_task(bot._process_event(event('ask', command) | fields))
    await asyncio.sleep(0)
    for image in photos:
        await bot._process_event(image)
    await asyncio.wait_for(task, 1)
    inspection.publish_to_topic.assert_awaited_once()
    assert published()['message_id'] == 'ask'


@pytest.mark.parametrize('command', [
    '向前走两步', '拍一张照片发给我', '帮我截图', '发一张图片给我',
    '读一下这张表格', '打开下一张卡片', '请重复上面的文字',
])
async def test_single_command_does_not_wait_for_input_images(bot, command):
    bot._images._wait_for_images = AsyncMock(return_value=[])
    await bot._process_event(event('ask', '@_user_1 ' + command))
    bot._images._wait_for_images.assert_not_awaited()
    bot._request.assert_not_awaited()
    inspection.publish_to_topic.assert_awaited_once()
    payload = published()
    assert 'message_context' not in payload
    assert payload['text'] == '@_user_1 ' + command


async def test_incomplete_probe_keeps_verified_identity_for_one_command(bot):
    bot._request.side_effect = [{}, {'bot': {'open_id': 'bot'}}, {}]
    assert (await bot._probe())[0]  # 周期探测缺字段时只重试一次
    assert not (await bot._probe(force=True))[0]
    await bot._process_event(event('ask', '@_user_1 报告状态'))
    inspection.publish_to_topic.assert_awaited_once()


@pytest.mark.parametrize('result', [{}, feishu.FeishuError(99991672, 'missing info')])
async def test_text_only_probe_and_group_mention_are_separate(bot, result):
    bot.config = {'read_context_images': False}
    bot._bot_open_id = ''
    bot._request.side_effect = [result, result]
    assert (await bot._probe(force=True))[0]
    await bot._process_event(event('group', '@_user_1 报告状态'))
    inspection.publish_to_topic.assert_not_awaited()
    await bot._process_event(event('private', '报告状态') | {'chat_type': 'p2p', 'mentions': []})
    inspection.publish_to_topic.assert_awaited_once()
    bot.config['bot_to_bot_enabled'] = True
    assert not (await bot._probe(force=True))[0]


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
    for override in ({'deleted': True}, {'updated': True}, {'chat_id': 'other'}, {'sender': {'id': 'other'}},
                     {'mentions': [{'id_type': 'open_id', 'id': 'other'}]}, {}):
        bot._request.return_value = {'items': [MENTION | override]}
        await bot._process_event(command)
        assert inspection.publish_to_topic.await_count == (0 if override else 1)
    assert published()['mentions'][0]['is_self']


@pytest.mark.parametrize('outcome', ['verified', 'unverified', 'superseded'])
async def test_followup_while_verifying_mention(bot, outcome):
    started, release = asyncio.Event(), asyncio.Event()

    async def fetch(method, path, **kwargs):
        if not path.endswith('/ask'):
            return PHOTO
        started.set()
        await release.wait()
        return {'items': [] if outcome == 'unverified' else [MENTION]}

    bot._request.side_effect = fetch
    command = event('ask', '@_user_1 ') | {'mentions': []}
    task = asyncio.create_task(bot._process_event(command))
    await asyncio.wait_for(started.wait(), 1)
    await bot._process_event(event('other', chat='other', ms=1))
    if outcome == 'superseded':
        await bot._process_event(event('new', '报告状态', ms=1))
    await bot._process_event(event('photo', sender='bob', ms=2))
    assert inspection.publish_to_topic.await_count == (outcome == 'superseded')
    bot._request.assert_awaited_once()  # 核验完成前还没有下载图片。
    release.set()
    await asyncio.wait_for(task, 1)
    assert bot._request.await_count == (2 if outcome == 'verified' else 1)
    assert not bot._images._waits
    if outcome == 'unverified':
        inspection.publish_to_topic.assert_not_awaited()
        assert 'photo' not in bot._seen_ids and 'ask' not in bot._seen_ids
        return
    inspection.publish_to_topic.assert_awaited_once()
    if outcome == 'verified':
        assert image_ids() == ['photo']
    else:
        assert published()['message_id'] == 'new'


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
    channels.manager._record_chat_exchange('fs', 'group', 'user', '按红色标签分类')
    channels.manager._record_chat_exchange('fs', 'other', 'user', '其他群的要求')
    bot._request.side_effect = [
        dict(items=[photo('future', -1), photo('same', 0), photo('other', chat_id='other'),
                    photo('text', msg_type='text'), photo('new')], has_more=True, page_token='p2'),
        dict(items=[photo('new'), photo('deleted', deleted=True), photo('post', msg_type='post'),
                    photo('old', 2), photo('extra', 3)]), PHOTO, PHOTO,
    ]
    await bot._process_event(event('new', ms=-1))
    bot._request.assert_not_awaited()
    await bot._process_event(event('ask', '请看上面的图片'))
    assert image_ids() == ['old', 'new']
    assert all(m['files'][0]['size'] == len(PHOTO[0]) for m in context()['messages'])
    assert bot._request.await_args_list[1].kwargs['params']['page_token'] == 'p2'
    topic, body = inspection.publish_to_topic.await_args.args
    trigger = collector._build_trigger([dict(source=f'dds:{topic}', text=body, ts=1)], True)
    assert trigger['_channel_message_ids'] == ['ask']
    assert '<chat_history channel="fs" chat_id="group">' in trigger['text']
    assert '按红色标签分类' in trigger['text'] and '其他群的要求' not in trigger['text']
    assert 'message_context' in trigger['text']
    assert 'source_message_id' in trigger['text'] and trigger['_activity_text'] == '请看上面的图片'
    assert 'message_context' not in motus_stream.push_event.await_args.args[0]['payload']
    with patch.dict(inspection._last_frame):
        await inspection._push_factory(topic)(body.encode(), 'data/json')
        assert 'message_context' not in json.loads(inspection._last_frame[topic])
    mixed = collector._build_trigger([dict(source=f'dds:{topic}', text=body, ts=1),
                                      dict(source='dds:/perception/asr', text='普通语音', ts=2)], True)
    assert mixed['_activity_text'] == '请看上面的图片\n普通语音'
    assert 'message_context' not in mixed['_activity_text']


async def test_own_image_filter_precedes_count(bot):
    bot._request.side_effect = [dict(items=[photo('other'), photo('mine', 2, sender={'id': 'alice'})]), PHOTO]
    await bot._process_event(event('ask', '我刚发的最后一张图片'))
    assert image_ids() == ['mine']


async def test_new_mention_replaces_wait_and_matches_same_sender_and_group(bot):
    send = bot._process_event
    old = asyncio.create_task(send(event('old', '请看图片', ms=-1)))
    await asyncio.sleep(0)
    request = asyncio.create_task(send(event('ask', '请比较我接下来发的两张图片')))
    await asyncio.sleep(0)
    for item in (event('other', sender='bob', ms=1), event('cross', chat='other', ms=1),
                 event('before', ms=-1), event('late', ms=60_000), event('a', ms=1), event('a', ms=1)):
        await send(item)
    inspection.publish_to_topic.assert_not_awaited()
    await send(event('b', ms=2))
    await asyncio.wait_for(request, 1)
    await send(event('extra', ms=3))
    assert old.cancelled() and not bot._images._waits
    inspection.publish_to_topic.assert_awaited_once()
    assert published()['message_id'] == 'ask'
    assert image_ids() == ['a', 'b']


@pytest.mark.parametrize('sender,chat', [('bob', 'group'), ('alice', 'other')])
async def test_concurrent_mentions_share_photos_only_within_the_group(bot, sender, chat):
    send = bot._process_event
    tasks = asyncio.gather(send(event('first', '@_user_1 ')),
                           send(event('second', '@_user_1 ', sender=sender, chat=chat)))
    await asyncio.sleep(0)
    await send(event('one', sender='carol', ms=1))
    await send(event('two', sender='carol', chat='other', ms=2))
    await asyncio.wait_for(tasks, 1)
    requests = [json.loads(call.args[1]) for call in inspection.publish_to_topic.await_args_list]
    assert len(requests) == 2 and not bot._images._waits
    assert {p['message_id']: p['message_context']['messages'][0]['message_id'] for p in requests} == {
        'first': 'one', 'second': 'one' if chat == 'group' else 'two'}


@pytest.mark.parametrize('text,expected', [
    ('帮我看看图片', ['old']), ('分析下图片', ['old']), ('@_user_1 帮我看看截图', ['old']),
    ('请看下图', []), ('请读我稍后发的图片', []),
])
async def test_only_ambiguous_timeout_uses_history(bot, monkeypatch, text, expected):
    monkeypatch.setattr(feishu_images, '_IMAGE_WAIT', 0)
    monkeypatch.setattr(feishu_images, '_EXPLICIT_IMAGE_WAIT', 0)
    bot._request.side_effect = [dict(items=[photo('old')]), PHOTO]
    await bot._process_event(event('ask', text))
    assert image_ids() == expected
    if not expected:
        bot._request.assert_not_awaited()
        assert '超时' in context()['error']


@pytest.mark.parametrize('count', [1, 2])
async def test_new_images_never_mix_with_history(bot, monkeypatch, count):
    monkeypatch.setattr(feishu_images, '_IMAGE_WAIT', 0.05)
    await follow_up(bot, f'帮我看看{count}张图片', event('new', ms=1))
    bot._request.assert_awaited_once()
    assert context()['direction'] == 'after'
    assert image_ids() == ['new']
    assert ('1/2' in context().get('error', '')) == (count == 2)


@pytest.mark.parametrize('command,sender', [
    ('对比上一张图片和接下来发的图片', 'carol'),
    ('对比上一张图片和我接下来发的图片', 'alice'),
    ('对比接下来发的图片和上一张图片', 'bob'),
])
async def test_only_explicit_comparison_combines_old_and_new(bot, command, sender):
    bot._request.side_effect = [dict(items=[photo('old'), photo('extra', 2)]), PHOTO, PHOTO]
    await follow_up(bot, command, event('new', sender=sender, ms=1))
    assert [(m['message_id'], m['direction']) for m in context()['messages']] == [
        ('old', 'before'), ('new', 'after')]
    assert context()['limit'] == 2


async def test_explicit_comparison_respects_one_shared_limit(bot):
    await asyncio.wait_for(bot._process_event(event('ask', '比较最近两张图片和接下来一张图片')), 1)
    bot._request.assert_not_awaited()
    assert '最多读取 2 张' in context()['error']


async def test_compare_uses_only_quoted_photo_as_the_old_one(bot):
    bot._request.side_effect = [dict(items=[photo('other'), photo('quote', 400)]), PHOTO, PHOTO]
    await follow_up(bot, '比较这张图片和接下来发的图片', event('new', sender='bob', ms=1), parent_id='quote')
    assert bot._request.await_args_list[0].args[1].endswith('/messages/quote')
    assert image_ids() == ['quote', 'new']


async def test_unavailable_history_does_not_discard_new_photo(bot):
    bot._request.side_effect = [RuntimeError('history unavailable'), PHOTO]
    await follow_up(bot, '对比上一张图片和接下来发的图片', event('new', sender='bob', ms=1))
    assert '历史' in context()['error']
    assert image_ids() == ['new']


async def test_revoke_during_wait_blocks_download_and_publish(bot):
    request = asyncio.create_task(bot._process_event(event('ask', '帮我看看图片')))
    await asyncio.sleep(0)
    acl.get_user.return_value = {'role': 'blocked'}
    await bot._process_event(event('new', ms=1))
    await asyncio.wait_for(request, 1)
    bot._request.assert_not_awaited()
    inspection.publish_to_topic.assert_not_awaited()


@pytest.mark.parametrize('change', ['role', 'model', 'stop'])
async def test_access_rechecked_before_next_download_and_publish(bot, change):
    async def fetch(method, path, **kwargs):
        if path.endswith('/messages'):
            return dict(items=[photo('first'), photo('second', 2)])
        if change == 'role':
            acl.get_user.return_value = {'role': 'viewer'}
        elif change == 'model':
            config.main['event']['llm']['vision_input'] = False
        else:
            await bot.stop()
        return PHOTO

    bot._request.side_effect = fetch
    await bot._process_event(event('ask', '比较最近两张图片'))
    assert bot._request.await_count == 2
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
    assert 'message_context' not in published()
    await bot._process_event(event('private', '看上图') | {'chat_type': 'p2p'})
    acl.get_user.return_value = {'role': 'viewer'}
    await bot._process_event(event('viewer', '看上图'))
    acl.get_user.return_value = {'role': 'operator'}
    config.main['event']['llm']['vision_input'] = False
    await bot._process_event(event('off', '看上图'))
    bot._request.assert_not_awaited()
    assert inspection.publish_to_topic.await_count == 4


async def test_image_and_page_budgets(bot, monkeypatch):
    monkeypatch.setattr(feishu_images, '_IMAGE_TOTAL_BYTES', len(PHOTO[0]))
    monkeypatch.setattr(feishu_images, '_IMAGE_MAX_PAGES', 1)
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
    assert feishu_images.context_image_settings({}) == {'read_context_images': True, 'context_message_limit': 15}


async def test_bare_mention_accepts_group_photo(bot):
    await follow_up(bot, '@_user_1 ', event('new', sender='bob', ms=10000))
    assert context()['messages'][0]['user_id'] == 'bob'
    assert context()['direction'] == 'after'
    assert published()['text'] == '@_user_1 '


async def test_all_group_images_include_post(bot):
    post = photo('post', msg_type='post', body={'content': POST})
    bot._request.side_effect = [dict(items=[post]), PHOTO, PHOTO]
    await asyncio.wait_for(bot._process_event(event('ask', '识别群里所有图片')), 1)
    assert len(context()['messages']) == 2
    assert '上限' in context()['notice']
    assert [call.args[1].split('/')[-1] for call in bot._request.await_args_list[1:]] == ['b', 'a']


async def test_group_post_followup_requires_pending_mention(bot):
    post = event('rich', sender='bob', ms=10) | {'message_type': 'post', 'content': POST}
    await bot._process_event(post | {'message_id': 'unrequested'})
    bot._request.assert_not_awaited()
    inspection.publish_to_topic.assert_not_awaited()
    await follow_up(bot, '比较接下来两张图片', post | {'chat_id': 'different'}, post)
    assert [m['user_id'] for m in context()['messages']] == ['bob', 'bob']
    assert [call.args[1].split('/')[-1] for call in bot._request.await_args_list] == ['b', 'a']


async def test_reply_targets_only_quoted_photo_and_preserves_command(bot):
    command = '@_user_1 有几个人？'
    bot._request.side_effect = [dict(items=[photo('recent'), photo('quoted', 90_000_000)]), PHOTO]
    await bot._process_event(event('ask', command) | {'parent_id': 'quoted'})
    assert bot._request.await_args_list[0].args[1] == '/open-apis/im/v1/messages/quoted'
    assert image_ids() == ['quoted']
    assert context()['direction'] == 'reply'
    payload = published()
    assert payload['text'] == command and payload['message_id'] == 'ask'


async def test_reply_failed_download_is_not_silently_treated_as_text(bot):
    bot._request.side_effect = [dict(items=[photo('quoted')]), None]
    await bot._process_event(event('ask', '@_user_1 有几个人？') | {'parent_id': 'quoted'})
    assert not context()['messages'] and '下载' in context()['error']


@pytest.mark.parametrize('invalid', [{'chat_id': 'other'}, {'deleted': True}, {'message_id': 'other'}])
async def test_reply_never_substitutes_another_photo(bot, invalid):
    bot._request.return_value = dict(items=[photo('quoted') | invalid], has_more=True)
    await bot._process_event(event('ask', '识别这张图片') | {'parent_id': 'quoted'})
    assert not context()['messages'] and '引用' in context()['error']
    bot._request.assert_awaited_once()


@pytest.mark.parametrize('command,result', [
    ('帮我分析一下', dict(items=[photo('old', msg_type='text')])),
    ('帮我总结一下这段文字', RuntimeError('lookup failed')),
    ('帮我总结一下这段文字', asyncio.TimeoutError()),
])
async def test_text_reply_stays_text_only(bot, command, result):
    bot._request.side_effect = [result]
    await bot._process_event(event('ask', command) | {'parent_id': 'old'})
    bot._request.assert_awaited_once()
    assert published()['text'] == command and 'message_context' not in published()


@pytest.mark.parametrize('switch', ['read_all_context_images', 'read_context_images'])
async def test_add_respects_nested_image_options_and_explicit_overrides(switch):
    config = {switch: False, 'context_message_limit': 3}
    with patch.object(channel, 'add_channel_config', side_effect=lambda *args: args[2]):
        for override in ({}, {'read_context_images': True}):
            req = channel.AddChannelReq(id='test', platform='feishu', config=config, **override)
            saved = (await channel.add_channel(req))['channel']
            assert saved['read_context_images'] is bool(override)
            assert saved['context_message_limit'] == 3


async def test_settings_update_preserves_switch_and_lists_only_public_options(monkeypatch):
    cfg = {'read_all_context_images': False, 'context_message_limit': 3, 'app_id': 'test'}
    entry = {'id': 'fs', 'platform': 'feishu', 'config': cfg, 'enabled': False}
    monkeypatch.setattr(config, 'main', {'channel_configs': [entry]})
    monkeypatch.setattr(channel.manager, 'restart_adapter', AsyncMock())
    await channel.update_channel('fs', channel.UpdateChannelReq(context_message_limit=7))
    assert entry['config'] == {'read_context_images': False, 'context_message_limit': 7, 'app_id': 'test'}
    status = channel.list_channels()['channels'][0]
    assert status['context_message_limit'] == 7 and not status['read_context_images']
    assert 'config' not in status and 'app_id' not in status
    await channel.update_channel('fs', channel.UpdateChannelReq(enabled=False))
    assert entry['config']['context_message_limit'] == 7 and not entry['config']['read_context_images']
    await channel.update_channel('fs', channel.UpdateChannelReq(config={'context_message_limit': 8}))
    assert entry['config'] == {'read_context_images': False, 'context_message_limit': 8, 'app_id': 'test'}
    await channel.update_channel('fs', channel.UpdateChannelReq(config={'app_id': 'replacement'}))
    assert entry['config'] == {'read_context_images': False, 'context_message_limit': 8, 'app_id': 'replacement'}
    await channel.update_channel('fs', channel.UpdateChannelReq(config={'read_all_context_images': True}))
    assert entry['config']['read_context_images'] is True and 'read_all_context_images' not in entry['config']


async def test_other_channel_options_and_status_stay_unchanged(monkeypatch):
    monkeypatch.setattr(config, 'main', {})
    monkeypatch.setattr(channel.manager, 'restart_adapter', AsyncMock())
    req = channel.AddChannelReq(id='other', platform='telegram', config={'name': 'test'})
    saved = (await channel.add_channel(req))['channel']
    assert saved['config'] == {'name': 'test'}
    status = channel.list_channels()['channels'][0]
    assert 'read_context_images' not in status and 'context_message_limit' not in status
    await channel.update_channel('other', channel.UpdateChannelReq(config={'mode': 'new'}))
    assert saved['config'] == {'mode': 'new'}
    with pytest.raises(channel.fastapi.HTTPException):
        await channel.update_channel('other', channel.UpdateChannelReq(read_context_images=True))


@pytest.mark.parametrize('bad', [True, 0, 51, '3'])
async def test_nested_limit_validation(bad):
    req = channel.AddChannelReq(id='fs', platform='feishu', config={'context_message_limit': bad})
    with patch.object(channel, 'add_channel_config') as add, pytest.raises(channel.fastapi.HTTPException):
        await channel.add_channel(req)
    add.assert_not_called()


async def test_viewer_text_reply_does_not_request_image_access(bot):
    acl.get_user.return_value = {'role': 'viewer'}
    await bot._process_event(event('ask', '今天星期几') | {'parent_id': 'old'})
    bot._request.assert_not_awaited()
    assert 'message_context' not in published()


async def test_multiple_members_can_supply_new_photos_after_one_command(bot):
    await follow_up(bot, '@_user_1 比较接下来群里的所有图片',
                    event('first', sender='bob', ms=1), event('second', sender='carol', ms=2))
    assert context()['direction'] == 'after'
    assert [m['user_id'] for m in context()['messages']] == ['bob', 'carol']


async def test_history_skips_oversize_image_and_keeps_others(bot):
    bot._request.side_effect = [dict(items=[photo('too_big'), photo('small', 2)]),
                                ValueError('图片超过本次读取大小限制'), PHOTO]
    await asyncio.wait_for(bot._process_event(event('ask', '@_user_1 比较最近两张照片')), 1)
    assert '大小限制' in context()['error']
    assert image_ids() == ['small']
