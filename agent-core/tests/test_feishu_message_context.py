"""飞书群聊离线测试。文字指令和图片分别投递，检查最终发布的事件。"""
import asyncio
import json
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

with patch.dict(os.environ, DB_PATH=':memory:'):
    import config

import collector
from api import channel, inspection, motus_stream
from channel import acl, manager as channels, store
from channel.adapters import feishu, feishu_images

NOW = 1_700_000_000_500
PHOTO = (b'jpeg', {'Content-Type': 'image/jpeg'})
MENTION = dict(message_id='ask', chat_id='group', sender={'id': 'alice'}, msg_type='text',
               mentions=[{'key': '@_user_1', 'id_type': 'open_id', 'id': 'bot'}])


def event(mid, text='', *, ms=1, sender='alice', chat='group', **fields):
    return dict(message_id=mid, sender_id=sender, sender_type='user', chat_type='group', chat_id=chat,
                create_time=str(NOW + ms), message_type='text' if text else 'image',
                content=json.dumps({'text': text} if text else {'image_key': mid}),
                mentions=[{'open_id': 'bot'}] if text else []) | fields


def photo(mid, age=1, **fields):
    return dict(message_id=mid, msg_type='image', chat_id='group', sender={'id': 'bob'},
                create_time=str(NOW - age), body={'content': json.dumps({'image_key': mid})}) | fields


@pytest.fixture
def bot(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'main', {'event': {'llm': {'vision_input': True}}})
    monkeypatch.setattr(acl, 'get_user', Mock(return_value={'role': 'operator'}))
    monkeypatch.setattr(inspection, 'publish_to_topic', AsyncMock())
    monkeypatch.setattr(motus_stream, 'push_event', AsyncMock())
    monkeypatch.setattr(store, '_ROOT', tmp_path)
    manager = channels.ChannelManager()
    monkeypatch.setattr(channels, 'manager', manager)
    manager.sync_from_canvas = Mock()
    manager.active_input_channels.add('fs')
    adapter = feishu.FeishuAdapter('fs', 'feishu', {'context_message_limit': 2}, manager._on_inbound_message)
    manager._adapters['fs'] = adapter
    adapter._bot_open_id = 'bot'
    adapter._request = AsyncMock(return_value=PHOTO)
    return adapter


async def ask(bot, text, *images, **fields):
    task = asyncio.create_task(bot._process_event(event('ask', text, ms=0, **fields)))
    await asyncio.sleep(0)
    for image in images:
        await bot._process_event(image)
    await asyncio.wait_for(task, 1)
    inspection.publish_to_topic.assert_awaited_once()
    payload = json.loads(inspection.publish_to_topic.await_args.args[1])
    assert (payload['message_id'], payload['text'], payload['user_id']) == ('ask', text, 'alice')
    assert not bot._images._waits
    return payload.get('message_context', {})


@pytest.mark.parametrize('text', ['向前走两步', '拍一张照片发给我', '帮我截图', '发一张图片给我',
                                  '读一下这张表格', '打开下一张卡片', '请重复上面的文字',
                                  '图片压缩是什么意思？', '支持哪些图片格式？', '什么是 OCR？', '生成一张图片',
                                  '图像识别是什么意思', '支持图片识别吗？', '你能读图吗', '如何识别图片中的文字',
                                  '最近图片为什么发不出去', '图片和图像有什么区别？'])
async def test_text_only(bot, text):
    assert not await ask(bot, '@_user_1 ' + text)
    bot._request.assert_not_awaited()


@pytest.mark.parametrize('text,after,expected,error', [
    ('@_user_1 ', ['bob'], ['new1'], ''), ('比较接下来群里的所有图片', ['bob', 'carol'], ['new1', 'new2'], ''),
    ('比较我接下来发的两张图片', ['bob', 'alice', 'alice'], ['new2', 'new3'], ''),
    ('帮我看看图片', ['bob'], ['new1'], ''), ('帮我看看2张图片', ['bob'], ['new1'], '1/2'),
    ('识别图片', ['bob'], ['new1'], ''), ('看一下这两张', ['bob', 'carol'], ['new1', 'new2'], ''),
    ('对比上一张图片和接下来发的图片', ['bob'], ['recent', 'new1'], ''),
    ('对比接下来发的图片和上一张图片', ['carol'], ['recent', 'new1'], ''),
    ('对比上一张图片和我接下来发的图片', ['bob', 'alice'], ['recent', 'new2'], ''),
    ('对比这张图片和接下来发的图片', ['bob'], ['mine', 'new1'], ''),
    ('我刚发的最后一张图片', [], ['mine'], ''), ('比较最近两张图片和接下来一张图片', [], [], '最多读取'),
    ('帮我看看图片', [], ['mine', 'recent'], ''), ('分析下图片', [], ['mine', 'recent'], ''),
    ('帮我看看截图', [], ['mine', 'recent'], ''), ('请看下图', [], [], '超时'), ('请读我稍后发的图片', [], [], '超时'),
])
async def test_selection(bot, monkeypatch, text, after, expected, error):
    monkeypatch.setattr(feishu_images, '_IMAGE_WAIT', 0.05 if after else 0)
    monkeypatch.setattr(feishu_images, '_EXPLICIT_IMAGE_WAIT', 1 if after else 0)
    history = dict(items=[photo('recent'), photo('mine', 90000000, sender={'id': 'alice'})])
    bot._request.side_effect = lambda method, path, **kw: PHOTO if '/resources/' in path else history
    photos = [event(f'new{i}', ms=i, sender=user) for i, user in enumerate(after, 1)]
    ctx = await ask(bot, text, *photos, parent_id='mine' if '这张' in text else '')
    assert [m['message_id'] for m in ctx['messages']] == expected
    assert error in ctx['error'] if error else 'error' not in ctx
    assert bot._request.await_count == len(expected) + int('recent' in expected or 'mine' in expected)
    if '对比' in text:
        assert [m['direction'] for m in ctx['messages']] == ['before', 'after']


@pytest.mark.parametrize('chat,sender', [('group', 'bob'), ('other', 'alice')])
async def test_concurrent_requests(bot, chat, sender):
    old = asyncio.create_task(bot._process_event(event('old', '看图片', ms=-1)))
    events = [event('a', '@_user_1 ', ms=0), event('b', '@_user_1 ', ms=0, sender=sender, chat=chat),
              event('early', ms=-2), event('late', ms=60000), event('one', sender='carol', ms=10000),
              event('one', sender='carol', ms=10000), event('two', chat='other')]
    await asyncio.wait_for(asyncio.gather(*(bot._process_event(e) for e in events)), 1)
    requests = [json.loads(c.args[1]) for c in inspection.publish_to_topic.await_args_list]
    assert old.cancelled() and len(requests) == 2 and not bot._images._waits
    assert {p['message_id']: p['message_context']['messages'][0]['message_id'] for p in requests} == {
        'a': 'one', 'b': 'one' if chat == 'group' else 'two'}


@pytest.mark.parametrize('result,download,error', [
    (dict(items=[photo('quoted')]), PHOTO, ''), (dict(items=[photo('quoted')]), None, '下载'),
    (dict(items=[photo('old', msg_type='text')]), None, None), (RuntimeError(), None, None),
    (asyncio.TimeoutError(), None, None), *[(dict(items=[photo('quoted') | fields]), None, '引用')
        for fields in ({'deleted': True}, {'chat_id': 'other'}, {'message_id': 'other'})],
])
async def test_quote(bot, result, download, error):
    bot._request.side_effect = [result, download]
    ctx = await ask(bot, '识别这张图片' if error == '引用' else '@_user_1 有几个人？', parent_id='quoted')
    assert bot._request.await_args_list[0].args[1].endswith('/messages/quoted')
    assert [m['message_id'] for m in ctx.get('messages', [])] == (['quoted'] if download else [])
    assert not ctx if error is None else error in ctx.get('error', '')


async def test_history_paging_and_visibility(bot, monkeypatch):
    channels.manager._record_chat_exchange('fs', 'group', 'user', '按红色标签分类')
    channels.manager._record_chat_exchange('fs', 'other', 'user', '其他群的要求')
    await bot._process_event(event('standalone'))
    bot._request.assert_not_awaited()
    bot._request.side_effect = [dict(items=[photo('future', -1), photo('same', 0), photo('x', chat_id='other'),
        photo('text', msg_type='text'), photo('new')], has_more=True, page_token='p2'),
        dict(items=[photo('new'), photo('gone', deleted=True), photo('old', 2), photo('extra', 3)]), PHOTO, PHOTO]
    ctx = await ask(bot, '请看上面的图片')
    assert [m['message_id'] for m in ctx['messages']] == ['old', 'new'] and '上限' in ctx['notice']
    assert bot._request.await_args_list[1].kwargs['params']['page_token'] == 'p2'
    topic, body = inspection.publish_to_topic.await_args.args
    trigger = collector._build_trigger([dict(source=f'dds:{topic}', text=body, ts=1),
                                        dict(source='dds:/perception/asr', text='语音', ts=2)], True)
    assert trigger['_channel_message_ids'] == ['ask'] and trigger['_activity_text'] == '请看上面的图片\n语音'
    assert '按红色标签分类' in trigger['text'] and '其他群的要求' not in trigger['text']
    assert 'source_message_id' in trigger['text'] and 'message_context' in trigger['text']
    monkeypatch.setattr(inspection, '_last_frame', {})
    await inspection._push_factory(topic)(body.encode(), 'data/json')
    assert 'message_context' not in json.loads(inspection._last_frame[topic])
    assert 'message_context' not in motus_stream.push_event.await_args.args[0]['payload']


@pytest.mark.parametrize('text,responses,ids,error', [
    ('比较最近两张照片', [dict(items=[photo('big'), photo('small', 2)]), ValueError('大小限制'), PHOTO], ['small'], '大小限制'),
    ('看上图', [dict(items=[photo('a'), photo('b')]), PHOTO], ['a'], '上限'),
    ('看上图', [dict(items=[], has_more=True, page_token='p2')], [], '页数'),
    ('对比上一张图片和接下来发的图片', [RuntimeError(), PHOTO], ['new'], '历史'),
])
async def test_partial_results(bot, monkeypatch, text, responses, ids, error):
    monkeypatch.setattr(feishu_images, '_IMAGE_TOTAL_BYTES', len(PHOTO[0]))
    monkeypatch.setattr(feishu_images, '_IMAGE_MAX_PAGES', 1)
    bot._request.side_effect = responses
    ctx = await ask(bot, text, event('new', sender='bob'))
    assert [m['message_id'] for m in ctx['messages']] == ids and error in ctx['error']


@pytest.mark.parametrize('change', ['role', 'vision', 'stop', 'channel', 'waiting'])
async def test_access_rechecked(bot, change):
    async def fetch(method, path, **kwargs):
        if path.endswith('/messages'):
            return dict(items=[photo('first'), photo('second', 2)])
        if change == 'role':
            acl.get_user.return_value = {'role': 'viewer'}
        elif change == 'vision':
            config.main['event']['llm']['vision_input'] = False
        elif change == 'channel':
            channels.manager._adapters.clear()
        else:
            await bot.stop()
        return PHOTO

    bot._request.side_effect = fetch
    if change == 'waiting':
        task = asyncio.create_task(bot._process_event(event('ask', '帮我看看图片', ms=0)))
        await asyncio.sleep(0)
        acl.get_user.return_value = {'role': 'blocked'}
        await bot._process_event(event('new'))
        await asyncio.wait_for(task, 1)
        bot._request.assert_not_awaited()
    else:
        await bot._process_event(event('ask', '比较最近两张图片'))
        assert bot._request.await_count == 2
    inspection.publish_to_topic.assert_not_awaited()


@pytest.mark.parametrize('switch', ['read_all_context_images', 'read_context_images'])
async def test_image_switch_off(bot, switch):
    bot.config = {switch: False}
    await bot._process_event(event('unaddressed', '看上图', mentions=[]))
    assert not await ask(bot, '看上图')
    bot._request.assert_not_awaited()


@pytest.mark.parametrize('limit', [0, 51])
async def test_invalid_limit(bot, limit):
    bot.config['context_message_limit'] = limit
    assert '上限' in (await ask(bot, '看上图'))['error']
    bot._request.assert_not_awaited()


@pytest.mark.parametrize('role,vision,fields', [('viewer', True, {}), ('operator', False, {}),
    ('operator', True, {'chat_type': 'p2p'}), ('viewer', True, {'parent_id': 'old'})])
async def test_no_image_io(bot, role, vision, fields):
    acl.get_user.return_value = {'role': role}
    config.main['event']['llm']['vision_input'] = vision
    ctx = await ask(bot, '今天星期几' if 'parent_id' in fields else '看上图', **fields)
    assert not ctx.get('messages')
    bot._request.assert_not_awaited()


@pytest.mark.parametrize('invalid', [{'deleted': True}, {'updated': True}, {'chat_id': 'other'}, {'sender': {'id': 'other'}},
                                    {'mentions': [{'id_type': 'open_id', 'id': 'other'}]}])
async def test_verify_before_dedup(bot, invalid):
    command = event('ask', '@_user_1 报告状态')
    await bot._process_event(command | {'mentions': [{'open_id': 'other'}]})
    bot._request.assert_not_awaited()
    bot._request.return_value = {'items': [MENTION | invalid]}
    await bot._process_event(command | {'mentions': [{'open_id': ''}]})
    inspection.publish_to_topic.assert_not_awaited()
    await bot._process_event(command)
    await bot._process_event(command)
    inspection.publish_to_topic.assert_awaited_once()


async def test_transient_mention_lookup(bot):
    bot._request.side_effect = [ConnectionError('DNS'), {'items': [MENTION]}]
    assert not await ask(bot, '@_user_1 报告状态', mentions=[])
    assert bot._request.await_count == 2


@pytest.mark.parametrize('outcome', ['verified', 'unverified', 'text_before', 'text_after', 'superseded'])
async def test_photo_during_verification(bot, outcome):
    async def fetch(method, path, **kwargs):
        if not path.endswith('/ask'):
            return PHOTO
        if outcome == 'text_before':
            await bot._process_event(event('new', '报告状态'))
        await bot._process_event(event('photo', sender='bob', ms=2))
        if outcome == 'text_after':
            await bot._process_event(event('new', '报告状态', ms=3))
        if outcome == 'superseded':
            await asyncio.gather(bot._process_event(event('new', '看下图', ms=3)),
                                 bot._process_event(event('new-photo', ms=4)))
        return {'items': [] if outcome == 'unverified' else [MENTION]}

    bot._request.side_effect = fetch
    await asyncio.wait_for(bot._process_event(event('ask', '@_user_1 ', ms=0, mentions=[])), 1)
    assert not bot._images._waits and bot._request.await_count == (1 if outcome == 'unverified' else 2)
    assert [json.loads(c.args[1])['message_id'] for c in inspection.publish_to_topic.await_args_list] == {
        'verified': ['ask'], 'unverified': [], 'text_before': ['new', 'ask'],
        'text_after': ['new', 'ask'], 'superseded': ['new']}[outcome]


async def test_text_does_not_cancel_photo_wait(bot):
    waiting = asyncio.create_task(bot._process_event(event('ask', '看下图', ms=0)))
    await asyncio.sleep(0)
    await bot._process_event(event('status', '报告状态', parent_id='text'))
    inspection.publish_to_topic.assert_awaited_once()
    bot._request.assert_not_awaited()
    await bot._process_event(event('photo', sender='bob', ms=2))
    await asyncio.wait_for(waiting, 1)
    status, request = [json.loads(c.args[1]) for c in inspection.publish_to_topic.await_args_list]
    assert status['text'] == '报告状态' and 'message_context' not in status
    assert request['message_context']['messages'][0]['message_id'] == 'photo'


async def test_cache(bot):
    async def download(budget=100):
        return await bot._images._download(feishu_images._Image('pic', 'key', 'alice', NOW), budget)

    first, second = await asyncio.gather(download(), download())
    assert first.path == second.path and first.size == len(PHOTO[0])
    with pytest.raises(ValueError):
        await download(1)
    bot._request.assert_awaited_once()
    os.unlink(first.path)
    await download()
    assert bot._request.await_count == 2


@pytest.mark.parametrize('kind,label', [('sticker', '[表情]'), ('image', '[图片]'), ('file', '[文件]'),
                                       ('audio', '[语音]'), ('media', '[视频]')])
async def test_private_attachment(bot, kind, label):
    raw = event('file', chat_type='p2p', message_type=kind, content=json.dumps({'image_key': 'i', 'file_key': 'f'}))
    bot._request.side_effect = [PHOTO, PHOTO, ValueError('bad response')]
    first, second = [await bot._parse_content(raw) for _ in range(2)]
    assert first[0].startswith(label) and first[1][0].mime == second[1][0].mime == 'image/jpeg'
    assert first[1][0].path != second[1][0].path and not (store._ROOT / 'fs' / 'cache').exists()
    await bot._process_event(raw)
    assert json.loads(inspection.publish_to_topic.await_args.args[1])['text'] == label


@pytest.mark.parametrize('bad', [True, 0, 51, '3'])
async def test_nested_limit_validation(bad):
    req = channel.AddChannelReq(id='fs', platform='feishu', config={'context_message_limit': bad})
    with patch.object(channel, 'add_channel_config') as add, pytest.raises(channel.fastapi.HTTPException):
        await channel.add_channel(req)
    add.assert_not_called()


@pytest.mark.parametrize('switch', ['read_all_context_images', 'read_context_images'])
async def test_settings(bot, monkeypatch, switch):
    monkeypatch.setattr(channel.manager, 'restart_adapter', AsyncMock())
    assert feishu_images.context_image_settings({}) == dict(read_context_images=True, context_message_limit=15)
    cfg = {'app_id': 'app', switch: False, 'context_message_limit': 3}
    entry = (await channel.add_channel(channel.AddChannelReq(id='fs', platform='feishu', config=cfg)))['channel']
    assert entry['config'] == {}  # main 的 API 返回脱敏视图，原配置只从内部读取。
    entry = channels.get_channel_config('fs')
    assert entry['config'] == dict(app_id='app', read_context_images=False, context_message_limit=3)
    for updates in ({'enabled': False}, {'context_message_limit': 7}, {'config': {'context_message_limit': 8}}):
        result = await channel.update_channel('fs', channel.UpdateChannelReq(**updates))
        assert result['channel']['config'] == {}
    status = channel.list_channels()['channels'][0]
    assert status['context_message_limit'] == 8 and not status['read_context_images']
    assert 'config' not in status and 'app_id' not in status
    await channel.update_channel('fs', channel.UpdateChannelReq(config={'app_id': 'new'}))
    assert entry['config'] == dict(app_id='new', read_context_images=False, context_message_limit=8)
    await channel.update_channel('fs', channel.UpdateChannelReq(**{switch: True}))
    assert entry['config']['read_context_images'] is True
    await channel.add_channel(channel.AddChannelReq(id='other', platform='telegram'))
    assert 'read_context_images' not in channel.list_channels()['channels'][1]
    with pytest.raises(channel.fastapi.HTTPException):
        await channel.update_channel('other', channel.UpdateChannelReq(read_context_images=True))


@pytest.mark.parametrize('missing', [{}, feishu.FeishuError(99991672, 'missing info')])
async def test_probe(bot, missing):
    bot._bot_open_id = ''
    bot._request.side_effect = [missing, {'bot': {'open_id': 'bot'}}, missing, missing]
    assert (await bot._probe(force=True))[0]
    await bot._process_event(event('group', '@_user_1 报告状态'))
    inspection.publish_to_topic.assert_not_awaited()
    await bot._process_event(event('private', '报告状态', chat_type='p2p', mentions=[]))
    inspection.publish_to_topic.assert_awaited_once()
    for _ in range(2):  # 首次获取身份后，临时缺失不清空它。
        assert (await bot._probe(force=True))[0] and bot._bot_open_id == 'bot'
    await bot._process_event(event('group', '@_user_1 报告状态'))
    assert inspection.publish_to_topic.await_count == 2
    bot.config['bot_to_bot_enabled'] = True
    assert not (await bot._probe(force=True))[0]


@pytest.fixture
def runtime(bot, monkeypatch):
    config.main['channel_configs'] = [dict(id='fs', platform='feishu', enabled=True, config={})]
    monkeypatch.setattr(feishu.FeishuAdapter, 'start', AsyncMock())
    return channels.ChannelManager()


@pytest.mark.parametrize('failures', [0, 1, 2, 3])
async def test_feishu_start_retries(runtime, monkeypatch, failures):
    cfg = channels.get_channel_config('fs')
    feishu.FeishuAdapter.start.side_effect = [ConnectionError('DNS')] * failures + [None]
    monkeypatch.setattr(asyncio, 'sleep', AsyncMock())
    await runtime._start_adapter(cfg)
    assert feishu.FeishuAdapter.start.await_count == min(failures + 1, 3)
    assert [c.args for c in asyncio.sleep.await_args_list] == [(5,)] * min(failures, 2)
    assert ('fs' in runtime._adapters) == (failures < 3)
    assert cfg['status'] == ('connected' if failures < 3 else 'error')
    assert not runtime._starting


async def test_feishu_watchdog_tries_once(runtime, monkeypatch):
    feishu.FeishuAdapter.start.side_effect = ConnectionError('DNS')
    monkeypatch.setattr(asyncio, 'sleep', AsyncMock())
    runtime._push_error = AsyncMock()
    await runtime._check_one('fs')
    feishu.FeishuAdapter.start.assert_awaited_once()
    asyncio.sleep.assert_not_awaited()
    assert 'Failed to start fs' in runtime._push_error.await_args.args[0]


async def test_regular_adapter_retries_status_write(bot, monkeypatch):
    adapter = SimpleNamespace(channel_id='other', platform='test', start=AsyncMock())
    monkeypatch.setitem(channels._ADAPTER_CLASSES, 'test', lambda **kw: adapter)
    monkeypatch.setattr(channels, '_update_status', Mock(side_effect=[OSError('db'), None]))
    runtime = channels.ChannelManager()
    await runtime._start_adapter(dict(id='other', platform='test', config={}), delay=0)
    assert adapter.start.await_count == 2 and 'other' in runtime._adapters


@pytest.mark.parametrize('action', ['stop', 'delete', 'update'])
async def test_feishu_change_during_retry(runtime, monkeypatch, action):
    cfg = channels.get_channel_config('fs')

    def change(_):
        if action == 'delete':
            config.main['channel_configs'].clear()
        elif action == 'stop':
            cfg['enabled'] = False
        else:
            cfg['config']['app_id'] = 'new'

    feishu.FeishuAdapter.start.side_effect = [ConnectionError('DNS'), None]
    monkeypatch.setattr(asyncio, 'sleep', AsyncMock(side_effect=change))
    await runtime.restart_adapter('fs')
    asyncio.sleep.assert_awaited_once_with(5)
    assert not runtime._starting
    if action == 'update':
        assert runtime._adapters['fs'].config['app_id'] == 'new'
    else:
        feishu.FeishuAdapter.start.assert_awaited_once()
        assert not runtime._adapters and 'status' not in cfg


async def test_concurrent_start(runtime):
    async def start():
        await asyncio.sleep(0)

    feishu.FeishuAdapter.start.side_effect = start
    await asyncio.gather(runtime.restart_adapter('fs'), runtime.restart_adapter('fs'))
    feishu.FeishuAdapter.start.assert_awaited_once()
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
