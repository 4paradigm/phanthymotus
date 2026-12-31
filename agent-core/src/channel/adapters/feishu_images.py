"""飞书群聊图片访问。Agent 决定取图参数，渠道仅查询、等待和下载。"""

import asyncio
import hashlib
import json
from collections import OrderedDict
from typing import Annotated, TYPE_CHECKING, NamedTuple
from weakref import WeakValueDictionary

import config
from channel import store
from channel.adapter import KIND_IMAGE, _DEDUP_MAX
from channel.media import limit_for

if TYPE_CHECKING:
    from channel.adapters.feishu import FeishuAdapter

_EXPLICIT_IMAGE_WAIT = 30
_IMAGE_IO_TIMEOUT = 20
IMAGE_FIELDS = frozenset({'read_context_images'})
LEGACY_IMAGE_SWITCH = 'read_all_context_images'


def context_image_settings(config: dict) -> dict:
    return {
        'read_context_images': config.get(
            'read_context_images', config.get(LEGACY_IMAGE_SWITCH, True)),
    }


def normalize_image_config(channel_id: str, cfg: dict) -> dict:
    settings = context_image_settings(cfg)
    if type(settings['read_context_images']) is not bool:
        raise ValueError('群聊读图开关应为布尔值')
    return {k: v for k, v in cfg.items() if k not in (LEGACY_IMAGE_SWITCH, 'context_message_limit')} | settings


def merge_image_settings(cfg: dict, current: dict) -> dict:
    """只改读图时保留连接配置，替换连接配置时保留读图设置。"""
    incoming = dict(cfg)
    incoming.pop('context_message_limit', None)
    if LEGACY_IMAGE_SWITCH in incoming:
        incoming.setdefault('read_context_images', incoming.pop(LEGACY_IMAGE_SWITCH))
    settings = context_image_settings(current | incoming)
    return (current if cfg and incoming.keys() <= IMAGE_FIELDS else {}) | incoming | settings


def _created_ms(message: dict) -> int:
    value = str(message.get('create_time', ''))
    return int(value) if value.isdecimal() and len(value) <= 16 else 0


def message_content(raw: dict) -> dict:
    """实时消息和历史消息共用飞书 content 的 JSON 解析。"""
    try:
        content = json.loads(raw.get('content') or '{}')
    except (TypeError, ValueError):
        return {}
    return content if isinstance(content, dict) else {}


class _Image(NamedTuple):
    message_id: str
    key: str
    user_id: str
    created: int


def _images(raw: dict) -> list[_Image]:
    """将实时事件和历史记录转为相同的图片标识，不下载图片或留存消息正文。"""
    mid = raw.get('message_id')
    kind = raw.get('message_type') or raw.get('msg_type')
    if not mid or kind not in ('image', 'post') or raw.get('deleted'):
        return []
    sender = raw.get('sender_id') or (raw.get('sender') or {}).get('id', '')
    content = message_content(raw.get('body') or raw)
    keys = [content.get('image_key')]
    if kind == 'post':
        rows = content.get('content')
        if not isinstance(rows, list):
            return []
        keys = [el.get('image_key') for row in rows if isinstance(row, list)
                for el in row if isinstance(el, dict) and el.get('tag') == 'img']
    return [_Image(mid, key, sender, _created_ms(raw)) for key in keys if isinstance(key, str) and key]


class _Wait:
    def __init__(self, source, limit, sender):
        self.source, self.limit, self.sender = source, limit, sender
        self.photos: dict[tuple[str, str], _Image] = {}
        self.ready = asyncio.Event()

    def add(self, image):
        if ((not self.limit or len(self.photos) < self.limit)
                and 0 < image.created - _created_ms(self.source) <= _EXPLICIT_IMAGE_WAIT * 1000
                and (not self.sender or image.user_id == self.sender)):
            self.photos[image.message_id, image.key] = image
            if self.limit and len(self.photos) == self.limit:
                self.ready.set()


class FeishuImages:
    def __init__(self, adapter: 'FeishuAdapter'):
        self._adapter = adapter
        self._sources: OrderedDict[str, dict] = OrderedDict()
        self._recent: OrderedDict[tuple[str, str, str], _Image] = OrderedDict()
        self._waits: set[_Wait] = set()
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._closed = False

    @property
    def enabled(self) -> bool:
        return context_image_settings(self._adapter.config)['read_context_images'] is True

    def close(self):
        self._closed = True
        for wait in self._waits:
            wait.ready.set()
        self._sources.clear()
        self._recent.clear()

    def remember(self, raw, verified):
        if self._closed or not self.enabled:
            return
        self._sources[raw['message_id']] = {k: raw.get(k, '') for k in (
            'message_id', 'chat_id', 'sender_id', 'message_type', 'parent_id', 'create_time')} | {
                'verified': verified, 'deadline': asyncio.get_running_loop().time() + _EXPLICIT_IMAGE_WAIT}
        if len(self._sources) > _DEDUP_MAX:
            self._sources.popitem(last=False)

    def receive(self, raw):
        if self._closed or not self.enabled:
            return
        cutoff = _created_ms(raw) - _EXPLICIT_IMAGE_WAIT * 1000
        while self._recent and next(iter(self._recent.values())).created < cutoff:
            self._recent.popitem(last=False)
        for image in _images(raw):
            self._recent[raw['chat_id'], image.message_id, image.key] = image
            for wait in self._waits:
                if wait.source['chat_id'] == raw['chat_id']:
                    wait.add(image)

    async def _lookup(self, source, direction, limit, sender, images, can_read):
        if direction == 'after':
            for image in sorted(images, key=lambda image: image.created, reverse=True):
                yield image
            return
        parent = source.get('parent_id') if direction == 'reply' else ''
        if direction == 'reply' and not parent:
            raise ValueError('当前消息没有引用图片消息')
        path = '/open-apis/im/v1/messages' + (f'/{parent}' if parent else '')
        params = {'user_id_type': 'open_id'} if parent else dict(
            container_id_type='chat', container_id=source['chat_id'], sort_type='ByCreateTimeDesc',
            page_size=50, end_time=str(_created_ms(source) // 1000 + 1))
        found, tokens = set(), set()
        while can_read():
            data = await self._adapter._request('GET', path, params=dict(params))
            for item in data.get('items') or []:
                mid = item.get('message_id')
                if (item.get('chat_id') != source['chat_id'] or mid == source['message_id']
                        or (parent and mid != parent)):
                    continue
                for image in reversed(_images(item)):
                    if (0 < image.created < _created_ms(source) and (not sender or image.user_id == sender)
                            and (mid, image.key) not in found):
                        found.add((mid, image.key))
                        yield image
                        if limit and len(found) == limit:
                            return
            if parent or not data.get('has_more'):
                break
            token = data.get('page_token')
            if not token or token in tokens:
                raise ValueError('飞书历史消息分页未能继续')
            tokens.add(token)
            params['page_token'] = token

    async def _download(self, image: _Image):
        channel = self._adapter.channel_id
        resource = f'{channel}\0image\0{image.message_id}\0{image.key}'
        key = hashlib.sha256(resource.encode()).hexdigest()[:32]
        budget = limit_for('feishu', KIND_IMAGE)
        async with self._locks.setdefault(key, asyncio.Lock()):
            file = store.cached_attachment(channel, key, KIND_IMAGE, 'image.jpg', '') or await self._adapter._download(
                image.message_id, image.key, 'image', KIND_IMAGE, name='image.jpg', max_bytes=budget, cache_key=key)
            if not file or file.size > budget:
                raise ValueError('图片超过单图大小限制' if file else '有图片未能下载，不能推断其内容')
            return file

    async def _resolve(self, source, direction, limit, sender, images, can_read, context):
        async for image in self._lookup(source, direction, limit, sender, images, can_read):
            if not can_read():
                return
            try:
                file = await self._download(image)
            except ValueError as exc:
                context['error'] = str(exc)
                continue
            context['messages'].append(dict(
                message_id=image.message_id, user_id=image.user_id, create_time=str(image.created),
                files=[file.to_dict()]))
        if not context['messages'] and direction != 'after':
            context.setdefault('error', '引用消息中没有可读取的图片' if direction == 'reply' else '未找到历史图片')

    async def read(self, source_id, direction, limit, sender, can_read):
        context = dict(messages=[], direction=direction)
        wait = None
        try:
            if self._closed or not self.enabled:
                raise ValueError('群聊读图已关闭')
            if not can_read():
                raise ValueError('当前账号无 Read 权限、渠道已停止或模型未开启图片输入')
            source = self._sources.get(source_id)
            if not source or not _created_ms(source):
                raise ValueError('缺少本次 @ 消息的上下文，请重新 @ 机器人')
            if direction not in ('before', 'reply', 'after'):
                raise ValueError('direction 应为 before、reply 或 after')
            if type(limit) is not int or limit < 0:
                raise ValueError('limit 应为非负整数，0 表示全部图片')
            context['limit'] = limit
            if not source['verified']:
                mentions = await self._adapter._verify_mention(source)
                if not any(m['is_self'] for m in mentions):
                    raise ValueError('无法核验当前消息 @ 了本机器人')
                source['verified'] = True
            images = []
            if direction == 'after':
                wait = _Wait(source, limit, sender)
                self._waits.add(wait)
                for (chat, _, _), image in sorted(self._recent.items(), key=lambda item: item[1].created):
                    if chat == source['chat_id']:
                        wait.add(image)
                if not wait.ready.is_set():
                    try:
                        remaining = max(0, source['deadline'] - asyncio.get_running_loop().time())
                        await asyncio.wait_for(wait.ready.wait(), remaining)
                    except asyncio.TimeoutError:
                        pass
                images = list(wait.photos.values())
                if not images:
                    context['error'] = '等待补图超时，未收到图片'
                elif limit and len(images) < limit:
                    context['error'] = f'等待补图超时，已收到 {len(images)}/{limit} 张'
            await asyncio.wait_for(
                self._resolve(source, direction, limit, sender, images, can_read, context), _IMAGE_IO_TIMEOUT)
        except (asyncio.TimeoutError, ValueError) as exc:
            context['error'] = str(exc) if isinstance(exc, ValueError) else '图片读取超时'
        except Exception as exc:
            context['error'] = '群聊图片读取失败'
            print(f'[feishu] image lookup failed: {type(exc).__name__}')
        finally:
            self._waits.discard(wait)
        if not can_read():
            context = dict(messages=[], error='读取期间权限、视觉输入或渠道状态发生变化')
        context['messages'].reverse()
        return context


async def read_feishu_images(
    source_message_id: Annotated[str, 'message_id of the triggering Feishu group @ event'],
    direction: Annotated[str, 'before = earlier images, reply = quoted image, after = images sent after the @'] = 'before',
    limit: Annotated[int, 'Number of images. 0 reads all matching images'] = 1,
    sender_id: Annotated[str, 'Optional sender user_id. Empty includes all group members'] = '',
) -> list[dict] | str:
    """Fetch images requested by a Feishu group @ command. Choose direction, count and sender from the request.

    For after, wait up to 30 seconds from the @, including images received while thinking.
    Returns local paths. Use Read to view the images before analysis.
    """
    from channel import acl
    from channel.manager import manager

    manager.sync_from_canvas()
    matches = manager._reply_contexts_for_message(source_message_id)
    if len(matches) != 1:
        return 'Error: unknown, expired or ambiguous source_message_id'
    channel, ctx = next(iter(matches.items()))
    adapter = manager._adapters.get(channel)
    if (not adapter or adapter.platform != 'feishu' or ctx.get('chat_type') != 'group'
            or ctx.get('sender_type') != 'user'):
        return 'Error: a human Feishu group @ event is required'

    def can_read():
        return (manager._adapters.get(channel) is adapter and channel in manager.active_input_channels
                and not adapter._images._closed and adapter._images.enabled
                and config.main.get('event', {}).get('llm', {}).get('vision_input')
                and acl.check_permission('feishu', ctx['user_id'], 'operator')[0])

    context = await adapter._images.read(source_message_id, direction, limit, sender_id, can_read)
    # 复用 Read 的内容块格式，活动流和共享历史不保留图片上下文。
    return [{'type': 'text', 'text': json.dumps(context, ensure_ascii=False)}]
