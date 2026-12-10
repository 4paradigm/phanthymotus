"""WeCom API-mode transport; admission, history and routing belong to ChannelManager."""

import asyncio
import base64
import hashlib
import logging
import re
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from weakref import WeakValueDictionary

import aiohttp
from yarl import URL

from channel.adapter import KIND_IMAGE, ChannelAdapter, InboundMessage, PartialSendError

SUBSCRIBE_TIMEOUT = 15
REPLY_ACK_TIMEOUT = 10
DISCONNECT_TIMEOUT = 6
REQ_ID_MAX = 512
REPLY_WINDOW = 24 * 60 * 60
TEXT_MAX_BYTES = 20480
IMAGE_MAX_BYTES = 10 * 1024 * 1024
IMAGE_MAX_ITEMS = 10
IMAGE_UPLOAD_CHUNK_BYTES = 512 * 1024
IMAGE_DOWNLOAD_TIMEOUT = 10
WECOM_IMAGE_HOST = 'ww-aibot-img-1258476243.cos.ap-guangzhou.myqcloud.com'


def _object(value):
    return value if isinstance(value, dict) else {}


def _frame_req_id(frame):
    return str(_object(frame.get('headers')).get('req_id') or '')


def _sdk_error_detail(error):
    text = str(error)
    match = re.match(r'^Reply ack error: errcode=(-?\d{1,10})(?:,|$)', text)
    if text.startswith('Authentication failed:'):
        match = re.search(r'\(code: (-?\d{1,10})\)$', text)
    return f'errcode={match[1]}' if match else f'error_type={type(error).__name__}'


class WecomError(RuntimeError):
    pass


@dataclass
class _ReplyContext:
    req_id: str
    received_at: float


def _text_chunks(text):
    encoded = text.encode('utf-8')
    start = 0
    while start < len(encoded):
        end = min(start + TEXT_MAX_BYTES, len(encoded))
        while end < len(encoded) and encoded[end] & 0xC0 == 0x80:
            end -= 1
        yield encoded[start:end].decode('utf-8')
        start = end


def _image_type(data):
    if not data or len(data) > IMAGE_MAX_BYTES:
        raise WecomError('WeCom image is empty or exceeds the 10 MiB limit.')
    if data.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg', '.jpg'
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png', '.png'
    raise WecomError('WeCom images must be JPEG or PNG.')


def _decrypt_image(data, aeskey):
    from aibot import decrypt_file
    try:
        encoded = aeskey.encode('ascii')
        key = base64.b64decode(encoded + b'=' * (-len(encoded) % 4), validate=True)
    except (AttributeError, UnicodeEncodeError, ValueError):
        raise WecomError('Invalid WeCom image decryption key.') from None
    # SDK 1.0.2 zero-pads truncated ciphertext; reject it before decryption.
    if len(key) != 32 or not data or len(data) % 16:
        raise WecomError('Invalid WeCom image key or encrypted data.')
    try:
        return decrypt_file(data, aeskey)
    except (ValueError, RuntimeError):
        raise WecomError('WeCom image decryption failed.') from None


class WecomAdapter(ChannelAdapter):
    SINGLE_SESSION = True
    SUPPORTED_FILE_KINDS = (KIND_IMAGE,)

    def __init__(self, channel_id, platform, config, on_message):
        super().__init__(channel_id, platform, config, on_message)
        self._client = self._session = None
        self._ready = asyncio.Event()
        self._taken_over = False
        self._last_error = ''
        self._counts = Counter()
        self._sdk_logger = logging.getLogger('channel.wecom.sdk')
        self._sdk_logger.disabled = True  # Same logging suppression pattern as QQ; SDK logs raw frames.
        self._message_tasks = set()
        self._reply_locks = WeakValueDictionary()
        self._msgid_to_req = OrderedDict()
        self._inbound_reply_contexts = {}

    def _sample(self, event, detail=''):
        self._counts[event] += 1
        count = self._counts[event]
        if count == 1 or count % 100 == 0:
            print(f'[wecom] {event}: count={count} {detail}')

    def _connection_state(self, connected, error=None):
        self._running = connected
        if error is not None:
            self._last_error = error
        self._ready.set()

    def _create_client(self, bot_id, secret):
        from aibot import WSClient, WSClientOptions
        return WSClient(WSClientOptions(bot_id=bot_id, secret=secret,
                        max_reconnect_attempts=0, logger=self._sdk_logger))

    async def start(self):
        bot_id = str(self.config.get('bot_id') or '').strip()
        secret = str(self.config.get('secret') or '').strip()
        if not bot_id or not secret:
            raise WecomError('WeCom bot_id and secret are required in Settings → Channels.')
        if self._client is not None:
            await self.stop()
        self._taken_over = False
        self._connection_state(False, '')
        self._ready.clear()
        client = self._client = self._create_client(bot_id, secret)

        def current(callback):
            def handle(*args):
                if self._client is client:
                    callback(*args)
            return handle

        for event, callback in [('authenticated', self._on_authenticated),
                                ('disconnected', self._on_disconnected), ('error', self._on_sdk_error),
                                ('message', self._handle_message_event), ('event', self._handle_event)]:
            client.on(event, current(callback))

        async def authenticate():
            await client.connect()
            await self._ready.wait()
            if self.status() != 'connected':
                raise WecomError(self._last_error or 'WeCom authentication failed.')

        try:
            self._session = aiohttp.ClientSession(trust_env=True)
            await asyncio.wait_for(authenticate(), SUBSCRIBE_TIMEOUT)
        except (Exception, asyncio.CancelledError) as error:
            await self.stop()
            if isinstance(error, (WecomError, asyncio.CancelledError)):
                raise
            detail = ('subscription timed out; check wss://openws.work.weixin.qq.com:443 and API mode'
                      if isinstance(error, TimeoutError) else f'SDK startup failed ({_sdk_error_detail(error)})')
            raise WecomError(f'WeCom {detail}.') from None
        print(f'[wecom] adapter started: {self.channel_id}')

    def _on_authenticated(self):
        if not (self._taken_over or (self._ready.is_set() and not self._running)):
            self._connection_state(True, '')

    def _on_sdk_error(self, error):
        if not (self._taken_over or (self._ready.is_set() and not self._running)):
            self._connection_state(False, f'WeCom SDK connection failed ({_sdk_error_detail(error)}).')
            print(f'[wecom] {self._last_error}')

    def _on_disconnected(self, reason):
        if not self._taken_over:
            self._connection_state(False, 'WeCom SDK connection closed.')

    async def _close_client(self):
        self._connection_state(False)
        client, self._client = self._client, None
        if client is not None:
            client.disconnect()
            deadline = asyncio.get_running_loop().time() + DISCONNECT_TIMEOUT
            while client.is_connected:
                if asyncio.get_running_loop().time() >= deadline:
                    raise WecomError('WeCom SDK disconnect timed out.')
                await asyncio.sleep(0.05)

    async def stop(self):
        try:
            await self._close_client()
        finally:
            tasks = [t for t in self._message_tasks if t is not asyncio.current_task() and not t.done()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._message_tasks.clear()
            if self._session is not None:
                await self._session.close()
                self._session = None
            self._msgid_to_req.clear()
            self._inbound_reply_contexts.clear()

    def _handle_message_event(self, frame):
        if not self._running:
            return
        body = frame.get('body')
        if not isinstance(body, dict):
            return
        chat = body.get('chattype') if body.get('chattype') in ('single', 'group') else 'other'
        kind = body.get('msgtype') if body.get('msgtype') in ('text', 'image', 'mixed', 'voice') else 'other'
        self._sample(f'received callback chat_type={chat} msg_type={kind}')
        task = asyncio.create_task(self._process_message(frame, body))
        self._message_tasks.add(task)
        task.add_done_callback(self._message_done)

    def _message_done(self, task):
        self._message_tasks.discard(task)
        if not task.cancelled() and (error := task.exception()):
            self._sample('process message failed', f'error_type={type(error).__name__}')

    def _handle_event(self, frame):
        event = _object(_object(frame.get('body')).get('event'))
        if event.get('eventtype') == 'disconnected_event' and not self._taken_over:
            self._taken_over = True
            self._connection_state(False, 'Connection taken over by another process; automatic reconnect disabled.')
            print(f'[wecom] {self.channel_id}: {self._last_error} Stop the other process, then Restart.')
            if self._client is not None:
                self._client.disconnect()

    def _extract_inbound(self, body):
        user = str(_object(body.get('from')).get('userid') or '')
        chat_type = 'group' if body.get('chattype') == 'group' else 'p2p'
        kind = body.get('msgtype')
        items = _object(body.get('mixed')).get('msg_item') if kind == 'mixed' else [body]
        texts, images = [], []
        for item in items if isinstance(items, list) else []:
            item = _object(item)
            item_type = item.get('msgtype')
            if item_type == 'text' or (kind == 'voice' and item_type == 'voice'):
                texts.append(str(_object(item.get(item_type)).get('content') or ''))
            elif item_type == 'image':
                images.append(item.get('image') or {})
        return dict(message_id=str(body.get('msgid') or ''), user_id=user,
                    chat_id=str(body.get('chatid') or (user if chat_type == 'p2p' else '')),
                    chat_type=chat_type, images=images,
                    text=''.join(texts) or ('[图片]' if images else '[收到不支持的非文本消息]'))

    async def _download_image(self, image):
        from channel import store
        image = _object(image)
        url, aeskey = image.get('url'), image.get('aeskey')
        if not isinstance(url, str) or not url or (aeskey is not None and not isinstance(aeskey, str)):
            raise WecomError('Invalid WeCom image metadata.')
        if self._session is None or self._session.closed:
            raise WecomError('WeCom image download session is unavailable.')
        try:
            parsed = URL(url, encoded=True)
            if (any(ord(ch) < 32 or ord(ch) == 127 for ch in url)
                    or parsed.scheme != 'https' or parsed.raw_host != WECOM_IMAGE_HOST
                    or parsed.port != 443 or parsed.user is not None or parsed.password is not None):
                raise ValueError('unapproved URL')
        except ValueError:
            raise WecomError('WeCom image download requires an approved HTTPS URL.') from None
        try:
            async with self._session.get(parsed, timeout=aiohttp.ClientTimeout(total=IMAGE_DOWNLOAD_TIMEOUT),
                                         allow_redirects=False, auto_decompress=False) as response:
                if response.status in (301, 302, 303, 307, 308):
                    raise WecomError('WeCom image redirects are not allowed.')
                if response.status != 200:
                    raise WecomError(f'WeCom image download failed (HTTP {response.status}).')
                encrypted = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    encrypted.extend(chunk)
                    if len(encrypted) > IMAGE_MAX_BYTES + 32:
                        raise WecomError('WeCom image exceeds the 10 MiB limit.')
        except (asyncio.TimeoutError, aiohttp.ClientError) as error:
            raise WecomError('WeCom image download failed or timed out.') from error
        data = _decrypt_image(bytes(encrypted), aeskey) if aeskey else bytes(encrypted)
        mime, extension = _image_type(data)
        return store.save_bytes(self.channel_id, data, kind=KIND_IMAGE,
                                name=f'image{extension}', mime=mime, fallback_ext=extension)

    async def _prepare_images(self, msg, images):
        failures = max(0, len(images) - IMAGE_MAX_ITEMS)
        for image in images[:IMAGE_MAX_ITEMS]:
            try:
                msg.attachments.append(await self._download_image(image))
            except Exception as error:
                failures += 1
                # External exceptions may contain signed URLs/keys; only our fixed messages are safe.
                reason = str(error) if isinstance(error, WecomError) else f'error_type={type(error).__name__}'
                self._sample('image download failed', f'reason={reason}')
        if failures:
            msg.text += f' [图片处理失败或超限：{failures} 张]'

    async def _process_message(self, frame, body):
        parsed = self._extract_inbound(body)
        req_id, msg_id = _frame_req_id(frame), parsed['message_id']
        if not all((req_id, msg_id, parsed['user_id'], parsed['chat_id'])):
            self._sample('invalid message dropped', 'missing message, request, user or chat ID')
            return
        if self._is_duplicate(msg_id):
            return
        text = parsed['text']
        bot_name = str(self.config.get('bot_name') or '').strip()
        if parsed['chat_type'] == 'group' and bot_name:
            # Group callbacks are platform-filtered @bot interactions; only strip a known name.
            prefix, stripped = '@' + bot_name, text.lstrip()
            if (stripped.startswith(prefix)
                    and (len(stripped) == len(prefix) or stripped[len(prefix)].isspace())):
                text = stripped[len(prefix):].lstrip()
        msg = InboundMessage(platform=self.platform, channel_id=self.channel_id,
                             user_id=parsed['user_id'], display_name=parsed['user_id'],
                             chat_id=parsed['chat_id'], chat_type=parsed['chat_type'],
                             text=text, message_id=msg_id)
        context = _ReplyContext(req_id, time.time())
        self._inbound_reply_contexts[msg_id] = context
        try:
            if parsed['images']:
                async def prepare_attachments():
                    await self._prepare_images(msg, parsed['images'])
                msg.prepare_attachments = prepare_attachments
            if (await self._on_message(msg)) is True:
                self._msgid_to_req[msg_id] = context
                while len(self._msgid_to_req) > REQ_ID_MAX:
                    self._msgid_to_req.popitem(last=False)
        finally:
            self._inbound_reply_contexts.pop(msg_id, None)

    def _lookup_reply_context(self, source_id):
        source_id = str(source_id or '')
        context = self._inbound_reply_contexts.get(source_id) or self._msgid_to_req.get(source_id)
        if context is None:
            raise WecomError('No reply context for this message. The user must send a new message first.')
        if time.time() - context.received_at > REPLY_WINDOW:
            raise WecomError('Reply window expired (24h). Use a current source_message_id.')
        return context

    async def send_message(self, msg):
        if self.status() != 'connected':
            raise WecomError('Cannot send: WeCom adapter is not connected. Restart it in Settings → Channels.')
        if any(att.kind != KIND_IMAGE for att in msg.files):
            raise WecomError('WeCom currently supports image attachments only.')
        count = len(msg.files) + (msg.image_bytes is not None)
        if count > IMAGE_MAX_ITEMS:
            raise WecomError('WeCom supports at most 10 images in one reply.')
        if not (msg.text or count or msg.image_caption):
            return
        context = self._lookup_reply_context(msg.reply_to_message_id)

        def read_image(path):
            with open(path, 'rb') as source:
                return source.read(IMAGE_MAX_BYTES + 1)

        images = [await asyncio.to_thread(read_image, att.path) for att in msg.files]
        if msg.image_bytes is not None:
            images.append(msg.image_bytes)
        for data in images:
            _image_type(data)
        content = '\n'.join(p for p in [msg.text, *[a.caption for a in msg.files], msg.image_caption] if p)
        texts = list(_text_chunks(content))
        parts = [('text' if len(texts) == 1 else f'text part {i}/{len(texts)}', text)
                 for i, text in enumerate(texts, 1)]
        parts.extend((f'image {i}', data) for i, data in enumerate(images, 1))
        sent, failures = [], []
        for index, (label, payload) in enumerate(parts):
            try:
                if isinstance(payload, str):
                    await self._send_reply(context, payload)
                else:
                    media_id = await self._upload_reply_image(payload, _image_type(payload)[1])
                    await self._send_body(context.req_id, {'msgtype': 'image', 'image': {'media_id': media_id}})
                sent.append(label)
            except WecomError as error:
                failures.append(f'{label}: {error}')
                if isinstance(payload, str) or self.status() != 'connected':
                    failures.extend(f'{label}: not sent' for label, _ in parts[index + 1:])
                    break
        if failures:
            raise PartialSendError(sent, failures) if sent else WecomError('; '.join(failures))

    async def _send_reply(self, context, text):
        from aibot import generate_req_id
        await self._send_request(context.req_id, lambda client: client.reply_stream(
            {'headers': {'req_id': context.req_id}}, stream_id=generate_req_id('stream'), content=text, finish=True))

    async def _send_body(self, req_id, body, cmd=None):
        return await self._send_request(req_id, lambda client: client.reply(
            {'headers': {'req_id': req_id}}, body, cmd=cmd))

    async def _upload_reply_image(self, data, extension):
        from aibot import generate_req_id

        async def command(name, body):
            result = await self._send_body(generate_req_id(name), body, cmd=name)
            return _object(result.get('body'))

        chunks = (len(data) + IMAGE_UPLOAD_CHUNK_BYTES - 1) // IMAGE_UPLOAD_CHUNK_BYTES
        result = await command('aibot_upload_media_init', {
            'type': 'image', 'filename': f'image{extension}', 'total_size': len(data),
            'total_chunks': chunks, 'md5': hashlib.md5(data, usedforsecurity=False).hexdigest(),
        })
        upload_id = result.get('upload_id')
        if not isinstance(upload_id, str) or not upload_id:
            raise WecomError('WeCom image upload did not return an upload ID.')
        for index in range(chunks):
            chunk = data[index * IMAGE_UPLOAD_CHUNK_BYTES:(index + 1) * IMAGE_UPLOAD_CHUNK_BYTES]
            await command('aibot_upload_media_chunk', {
                'upload_id': upload_id, 'chunk_index': index, 'base64_data': base64.b64encode(chunk).decode('ascii'),
            })
        result = await command('aibot_upload_media_finish', {'upload_id': upload_id})
        media_id = result.get('media_id')
        if not isinstance(media_id, str) or not media_id:
            raise WecomError('WeCom image upload did not return a media ID.')
        return media_id

    async def _close_after_failed_send(self):
        """Drain bounded cleanup even under repeated caller cancellation."""
        self._connection_state(False)
        closing = asyncio.create_task(self._close_client())
        cancelled = False
        while True:
            try:
                await asyncio.shield(closing)
                break
            except asyncio.CancelledError:
                if closing.cancelled():
                    raise
                cancelled = True
            except Exception as error:
                print(f'[wecom] connection cleanup failed: error_type={type(error).__name__}')
                break
        if cancelled:
            raise asyncio.CancelledError

    async def _send_request(self, req_id, send):
        client = self._client
        lock = self._reply_locks.setdefault(req_id, asyncio.Lock())
        # Each waiter holds a strong reference; the weak registry expires after the last call.
        async with lock:
            if self._client is not client or self.status() != 'connected':
                raise WecomError('Cannot send: WeCom adapter is not connected.')
            try:
                ack = await asyncio.wait_for(send(client), REPLY_ACK_TIMEOUT)
            except (TimeoutError, asyncio.CancelledError) as error:
                cancelled = isinstance(error, asyncio.CancelledError)
                if not cancelled or self._client is client:
                    reason = 'cancelled before its ACK' if cancelled else 'ACK timed out'
                    self._last_error = f'WeCom reply {reason}; delivery is unknown.'
                    await self._close_after_failed_send()
                if cancelled:
                    raise
                raise WecomError(self._last_error + ' Check the chat before retrying.') from None
            except Exception as error:
                if self._client is not client or not self._running:
                    raise WecomError('WeCom connection closed before the reply ACK.') from None
                raise WecomError(f'WeCom reply rejected ({_sdk_error_detail(error)}).') from None
            if not isinstance(ack, dict) or ack.get('errcode') != 0 or _frame_req_id(ack) != req_id:
                raise WecomError('WeCom reply returned an invalid or rejected ACK.')
            return ack

    def should_auto_reconnect(self):
        return not self._taken_over

    async def health_check(self):
        ok = self.status() == 'connected'
        return ok, '' if ok else self._last_error or 'WeCom SDK is not authenticated/connected.'

    def status(self):
        return ('connected' if self._running and not self._taken_over
                and self._client is not None and self._client.is_connected else 'disconnected')
