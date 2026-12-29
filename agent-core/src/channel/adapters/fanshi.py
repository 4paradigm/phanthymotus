"""Fanshi+ group transport for the native Channel request/reply pipeline."""

import asyncio
import base64
import hmac
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import aiohttp
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import PlainTextResponse

from channel.adapter import (
    KIND_IMAGE, ChannelAdapter, ChannelConfigError, InboundMessage, PartialSendError,
)
from channel.media import limit_for


MAX_CALLBACK_BYTES = 256 * 1024
MAX_IMAGE_BYTES = limit_for('fanshi', KIND_IMAGE)
MAX_IMAGE_ITEMS = 10
_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}')
_PATH_KEY = re.compile(r'[A-Za-z0-9_-]{32,128}')
_GROUP_ID = re.compile(r'[0-9]{1,20}')
# Numeric webhook destinations must be exact even through IEEE 754 JSON parsers.
_MAX_GROUP_ID = (1 << 53) - 1


class FanshiEventError(ValueError):
    """Invalid Fanshi+ message envelope; safe to report as HTTP 400."""


def _decode_base64(value: bytes) -> bytes:
    return base64.b64decode(value + b'=' * (-len(value) % 4), altchars=b'-_', validate=True)


def _normalize_config(channel_id: str, config: dict) -> dict:
    """Validate before persisting channel configuration, without echoing credentials."""
    account = config.get('robot_account')
    key = config.get('callback_key')
    aes = config.get('encoding_aes_key')
    group = str(config.get('group_id', ''))
    webhook = config.get('webhook_url')

    if not _ID.fullmatch(channel_id) or not isinstance(account, str) or not _ID.fullmatch(account):
        raise ValueError('范式+ 渠道 ID 和机器人账号须为 1–64 位字母、数字、点、下划线或连字符。')
    if not _GROUP_ID.fullmatch(group) or not 1 <= int(group) <= _MAX_GROUP_ID:
        raise ValueError(f'范式+ 群 ID 必须为 1～{_MAX_GROUP_ID} 范围内的整数。')
    if not isinstance(key, str) or not _PATH_KEY.fullmatch(key):
        raise ValueError('范式+ 回调密钥须为 32–128 位字母、数字、下划线或连字符。')
    try:
        if not isinstance(aes, str) or not 1 <= len(aes) <= 44:
            raise ValueError()
        if len(_decode_base64(aes.encode('ascii'))) not in (16, 24, 32):
            raise ValueError()
    except (ValueError, UnicodeError):
        raise ValueError('范式+ EncodingAESKey 必须是有效的 Base64 AES 密钥。') from None
    try:
        if not isinstance(webhook, str) or any(c.isspace() or c == '\\' or ord(c) < 32 for c in webhook):
            raise ValueError()
        url = urlsplit(webhook)
        host = url.hostname or ''
        if (url.scheme != 'https' or not (host == 'qingzhouim.com' or host.endswith('.qingzhouim.com'))
                or url.username is not None or url.password is not None or url.fragment
                or url.port not in (None, 443)):
            raise ValueError()
    except ValueError:
        raise ValueError('范式+ Webhook 必须是 qingzhouim.com 的 HTTPS 地址。') from None
    return {
        'robot_account': account, 'group_id': str(int(group)), 'callback_key': key,
        'encoding_aes_key': aes, 'webhook_url': webhook,
    }


def echo_value(params: str) -> str | None:
    values = parse_qs(params, keep_blank_values=True, max_num_fields=32,
                      errors='strict').get('echostr')
    if values is None:
        return None
    if len(values) != 1 or not 1 <= len(values[0]) <= 2048:
        raise ValueError('Invalid echostr')
    return values[0]


def _decode_event(body: bytes, key: bytes) -> dict:
    # Wire format is the same AES/ECB + PKCS#7 used by the Office receiver.
    ciphertext = _decode_base64(body.strip())
    decryptor = Cipher(algorithms.AES(key), modes.ECB()).decryptor()
    padded = decryptor.update(ciphertext) + decryptor.finalize()
    unpadder = padding.PKCS7(128).unpadder()
    event = json.loads((unpadder.update(padded) + unpadder.finalize()).decode('utf-8'))
    if not isinstance(event, dict):
        raise ValueError('Invalid Fanshi+ event')
    return event


def _image_content(raw: bytes) -> str:
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f'范式+ 图片大小须为 1–{MAX_IMAGE_BYTES} 字节。')
    if not raw.startswith((b'\x89PNG\r\n\x1a\n', b'\xff\xd8\xff')):
        raise ValueError('范式+ 图片须为 PNG 或 JPEG。')
    return base64.b64encode(raw).decode('ascii')


def _read_image(path: str) -> str:
    try:
        with Path(path).open('rb') as file:
            return _image_content(file.read(MAX_IMAGE_BYTES + 1))
    except OSError:
        raise ValueError('无法读取范式+ 回复图片。') from None


class FanshiAdapter(ChannelAdapter):
    SUPPORTED_FILE_KINDS = (KIND_IMAGE,)
    DISPLAY_NAME = '范式+'
    STATUS_CONFIG_FIELDS = {'group_id': '群 ID', 'robot_account': '机器人'}

    @classmethod
    def normalize_config(cls, channel_id: str, config: dict) -> dict:
        try:
            return _normalize_config(channel_id, config)
        except ValueError as exc:
            raise ChannelConfigError(str(exc)) from None

    def attachment_error(self, attachment) -> str:
        error = super().attachment_error(attachment)
        if error:
            return error
        if attachment.mime not in ('image/png', 'image/jpeg'):
            return '范式+ 回复图片仅支持 PNG 或 JPEG；请先转换格式。'
        return ''

    @classmethod
    def public_config(cls, config: dict) -> dict:
        return {field: config.get(field, '') for field in cls.STATUS_CONFIG_FIELDS}

    async def health_check(self) -> tuple[bool, str]:
        # A webhook adapter can verify only its local listener here. External
        # platform reachability requires a real callback, so "connected" means
        # "listening" rather than end-to-end webhook connectivity.
        if not self._running:
            return False, 'webhook listener not running'
        return True, ('' if self._inbound_verified else
                      'webhook listener; inbound reachability unverified')

    def status(self) -> str:
        # Listening is operational, but is not proof of platform reachability.
        # Keep this distinction visible without triggering watchdog reconnects.
        if not self._running:
            return 'disconnected'
        return 'connected' if self._inbound_verified else 'degraded'

    def __init__(self, channel_id, platform, config, on_message):
        super().__init__(channel_id, platform, config, on_message)
        self._session = None
        self._aes_key = b''
        self._drop_counts = Counter()
        self._inbound_verified = False

    def _sample_drop(self, reason: str):
        self._drop_counts[reason] += 1
        count = self._drop_counts[reason]
        if count == 1 or count % 100 == 0:
            print(f'[fanshi] {reason} discarded: channel={self.channel_id} count={count}')

    async def start(self):
        self.config = self.normalize_config(self.channel_id, self.config)
        self._inbound_verified = False
        self._aes_key = _decode_base64(self.config['encoding_aes_key'].encode('ascii'))
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15), trust_env=True)
        self._running = True

    async def stop(self):
        self._running = False
        session, self._session = self._session, None
        if session is not None:
            await session.close()

    def matches_callback(self, account: str, key: str) -> bool:
        return (self.is_running and account == self.config['robot_account']
                and bool(_PATH_KEY.fullmatch(key))
                and hmac.compare_digest(key, self.config['callback_key']))

    async def handle_callback(self, request: Request, path: str) -> PlainTextResponse:
        def reply(status, content=''):
            return PlainTextResponse(content, status_code=status,
                                     headers={'Cache-Control': 'no-store'})

        credentials = path.split('/')
        if len(credentials) != 2 or not self.matches_callback(*credentials):
            return reply(404)

        async def read_body():
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_CALLBACK_BYTES:
                    raise HTTPException(413)
                body.extend(chunk)
            return bytes(body)

        try:
            echo = echo_value(request.url.query)
            if echo is not None:
                return reply(200, echo)
            if request.method != 'POST':
                return reply(400)
            size = request.headers.get('content-length')
            if size is not None:
                if len(size) > 12 or not size.isdecimal():
                    return reply(400)
                if int(size) > MAX_CALLBACK_BYTES:
                    return reply(413)
            body = await asyncio.wait_for(read_body(), timeout=5)
            # Restart/stop can run while a slow client is streaming its body.
            if not self.is_running:
                return reply(404)
            if request.headers.get('content-type', '').split(';', 1)[0].strip().lower() == (
                    'application/x-www-form-urlencoded'):
                echo = echo_value(body.decode('ascii'))
                return reply(200, echo) if echo is not None else reply(400)
            event = self.decode_callback(body)
        except HTTPException as exc:
            return reply(exc.status_code)
        except (ValueError, RecursionError, asyncio.TimeoutError, ClientDisconnect):
            return reply(400)
        try:
            admitted = await self.accept_event(event)
        except FanshiEventError:
            return reply(400)
        # Verify this channel only after a message was admitted by Agent Core.
        if admitted:
            self._inbound_verified = True
        return reply(200, 'ok')

    async def accept_event(self, event: dict) -> bool:
        if event.get('eventtype') != 'MESSAGE_RECEIVE':
            self._sample_drop('unhandled event')
            return False
        if str(event.get('groupid')) != self.config['group_id']:
            self._sample_drop('wrong group')
            return False
        message = event.get('message')
        if not isinstance(message, dict):
            raise FanshiEventError('Missing Fanshi+ message')
        header, body = message.get('header'), message.get('body')
        if not isinstance(header, dict) or not isinstance(body, list):
            raise FanshiEventError('Invalid Fanshi+ message')
        if header.get('totype') != 'GROUP' or str(header.get('toid')) != self.config['group_id']:
            self._sample_drop('wrong destination')
            return False
        sender, message_id = header.get('fromuserid'), header.get('messageid')
        if (not isinstance(sender, str) or not 1 <= len(sender) <= 128
                or type(message_id) not in (int, str) or not 1 <= len(str(message_id)) <= 128):
            raise FanshiEventError('Missing Fanshi+ message identity')
        text = ''.join(item['content'] for item in body if isinstance(item, dict)
                       and item.get('type') == 'TEXT' and isinstance(item.get('content'), str))[:8192]
        if sender == self.config['robot_account']:
            self._sample_drop('own message')
            return False
        if self._is_duplicate(str(message_id)):
            return False
        if not text.strip():
            self._sample_drop('non-text message')
            return False
        sender_type = 'bot' if header.get('fromtype') in ('BOT', 'ROBOT', 'APP') else 'user'
        try:
            admitted = await self._on_message(InboundMessage(
                platform=self.platform, channel_id=self.channel_id, user_id=sender,
                chat_id=self.config['group_id'], display_name=sender, text=text,
                message_id=str(message_id), sender_type=sender_type, chat_type='group',
            ))
        except Exception:
            self._seen_ids.pop(str(message_id), None)
            raise
        return admitted is True

    def decode_callback(self, body: bytes) -> dict:
        return _decode_event(body, self._aes_key)

    async def send_message(self, msg):
        session = self._session
        if not self.is_running or session is None:
            raise RuntimeError('Fanshi+ adapter not running')
        if msg.chat_id != self.config['group_id']:
            raise ValueError('范式+ 回复目标必须是此渠道配置的群。')
        if len(msg.files) + (msg.image_bytes is not None) > MAX_IMAGE_ITEMS:
            raise ValueError('范式+ 单次回复最多支持 10 张图片。')

        # Validate every part before the first POST: a later invalid image must
        # never leave a text-only partial delivery that a caller might resend.
        parts = []
        text = msg.text or msg.image_caption
        if text.strip():
            parts.append(('文本', {'type': 'TEXT', 'content': text}))
        if msg.image_bytes is not None:
            parts.append(('图片', {'type': 'IMAGE', 'content': _image_content(msg.image_bytes)}))
        for attachment in msg.files:
            if attachment.kind != KIND_IMAGE:
                raise ValueError('范式+ 回复仅支持 PNG 或 JPEG 附件。')
            image = await asyncio.to_thread(_read_image, attachment.path)
            parts.append((attachment.name or '图片', {'type': 'IMAGE', 'content': image}))
        if not parts:
            raise ValueError('范式+ 回复须包含文字或图片。')

        sent = []
        for label, part in parts:
            # Preserve the Office numeric toid format; configuration validation
            # keeps the destination in the interoperable safe-integer range.
            payload = {'message': {'header': {'toid': [int(msg.chat_id)]}, 'body': [part]}}
            try:
                await self._post(session, payload)
            except RuntimeError as exc:
                if sent:
                    raise PartialSendError(sent, [f'{label}: {exc}']) from None
                raise
            sent.append(label)

    async def _post(self, session, payload):
        try:
            async with session.post(self.config['webhook_url'], json=payload, allow_redirects=False) as response:
                if response.status == 408 or response.status >= 500:
                    raise RuntimeError('范式+ 投递结果不确定，请先核对群聊。')
                if not 200 <= response.status < 300:
                    raise RuntimeError(f'范式+ Webhook 返回 HTTP {response.status}。')
                body = bytearray()
                async for chunk in response.content.iter_chunked(8192):
                    body.extend(chunk)
                    if len(body) > 65_536:
                        raise ValueError('Oversized response')
                result = json.loads(body)
                if not isinstance(result, dict):
                    raise ValueError('Invalid response')
                codes = [result[k] for k in ('errcode', 'errorcode') if k in result]
                detail = result.get('data')
                if (not codes or any(type(code) is not int for code in codes) or len(set(codes)) != 1
                        or (detail is not None and not isinstance(detail, dict))):
                    raise ValueError('Invalid response')
                if codes[0] != 0 or (detail or {}).get('fail'):
                    raise RuntimeError(f'范式+ 群投递失败，平台状态码 {codes[0]}。')
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            # Transport exceptions may include the credential-bearing Webhook address.
            raise RuntimeError('范式+ 投递结果不确定，请先核对群聊。') from None
