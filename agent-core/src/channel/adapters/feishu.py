"""
channel/adapters/feishu.py — Feishu (Lark) adapter。

**接收**用 lark-oapi SDK 的 WebSocket 长连接（出网连接，无需公网 IP / webhook），
**所有 REST 调用**（发消息、上传/下载资源、健康探测）走 aiohttp，
并遵循标准的 HTTP(S) 代理环境变量。这些调用不经过 SDK 的同步客户端，
便于统一处理错误码，也无需为每个调用开线程池。

Requires: pip install lark-oapi
Config: {app_id, app_secret, domain?, bot_to_bot_enabled?, context_message_limit?,
         read_context_images?}

Required Feishu permissions:
- im:message                — 接收消息
- im:message:send_as_bot    — 以机器人身份发消息（只发文本时够了）
- im:message.group_at_msg.include_bot:readonly
                            — 接收群内其他机器人明确 @ 当前机器人（Bot @ Bot 时必需）
- im:message:readonly       — 下载消息中的图片与文件
- im:message.group_msg      — 查询群聊历史图片和接收 @ 后单独发送的图片
- im:resource               — 上传图片与文件（发送附件必需；仅上传也可用
                              im:resource:upload。缺它时文本能发出去、附件一律 99991672）
- im:chat:readonly          — 列出会话（可选）

Event subscription:
- Event: im.message.receive_v1
- Mode: 长连接 (WebSocket long connection)
"""

import asyncio
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from functools import partial
from typing import Callable
from weakref import WeakValueDictionary

import aiohttp

from channel.adapter import (
    Attachment, ChannelAdapter, InboundMessage, OnMessageCallback, OutboundMessage,
    PartialSendError, KIND_AUDIO, KIND_FILE, KIND_IMAGE, KIND_VIDEO, context_image_settings,
)
from channel.media import limit_for

# Common Feishu error codes and actionable messages
_FEISHU_ERROR_HINTS = {
    10003: 'Invalid app_id. Check your Feishu app credentials in Channel settings.',
    10014: 'Invalid app_secret. Check your Feishu app credentials in Channel settings.',
    99991663: 'Tenant token invalid. The adapter will attempt to reconnect automatically. If this persists, restart the channel.',
    99991668: 'Tenant token expired. Tokens auto-refresh; if this persists, check app_id/app_secret in Channel settings.',
    99991672: 'Permission denied. Grant the required permission in Feishu Developer Console: https://open.feishu.cn/app/{app_id}/auth',
    230001: 'Bot not in this chat. Add the bot to the chat first, or the user needs to message the bot directly.',
    230002: 'Bot has been removed from chat. Re-add the bot.',
    230006: 'Message send failed: bot not activated. Publish your app version in Feishu Developer Console.',
    230014: 'Message too long. Maximum 4096 characters.',
}

_DEFAULT_DOMAIN = 'https://open.feishu.cn'

# 单条文本上限 4096 字符，留些余量分片
_TEXT_CHUNK = 3500

# 探测结果缓存时长（秒）——status() 可能被前端高频轮询
_PROBE_TTL = 15
_BOT_ID_LOG_INTERVAL = 60

# 只为看图请求等待。查找和下载另计总时限，避免稀疏群聊扫描全部历史。
_IMAGE_WAIT = 8
_EXPLICIT_IMAGE_WAIT = 30
_IMAGE_IO_TIMEOUT = 20
_IMAGE_MAX_PAGES = 5
_IMAGE_TOTAL_BYTES = 20 * 1024 * 1024
_IMAGE_HINT = re.compile(r'图片|图像|照片|相片|截图|图[中里]|[这那上下读看发传附的张幅]图|[这那上下]一?张|识别文字|'
                         r'(?:刚才|上面|下面|对比|比较|发|看)[的这那]?[一二两三四五六七八九十\d]{1,3}张|'
                         r'\b(?:images?|photos?|pictures?|screenshots?|ocr)\b', re.I)
# 拍照、出图指令不需要用户补图。只匹配开头，避免误伤“识别我刚拍的照片”。
_IMAGE_OUTPUT = re.compile(r'^\s*(?:@_user_\d+\s*)*(?:(?:请|麻烦|你|帮我|现在|立即|先)\s*)*'
                           r'(?:给我(?:拍|发|画|截|生成)|拍|画|绘制|生成|截[图屏](?:$|给|发)|发(?:送)?.{0,12}给我|发我)')
_PAST_IMAGE = re.compile(r'刚[才刚发传]|之前|上[面文方张图]|上一张|前[面文张]|已发|发过的|最后一张|'
                         r'\b(?:above|previous|earlier|last)\b', re.I)
_NEXT_IMAGE = re.compile(r'接下来|稍后|等[会下我]|待会|随后|马上发|我会发|我再发|后面|下[面文方张]|'
                         r'下一[张条]|(?<!一)下图(?![片像])|\b(?:below|following|next|will send)\b', re.I)
_DIGITS = str.maketrans('一二两三四五六七八九', '1223456789')


def _image_count(text: str) -> int | None:
    # 排除“第 2 张”这类序号。
    match = re.search(r'(?<![第\d十])(\d?十\d?|\d{1,3})\s*张', text.replace(' ', '').translate(_DIGITS))
    if not match:
        return None
    tens, sep, ones = match[1].partition('十')
    return int(tens or 1) * 10 + int(ones or 0) if sep else int(tens)


@dataclass
class _GroupImage:
    message_id: str
    user_id: str
    created: int
    key: str


@dataclass
class _ImageWait:
    after: int
    until: int
    count: int
    images: list[_GroupImage] = field(default_factory=list)
    ready: asyncio.Future = field(default_factory=asyncio.Future)


_BOT_REQUEST_LABEL = '【机器人协作请求·需要回复】'
_BOT_FINAL_LABEL = '【机器人协作答复·无需回复】'
_BOT_OPEN_ID_RE = re.compile(r'^ou_[A-Za-z0-9_-]+$')

# 上传时的 file_type（飞书只认这几种，其余用 stream）
_FILE_TYPE_BY_EXT = {
    '.opus': 'opus', '.mp4': 'mp4', '.pdf': 'pdf',
    '.doc': 'doc', '.docx': 'doc', '.xls': 'xls', '.xlsx': 'xls',
    '.ppt': 'ppt', '.pptx': 'ppt',
}

# SDK 把事件循环存在模块级变量里，多个飞书 channel 同时启动会互相覆盖
_ws_loop_lock = threading.Lock()


class _SdkLoop:
    """SDK 在收消息时也会访问全局 loop，按当前 WebSocket 线程选取。"""
    def __getattr__(self, name):
        return getattr(asyncio.get_event_loop(), name)


def _enable_sdk_env_proxy(ws_mod) -> None:
    """Remove the SDK's explicit proxy disable once per imported module."""
    current = getattr(ws_mod, '_ws_connect_kwargs', None)
    if current is None or getattr(current, '_phanthy_env_proxy', False) is True:
        return

    def connect_kwargs(*args, **kwargs):
        return {key: value for key, value in current(*args, **kwargs).items() if key != 'proxy'}

    connect_kwargs._phanthy_env_proxy = True
    ws_mod._ws_connect_kwargs = connect_kwargs


class FeishuError(RuntimeError):
    """飞书 API 返回了非 0 的 code。"""

    def __init__(self, code: int, msg: str, hint: str = ''):
        self.code = code
        self.msg = msg
        text = f'[feishu] API error (code={code}): {msg}'
        if hint:
            text += f'\n  → {hint}'
        super().__init__(text)


class FeishuAdapter(ChannelAdapter):
    """Feishu/Lark adapter using SDK WebSocket long connection."""

    SUPPORTED_FILE_KINDS = (KIND_IMAGE, KIND_VIDEO, KIND_AUDIO, KIND_FILE)
    SINGLE_SESSION = True  # 同一应用的多个连接会分摊入站消息。
    SUPPORTS_BOT_TO_BOT = True
    USES_TRUSTED_BOTS = True

    def __init__(self, channel_id: str, platform: str, config: dict,
                 on_message: OnMessageCallback):
        super().__init__(channel_id, platform, config, on_message)
        self._client = None                       # lark ws client
        self._thread: threading.Thread | None = None
        self._sdk_loop: asyncio.AbstractEventLoop | None = None
        self._loop: asyncio.AbstractEventLoop | None = None   # main app loop
        self._token = ''
        self._token_expire = 0.0
        self._token_lock = asyncio.Lock()
        self._resource_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._image_waits: dict[tuple[str, str], _ImageWait] = {}
        self._probe_ok = False
        self._probe_err = ''
        self._probe_ts = 0.0
        self._last_event_ts = 0.0
        self._attachment_send_failures = 0
        self._bot_open_id = ''
        self._missing_bot_id_drops = 0
        self._missing_bot_id_log_ts = 0.0

    # ── 基础设施：token / REST ────────────────────────────────────────────────

    @property
    def _domain(self) -> str:
        return (self.config.get('domain') or _DEFAULT_DOMAIN).rstrip('/')

    async def _tenant_token(self, force: bool = False) -> str:
        async with self._token_lock:
            if not force and self._token and time.time() < self._token_expire:
                return self._token
            payload = {
                'app_id': self.config.get('app_id', ''),
                'app_secret': self.config.get('app_secret', ''),
            }
            url = f'{self._domain}/open-apis/auth/v3/tenant_access_token/internal'
            timeout = aiohttp.ClientTimeout(total=10)
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as s:
                async with s.post(url, json=payload) as resp:
                    data = await resp.json(content_type=None)
            code = data.get('code', -1)
            if code != 0:
                raise FeishuError(code, data.get('msg', 'token request failed'),
                                  self._hint(code))
            self._token = data.get('tenant_access_token', '')
            # 官方 expire 单位为秒，提前 60s 过期
            self._token_expire = time.time() + max(60, int(data.get('expire', 7200))) - 60
            return self._token

    def _hint(self, code: int) -> str:
        hint = _FEISHU_ERROR_HINTS.get(code, '')
        return hint.format(app_id=self.config.get('app_id', '')) if hint else ''

    async def _request(self, method: str, path: str, *, json_body: dict | None = None,
                       params: dict | None = None, data=None,
                       raw: bool = False, return_body: bool = False,
                       retry_auth: bool = True, max_bytes: int | None = None):
        """调用开放平台 REST。raw=True 返回二进制；return_body=True 返回完整 JSON。"""
        token = await self._tenant_token()
        url = f'{self._domain}{path}'
        headers = {'Authorization': f'Bearer {token}'}
        timeout = aiohttp.ClientTimeout(total=120 if (data is not None or raw) else 20)
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as s:
                async with s.request(method, url, headers=headers, json=json_body,
                                     params=params, data=data) as resp:
                    ctype = resp.headers.get('Content-Type', '')
                    if raw and 'application/json' not in ctype:
                        resp.raise_for_status()
                        if max_bytes is None:
                            return await resp.read(), resp.headers
                        payload = bytearray()
                        async for chunk in resp.content.iter_chunked(65536):
                            if len(payload) + len(chunk) > max_bytes:
                                raise ValueError('图片超过本次读取大小限制')
                            payload.extend(chunk)
                        return payload, resp.headers
                    body = await resp.json(content_type=None)
        except FeishuError:
            raise
        except (asyncio.TimeoutError, aiohttp.ClientError) as e:
            raise RuntimeError(
                f'[feishu] network error calling {path}: {e}\n'
                f'  → Cause: Feishu API unreachable or rate-limited.\n'
                f'  → Solution: check connectivity, then retry.'
            )

        code = body.get('code', -1)
        if code != 0:
            # token 失效 → 强制刷新后重试一次
            if retry_auth and code in (99991663, 99991668, 99991661):
                await self._tenant_token(force=True)
                return await self._request(method, path, json_body=json_body, params=params,
                                          data=data, raw=raw, return_body=return_body,
                                          retry_auth=False, max_bytes=max_bytes)
            raise FeishuError(code, body.get('msg', ''), self._hint(code))
        return body if return_body else body.get('data', {})

    # ── 生命周期 ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        app_id = self.config.get('app_id', '')
        app_secret = self.config.get('app_secret', '')
        if not app_id or not app_secret:
            raise ValueError(
                'Feishu app_id and app_secret are required. '
                'Configure them in Settings → Channels.'
            )

        import lark_oapi as lark

        self._loop = asyncio.get_running_loop()

        # 凭据前置校验：起线程前先确认 app_id/app_secret 与网络可用。
        # 否则「起个线程就返回成功」，凭据错了状态依然显示 connected。
        await self._tenant_token(force=True)
        ok, err = await self._probe(force=True)
        if not ok:
            raise RuntimeError(f'Feishu credential check failed: {err}')

        event_handler = lark.EventDispatcherHandler.builder("", "") \
            .register_p2_im_message_receive_v1(self._handle_message_event) \
            .build()

        self._client = lark.ws.Client(
            app_id=app_id,
            app_secret=app_secret,
            event_handler=event_handler,
            log_level=lark.LogLevel.INFO,
            auto_reconnect=True,
        )

        self._running = True
        self._thread = threading.Thread(target=self._thread_target, daemon=True,
                                        name=f'feishu-ws-{self.channel_id}')
        self._thread.start()
        print(f'[feishu] adapter started (WebSocket mode): {self.channel_id}')

    def _thread_target(self):
        """每条飞书长连接使用自己的线程和事件循环。"""
        import lark_oapi.ws.client as ws_mod
        client = self._client
        new_loop = asyncio.new_event_loop()
        self._sdk_loop = new_loop
        asyncio.set_event_loop(new_loop)
        with _ws_loop_lock:
            ws_mod.loop = _SdkLoop()
            _enable_sdk_env_proxy(ws_mod)
        try:
            if self._running:
                client.start()
        except Exception as e:
            if not self._running:
                return
            err_msg = str(e)
            if 'invalid' in err_msg.lower() and ('app_id' in err_msg.lower() or 'secret' in err_msg.lower()):
                print('[feishu] Connection failed: invalid app credentials. '
                      'Check app_id and app_secret in Channel settings.')
            else:
                print(f'[feishu] WebSocket connection error: {e}')
        finally:
            self._running = False
            # 单独停止 loop 会残留连接。先取消收包与重连，再关闭旧 socket。
            pending = asyncio.all_tasks(new_loop)
            for task in pending:
                task.cancel()
            try:
                if pending:
                    new_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                if hasattr(client, '_disconnect'):
                    new_loop.run_until_complete(asyncio.wait_for(client._disconnect(), 3))
            except Exception as e:
                print(f'[feishu] ws cleanup failed: {type(e).__name__}')
            finally:
                new_loop.close()
            print(f'[feishu] ws thread exited: {self.channel_id}')

    async def stop(self) -> None:
        self._running = False
        for wait in self._image_waits.values():
            wait.ready.cancel()
        self._image_waits.clear()

        # 停自己的 SDK loop 以打断 _select()
        if self._sdk_loop and not self._sdk_loop.is_closed():
            try:
                if hasattr(self._client, '_auto_reconnect'):
                    self._client._auto_reconnect = False
                self._sdk_loop.call_soon_threadsafe(self._sdk_loop.stop)
            except RuntimeError:
                pass

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

        self._client = None
        self._thread = None
        self._sdk_loop = None
        print(f'[feishu] adapter stopped: {self.channel_id}')

    # ── 健康状态 ─────────────────────────────────────────────────────────────

    async def _probe(self, force: bool = False) -> tuple[bool, str]:
        """轻量 API 探测（bot info），结果缓存 _PROBE_TTL 秒。

        探测同时覆盖：凭据是否有效（换 token）+ 网络是否通 + 应用是否已发布。
        群聊过滤依赖 bot.open_id，无法获取身份时不能报告健康。
        """
        if not force and time.time() - self._probe_ts < _PROBE_TTL:
            return self._probe_ok, self._probe_err
        try:
            body = await self._request('GET', '/open-apis/bot/v3/info', return_body=True)
            # 同一适配器的应用身份固定。探测返回缺字段时保留已核实的 ID。
            open_id = (body.get('bot') or {}).get('open_id')
            if open_id:
                self._bot_open_id = open_id
                self._missing_bot_id_drops = 0
                self._missing_bot_id_log_ts = 0.0
                self._probe_ok, self._probe_err = True, ''
            elif self._bot_open_id and not force:
                # 避免一次不完整的周期探测就触发 watchdog 拆掉正常的长连接。
                return await self._probe(force=True)
            else:
                self._probe_ok = False
                self._probe_err = (
                    '/bot/v3/info returned no bot.open_id; group message handling '
                    'requires the bot identity. Enable the bot and publish the app.'
                )

        except Exception as e:
            self._probe_ok, self._probe_err = False, str(e)
        self._probe_ts = time.time()
        return self._probe_ok, self._probe_err

    async def health_check(self) -> tuple[bool, str]:
        if not self._running:
            return False, 'adapter not running'
        if self._thread is None or not self._thread.is_alive():
            return False, 'WebSocket thread is dead — restart the channel'
        return await self._probe()

    def status(self) -> str:
        """同步状态：线程死了就是 disconnected；线程活着但最近探测失败为 degraded。

        探测本身是异步的（health_check），这里只读缓存结果，避免前端轮询打 API。
        """
        if not self._running or self._thread is None or not self._thread.is_alive():
            return 'disconnected'
        if self._probe_ts and not self._probe_ok:
            return 'degraded'
        return 'connected'

    # ── 发送 ─────────────────────────────────────────────────────────────────

    def _attachment_failure(self, att: Attachment, error: Exception) -> str:
        """Return a bounded error and sample repeated attachment failure logs."""
        self._attachment_send_failures += 1
        identifier = str(att.name or att.path)[:128]
        error_text = str(error)[:256]
        if self._attachment_send_failures == 1 or self._attachment_send_failures % 100 == 0:
            print('[feishu] attachment sends failed: '
                  f'count={self._attachment_send_failures} latest={identifier!r} '
                  f'error_type={type(error).__name__}')
        return f'- {identifier!r}: {error_text!r}'

    async def send_message(self, msg: OutboundMessage) -> None:
        """Send text and/or attachments via Feishu Open API."""
        if not self._running:
            raise RuntimeError(
                '[feishu] Cannot send: adapter not running. '
                'Cause: the adapter failed to start or has been stopped. '
                'Solution: check app_id/app_secret in Channel settings and restart the channel.'
            )

        files = list(msg.files)
        if msg.image_bytes:
            # 兼容旧调用方：字节图片先落盘再走统一路径
            from channel import store
            files.append(store.save_bytes(self.channel_id, msg.image_bytes,
                                          kind=KIND_IMAGE, name='image.jpg',
                                          mime='image/jpeg', fallback_ext='.jpg'))

        if msg.mention_open_id:
            if not self.config.get('bot_to_bot_enabled'):
                raise ValueError('Feishu bot-to-bot is disabled for this channel')
            if not _BOT_OPEN_ID_RE.fullmatch(msg.mention_open_id):
                raise ValueError('mention_open_id must be a valid Feishu ou_... open_id')
            if msg.mention_open_id == self._bot_open_id:
                raise ValueError('Cannot @ this Feishu bot itself')
            if not msg.text.strip():
                raise ValueError('Bot mention requires a concrete text request or result')
            label = _BOT_REQUEST_LABEL if msg.expect_reply else _BOT_FINAL_LABEL
            wire_text = f'{label}\n<at user_id="{msg.mention_open_id}"></at> {msg.text}'
            if len(wire_text) > _TEXT_CHUNK:
                raise ValueError(
                    f'Bot mention is too long ({len(wire_text)} chars); shorten it below '
                    f'{_TEXT_CHUNK} chars so the @ is delivered in one message'
                )
            if files:
                content = [[
                    {'tag': 'text', 'text': f'{label}\n'},
                    {'tag': 'at', 'user_id': msg.mention_open_id},
                    {'tag': 'text', 'text': f' {msg.text}'},
                ]]
                sent_files = []
                failures = []
                standalone = []
                for att in files:
                    if att.kind not in (KIND_IMAGE, KIND_VIDEO):
                        standalone.append(att)
                        continue
                    try:
                        if att.kind == KIND_IMAGE:
                            element = {
                                'tag': 'img',
                                'image_key': await self._upload_image(att.path),
                            }
                        else:
                            element = {
                                'tag': 'media',
                                'file_key': await self._upload_file(att.path, att.name),
                            }
                        content.append([element])
                        if att.caption:
                            content.append([{'tag': 'text', 'text': att.caption}])
                        sent_files.append(att.name or att.path)
                    except Exception as e:
                        failures.append(self._attachment_failure(att, e))

                await self._send_raw(msg.chat_id, 'post', {
                    'zh_cn': {'title': '', 'content': content},
                })
                sent = ['文本', *sent_files]
                for att in standalone:
                    try:
                        await self._send_attachment(msg.chat_id, att)
                        sent.append(att.name or att.path)
                    except Exception as e:
                        failures.append(self._attachment_failure(att, e))
                if failures:
                    raise PartialSendError(sent, failures)
                return
            await self._send_raw(msg.chat_id, 'text', {'text': wire_text})
        elif msg.text:
            for chunk in _chunks(msg.text, _TEXT_CHUNK):
                await self._send_raw(msg.chat_id, 'text', {'text': chunk})

        if not files:
            return

        # 逐个附件独立汇报成败：一个文件失败不该让上层以为整条消息（含已送达的文本）失败
        sent = ['文本'] if msg.text else []
        failures = []
        for att in files:
            try:
                await self._send_attachment(msg.chat_id, att)
                sent.append(att.name or att.path)
            except Exception as e:
                failures.append(self._attachment_failure(att, e))
        if failures:
            raise PartialSendError(sent, failures)

    async def _send_raw(self, chat_id: str, msg_type: str, content: dict) -> None:
        await self._request(
            'POST', '/open-apis/im/v1/messages',
            params={'receive_id_type': 'chat_id'},
            json_body={
                'receive_id': chat_id,
                'msg_type': msg_type,
                'content': json.dumps(content, ensure_ascii=False),
            },
        )

    async def _send_attachment(self, chat_id: str, att: Attachment) -> None:
        if att.kind == KIND_IMAGE:
            image_key = await self._upload_image(att.path)
            await self._send_raw(chat_id, 'image', {'image_key': image_key})
        elif att.kind == KIND_VIDEO:
            file_key = await self._upload_file(att.path, att.name)
            await self._send_raw(chat_id, 'media', {'file_key': file_key})
        elif att.kind == KIND_AUDIO and att.path.lower().endswith('.opus'):
            file_key = await self._upload_file(att.path, att.name)
            await self._send_raw(chat_id, 'audio', {'file_key': file_key})
        else:
            file_key = await self._upload_file(att.path, att.name)
            await self._send_raw(chat_id, 'file', {'file_key': file_key})
        if att.caption:
            await self._send_raw(chat_id, 'text', {'text': att.caption})

    async def _upload_image(self, path: str) -> str:
        with open(path, 'rb') as f:
            payload = f.read()
        form = aiohttp.FormData()
        form.add_field('image_type', 'message')
        form.add_field('image', payload, filename=os.path.basename(path),
                       content_type='application/octet-stream')
        data = await self._upload('/open-apis/im/v1/images', form)
        return data.get('image_key', '')

    async def _upload_file(self, path: str, name: str = '') -> str:
        ext = os.path.splitext(path)[1].lower()
        file_type = _FILE_TYPE_BY_EXT.get(ext, 'stream')
        fname = name or os.path.basename(path)
        with open(path, 'rb') as f:
            payload = f.read()
        form = aiohttp.FormData()
        form.add_field('file_type', file_type)
        form.add_field('file_name', fname)
        form.add_field('file', payload, filename=fname,
                       content_type='application/octet-stream')
        data = await self._upload('/open-apis/im/v1/files', form)
        return data.get('file_key', '')

    async def _upload(self, path: str, form: 'aiohttp.FormData') -> dict:
        """上传资源。缺权限是这里最常见的失败，且与「发消息」的权限是两码事 ——
        只有 im:message:send_as_bot 时文本照发、附件全 99991672，所以要说清是上传权限。"""
        try:
            return await self._request('POST', path, data=form)
        except FeishuError as e:
            if e.code == 99991672:
                raise FeishuError(
                    e.code, e.msg,
                    '上传资源需要 im:resource（或 im:resource:upload）权限，与发送文本的 '
                    'im:message:send_as_bot 是两个权限。在飞书开发者后台开通后**发布新版本**：'
                    f'https://open.feishu.cn/app/{self.config.get("app_id", "")}/auth'
                    '?q=im:resource:upload,im:resource'
                ) from None
            raise

    # ── 接收 ─────────────────────────────────────────────────────────────────

    def _handle_message_event(self, data):
        """Handle im.message.receive_v1 (runs in the SDK thread).

        SDK 线程里只做纯数据提取，下载/落盘/回调都丢到主 loop 的协程里完成。
        """
        try:
            event = data.event
            message = event.message
            sender = event.sender

            sender_id_obj = getattr(sender, 'sender_id', None)
            sender_id = (
                getattr(sender_id_obj, 'open_id', '')
                or getattr(sender_id_obj, 'user_id', '')
                or ''
            )
            mentions = []
            for mention in (getattr(message, 'mentions', None) or []):
                mention_id = getattr(mention, 'id', None)
                mentions.append({
                    'key': getattr(mention, 'key', '') or '',
                    'open_id': getattr(mention_id, 'open_id', '') or '',
                    'user_id': getattr(mention_id, 'user_id', '') or '',
                    'name': getattr(mention, 'name', '') or '',
                    'mentioned_type': getattr(mention, 'mentioned_type', '') or '',
                })

            raw = {
                'message_id': getattr(message, 'message_id', '') or '',
                'message_type': getattr(message, 'message_type', '') or '',
                'create_time': getattr(message, 'create_time', '') or '',
                'content': getattr(message, 'content', '') or '',
                'chat_id': getattr(message, 'chat_id', '') or '',
                'chat_type': getattr(message, 'chat_type', '') or '',
                'sender_id': sender_id,
                'sender_type': getattr(sender, 'sender_type', '') or '',
                'mentions': mentions,
            }

            self._last_event_ts = time.time()

            if self._loop is None:
                print('[feishu] event dropped: adapter loop not ready')
                return
            asyncio.run_coroutine_threadsafe(self._process_event(raw), self._loop)

        except Exception as e:
            print(f'[feishu] handle message error: {e}')
            print('  If messages are not being received, ensure:')
            print('  1. Event "im.message.receive_v1" is subscribed in Feishu Developer Console')
            print('  2. Subscription mode is set to "长连接" (WebSocket long connection)')
            print('  3. App has "im:message" permission and is published')

    async def _verify_mention(self, raw: dict) -> list[dict]:
        """事件缺少 @ 身份时仅核验当前消息，不能以昵称或正文占位符作为授权依据。"""
        mid = raw['message_id']
        if not (self._bot_open_id and mid and raw['sender_id'] and raw['chat_id']):
            return []
        try:
            data = await asyncio.wait_for(self._request(
                'GET', f'/open-apis/im/v1/messages/{mid}', params={'user_id_type': 'open_id'}), 3)
            for item in data.get('items') or []:
                if (item.get('message_id') == mid and item.get('chat_id') == raw['chat_id']
                        and (item.get('sender') or {}).get('id') == raw['sender_id']
                        and item.get('msg_type') == 'text' and not item.get('deleted') and not item.get('updated')):
                    return [{'key': m.get('key', ''), 'open_id': m['id'], 'is_self': m['id'] == self._bot_open_id}
                            for m in item.get('mentions') or [] if m.get('id_type') == 'open_id' and m.get('id')]
        except Exception as exc:
            print(f'[feishu] mention lookup failed id={mid[:64]!r} error={type(exc).__name__}')
        return []

    async def _process_event(self, raw: dict) -> None:
        """在主 loop 上解析消息、下载附件、回调 manager。"""
        try:
            sender_type = raw.get('sender_type', '')
            if sender_type not in ('user', 'bot', 'app'):
                return
            is_bot = sender_type in ('bot', 'app')
            if is_bot:
                if not self.config.get('bot_to_bot_enabled'):
                    return
                if raw.get('chat_type') != 'group':
                    return
                if not self._bot_open_id:
                    self._missing_bot_id_drops += 1
                    now = time.time()
                    if now - self._missing_bot_id_log_ts >= _BOT_ID_LOG_INTERVAL:
                        print('[feishu] bot events dropped: own bot open_id unavailable '
                              f'(count={self._missing_bot_id_drops})')
                        self._missing_bot_id_drops = 0
                        self._missing_bot_id_log_ts = now
                    return
                if raw.get('sender_id') == self._bot_open_id:
                    return
            mentions = [
                {**m, 'is_self': bool(self._bot_open_id) and m.get('open_id') == self._bot_open_id}
                for m in raw.get('mentions', [])
            ]
            if raw.get('chat_type') == 'group' and not any(m['is_self'] for m in mentions):
                if not is_bot and raw['message_type'] == 'image' and not mentions:
                    self._receive_image(raw)
                    return
                incomplete = (any(not m.get('open_id') for m in mentions)
                              or (not mentions and '@_user_' in raw.get('content', '')))
                if is_bot or raw['message_type'] != 'text' or not incomplete:
                    return
                mentions = await self._verify_mention(raw)
                if not any(m['is_self'] for m in mentions):
                    print(f"[feishu] group mention unverified id={raw['message_id'][:64]!r}")
                    return

            # 未通过 @ 校验的群消息不能占用去重记录。下载附件前先去重。
            if self._is_duplicate(raw['message_id']):
                return
            text, attachments = await self._parse_content(raw)
            if not text and not attachments:
                return

            expect_reply = None
            if is_bot:
                if text.startswith(_BOT_REQUEST_LABEL):
                    expect_reply = True
                    text = text[len(_BOT_REQUEST_LABEL):].lstrip()
                elif text.startswith(_BOT_FINAL_LABEL):
                    expect_reply = False
                    text = text[len(_BOT_FINAL_LABEL):].lstrip()
                else:
                    # 兼容其他机器人：明确 @ 当前机器人视作一次协作请求。
                    expect_reply = True

            msg = InboundMessage(
                platform='feishu',
                channel_id=self.channel_id,
                user_id=raw['sender_id'],
                chat_id=raw['chat_id'],
                display_name=raw['sender_id'],
                text=text,
                message_id=raw['message_id'],
                attachments=attachments,
                sender_type=sender_type,
                chat_type=raw.get('chat_type', ''),
                mentions=mentions,
                expect_reply=expect_reply,
            )
            if not is_bot and msg.chat_type == 'group':
                created = _created_ms(raw)
                previous = self._image_waits.get((msg.chat_id, msg.user_id))
                image_input = (raw['message_type'] == 'text' and _IMAGE_HINT.search(text)
                               and not _IMAGE_OUTPUT.match(text))
                if previous and created >= previous.after:
                    previous.ready.cancel()
                elif previous and image_input:
                    return  # 迟到的旧读图请求不能覆盖当前等待，普通命令仍正常交付。
                if image_input:
                    msg.prepare_context = partial(self._image_context, msg, created)
            admitted = await self._on_message(msg)
            if not is_bot and msg.chat_type == 'group':
                print(f'[feishu] group mention id={msg.message_id[:64]!r} admitted={admitted is True}')
        except Exception as e:
            print(f'[feishu] process event failed: {e}')

    def _receive_image(self, raw: dict) -> None:
        """补图只唤醒原指令，不单独下载、发布或改变回复目标。"""
        wait = self._image_waits.get((raw['chat_id'], raw['sender_id']))
        if not wait or wait.ready.done():
            return
        created = _created_ms(raw)
        key = _message_content(raw).get('image_key')
        if not wait.after < created <= wait.until or not raw.get('message_id') or not key:
            return
        if self._is_duplicate(raw['message_id']):
            return
        wait.images.append(_GroupImage(raw['message_id'], raw['sender_id'], created, key))
        if len(wait.images) >= wait.count:
            wait.ready.set_result(None)

    async def _wait_for_images(self, msg: InboundMessage, before: int, count: int,
                               timeout: float) -> list[_GroupImage]:
        key = (msg.chat_id, msg.user_id)
        wait = self._image_waits[key] = _ImageWait(before, before + int(timeout * 1000), count)
        try:
            await asyncio.wait_for(wait.ready, timeout)
        except asyncio.TimeoutError:
            pass  # 已收到部分新图时，只使用新图。
        finally:
            if self._image_waits.get(key) is wait:
                del self._image_waits[key]
        return sorted(wait.images, key=lambda image: image.created, reverse=True)

    async def _history_images(self, msg: InboundMessage, before: int, context: dict) -> list[_GroupImage]:
        params = {
            'container_id_type': 'chat', 'container_id': msg.chat_id,
            'sort_type': 'ByCreateTimeDesc', 'page_size': 50,
            # 飞书按秒查询，再按毫秒排除本次及之后的消息。
            'end_time': str(before // 1000 + 1),
        }
        images = {}
        seen_pages = set()
        own_only = re.search(r'我(?:刚才|刚刚|刚|之前)?(?:发|上传)过?的|我的(?:图片|照片|截图)', msg.text)
        for _ in range(_IMAGE_MAX_PAGES):
            data = await self._request('GET', '/open-apis/im/v1/messages', params=params)
            for item in data.get('items') or []:
                if (item.get('msg_type') != 'image' or item.get('deleted')
                        or item.get('chat_id') != msg.chat_id):
                    continue
                mid = item.get('message_id')
                created = _created_ms(item)
                if not mid or mid == msg.message_id or mid in images or not 0 < created < before:
                    continue
                sender = (item.get('sender') or {}).get('id', '')
                key = _message_content(item.get('body') or {}).get('image_key')
                if not key or (own_only and sender != msg.user_id):
                    continue
                images[mid] = _GroupImage(mid, sender, created, key)
                if len(images) == context['limit']:
                    return list(images.values())
            if not data.get('has_more'):
                return list(images.values())
            token = data.get('page_token')
            if not token or token in seen_pages:
                raise ValueError('飞书历史消息分页未能继续')
            seen_pages.add(token)
            params['page_token'] = token
        context['error'] = '已达到群聊历史查询页数上限，仅提供已找到的图片'
        return list(images.values())

    async def _load_images(self, msg: InboundMessage, before: int,
                           images: list[_GroupImage], context: dict) -> None:
        if context['direction'] == 'before':
            images = await self._history_images(msg, before, context)
        remaining = _IMAGE_TOTAL_BYTES
        for image in images:  # 优先保留最近的图片，最终按时间升序展示。
            if remaining <= 0:
                context['error'] = '图片总大小已达上限，未读取更早的图片'
                break
            file = await self._download(image.message_id, image.key, 'image', KIND_IMAGE,
                                        name='image.jpg', fallback_ext='.jpg',
                                        max_bytes=min(remaining, limit_for('feishu', KIND_IMAGE)))
            if not file:
                context['error'] = '有图片未能下载，不能推断其内容'
                continue
            remaining -= file.size
            context['messages'].append({
                'message_id': image.message_id, 'user_id': image.user_id,
                'create_time': str(image.created), 'message_type': 'image', 'files': [file.to_dict()],
            })

    async def _image_context(self, msg: InboundMessage, before: int, can_read: Callable[[], bool]) -> dict:
        """明确指向上文时直接查历史。其他请求先等新图，未指定方向且没收到图才回查。"""
        options = context_image_settings(self.config)
        limit = options['context_message_limit']
        count = _image_count(msg.text)
        context = {'messages': [], 'limit': count or limit, 'direction': 'before',
                   'read_context_images': options['read_context_images'] is True}
        try:
            if not context['read_context_images']:
                raise ValueError('群聊读图已关闭')
            if not can_read():
                raise ValueError('当前账号无 Read 权限或模型未开启图片输入')
            if type(limit) is not int or not 1 <= limit <= 50:
                raise ValueError('图片上限应为 1 到 50 的整数')
            if count is not None and not 1 <= count <= limit:
                raise ValueError(f'本次最多读取 {limit} 张图片')
            if before <= 0 or not all((msg.chat_id, msg.user_id, msg.message_id)):
                raise ValueError('缺少当前消息的时间或标识')

            images = []
            if not _PAST_IMAGE.search(msg.text):
                count = count or 1
                future = _NEXT_IMAGE.search(msg.text)
                timeout = _EXPLICIT_IMAGE_WAIT if future else _IMAGE_WAIT
                images = await self._wait_for_images(msg, before, count, timeout)
                if not can_read():
                    raise ValueError('等图期间已失去读图权限')
                if images or future:
                    context['direction'] = 'after'
                    if len(images) < count:
                        context['error'] = f'等待补图超时，已收到 {len(images)}/{count} 张'
            await asyncio.wait_for(self._load_images(msg, before, images, context), _IMAGE_IO_TIMEOUT)
        except asyncio.TimeoutError:
            context['error'] = '图片读取超时'
        except ValueError as exc:
            context['error'] = str(exc)
        except Exception as exc:
            context['error'] = '群聊图片读取失败'
            print(f'[feishu] image context failed: {type(exc).__name__}')
        context['messages'].reverse()
        return context

    async def _parse_content(self, raw: dict) -> tuple[str, list[Attachment]]:
        msg_type = raw['message_type']
        content = _message_content(raw)

        message_id = raw['message_id']
        attachments: list[Attachment] = []

        if msg_type == 'text':
            return content.get('text', ''), []

        if msg_type == 'sticker':
            return '[表情]', []

        if msg_type == 'image':
            key = content.get('image_key', '')
            att = await self._download(message_id, key, 'image', KIND_IMAGE,
                                       name='image.jpg', fallback_ext='.jpg')
            return ('[图片]', [att]) if att else ('[图片]（下载失败，未获得图片内容）', [])

        if msg_type in ('file', 'media', 'audio'):
            key = content.get('file_key', '')
            name = content.get('file_name', '') or ''
            kind = {'media': KIND_VIDEO, 'audio': KIND_AUDIO}.get(msg_type, KIND_FILE)
            ext = {'media': '.mp4', 'audio': '.opus'}.get(msg_type, '')
            att = await self._download(message_id, key, 'file', kind,
                                       name=name or f'{msg_type}{ext}', fallback_ext=ext)
            if att:
                attachments.append(att)
            label = {'media': '[视频]', 'audio': '[语音]'}.get(msg_type, '[文件]')
            return f'{label} {att.name}' if att else label, attachments

        if msg_type == 'post':
            # 富文本：content = {"title":..,"content":[[{tag:text|img|a,...}]]}
            parts = []
            for block in content.get('content', []) or []:
                for el in block or []:
                    tag = el.get('tag', '')
                    if tag == 'text':
                        parts.append(el.get('text', ''))
                    elif tag == 'a':
                        parts.append(f'{el.get("text", "")}({el.get("href", "")})')
                    elif tag == 'img':
                        att = await self._download(message_id, el.get('image_key', ''),
                                                   'image', KIND_IMAGE,
                                                   name='image.jpg', fallback_ext='.jpg')
                        if att:
                            attachments.append(att)
                            parts.append('[图片]')
                        else:
                            parts.append('[图片下载失败，未获得图片内容]')
                    elif tag == 'media':
                        att = await self._download(message_id, el.get('file_key', ''),
                                                   'file', KIND_VIDEO,
                                                   name='media.mp4', fallback_ext='.mp4')
                        if att:
                            attachments.append(att)
                            parts.append('[视频]')
                parts.append('\n')
            title = content.get('title', '')
            text = (f'{title}\n' if title else '') + ''.join(parts).strip()
            return text, attachments

        # 其它类型（分享、位置…）：给出可读占位，不静默丢弃
        return f'[{msg_type}]', []

    async def _download(self, message_id: str, key: str, res_type: str,
                        kind: str, *, name: str = '', fallback_ext: str = '',
                        max_bytes: int | None = None) -> Attachment | None:
        """同一渠道内的同一资源共用缓存；锁仅在有请求持有时存在。"""
        if not message_id or not key:
            return None
        from channel import store

        identity = f'{self.channel_id}\0{res_type}\0{message_id}\0{key}'
        resource_id = hashlib.sha256(identity.encode()).hexdigest()[:32]
        async with self._resource_locks.setdefault(resource_id, asyncio.Lock()):
            path, cached = store.cached_attachment(self.channel_id, resource_id, kind, name, fallback_ext)
            if cached:
                if max_bytes is not None and cached.size > max_bytes:
                    raise ValueError('图片超过本次读取大小限制')
                return cached
            try:
                result = await self._request(
                    'GET', f'/open-apis/im/v1/messages/{message_id}/resources/{key}',
                    params={'type': res_type}, raw=True, max_bytes=max_bytes,
                )
            except ValueError:
                raise
            except Exception as e:
                print(f'[feishu] resource download failed: {e}')
                return None
            if not isinstance(result, tuple) or not result[0] or not isinstance(result[0], (bytes, bytearray)):
                return None
            payload, headers = result
            mime = headers.get('Content-Type', '').split(';')[0] if headers else ''
            return store.save_bytes(self.channel_id, bytes(payload), kind=kind,
                                    name=name, mime=mime, fallback_ext=fallback_ext, path=path)


def _created_ms(message: dict) -> int:
    value = str(message.get('create_time', ''))
    return int(value) if value.isdecimal() and len(value) <= 16 else 0


def _message_content(raw: dict) -> dict:
    """实时消息和历史消息共用飞书 content 的 JSON 解析。"""
    try:
        content = json.loads(raw.get('content') or '{}')
    except (TypeError, ValueError):
        return {}
    return content if isinstance(content, dict) else {}


def _chunks(text: str, size: int):
    """按 size 切分长文本（尽量在换行处断开）。"""
    while text:
        if len(text) <= size:
            yield text
            return
        cut = text.rfind('\n', 0, size)
        if cut < size // 2:
            cut = size
        yield text[:cut]
        text = text[cut:].lstrip('\n')
