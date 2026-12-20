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
- im:message.group_msg      — 读取群聊上文（先发图片、再 @ 下指令时需要）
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

import aiohttp

from channel.adapter import (
    Attachment, ChannelAdapter, InboundMessage, OnMessageCallback, OutboundMessage,
    PartialSendError, KIND_AUDIO, KIND_FILE, KIND_IMAGE, KIND_VIDEO,
)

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
        self._resource_locks: dict[str, asyncio.Lock] = {}
        self._resource_locks_guard = asyncio.Lock()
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
                       retry_auth: bool = True):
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
                        return await resp.read(), resp.headers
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
                                          retry_auth=False)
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
        """Run lark SDK client.start() in a dedicated thread.

        SDK's start() does:
        1. _connect() — establishes WS, starts _receive_message_loop task
        2. _ping_loop() — periodic keepalive pings
        3. _select() — keeps event loop alive forever

        _receive_message_loop has built-in auto_reconnect on disconnect.

        SDK 把事件循环放在模块级 `lark_oapi.ws.client.loop`（import 时捕获主 uvloop）。
        每个 adapter 换成自己的 loop，并只停自己的那个——共用模块变量时，
        第二个 channel 启动会覆盖它，停第一个就会停错 loop。
        """
        import lark_oapi.ws.client as ws_mod
        new_loop = asyncio.new_event_loop()
        self._sdk_loop = new_loop
        asyncio.set_event_loop(new_loop)
        with _ws_loop_lock:
            ws_mod.loop = new_loop
            _enable_sdk_env_proxy(ws_mod)
        try:
            self._client.start()
        except Exception as e:
            err_msg = str(e)
            if 'invalid' in err_msg.lower() and ('app_id' in err_msg.lower() or 'secret' in err_msg.lower()):
                print('[feishu] Connection failed: invalid app credentials. '
                      'Check app_id and app_secret in Channel settings.')
            else:
                print(f'[feishu] WebSocket connection error: {e}')
        finally:
            self._running = False
            print(f'[feishu] ws thread exited: {self.channel_id}')

    async def stop(self) -> None:
        self._running = False

        # 停自己的 SDK loop 以打断 _select()
        if self._sdk_loop and self._sdk_loop.is_running():
            try:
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
            self._bot_open_id = ((body.get('bot') or {}).get('open_id') or '')
            if self._bot_open_id:
                self._missing_bot_id_drops = 0
                self._missing_bot_id_log_ts = 0.0
            if not self._bot_open_id:
                self._probe_ok = False
                self._probe_err = (
                    '/bot/v3/info returned no bot.open_id; group message handling '
                    'requires the bot identity. Enable the bot and publish the app.'
                )
            else:
                self._probe_ok, self._probe_err = True, ''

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
                if not any(
                    mention.get('open_id') == self._bot_open_id
                    for mention in raw.get('mentions', [])
                ):
                    return

            if self._is_duplicate(raw['message_id']):
                return

            content = _message_content(raw)
            human_group = not is_bot and raw.get('chat_type') == 'group'
            mentions_self = bool(self._bot_open_id) and any(
                mention.get('open_id') == self._bot_open_id
                for mention in raw.get('mentions', [])
            )
            if human_group and not mentions_self:
                return  # 图片和普通群消息只作上文，收到明确 @ 后再按需读取。

            text, attachments = await self._parse_content(raw, content)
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

            mentions = [
                {**mention, 'is_self': mention.get('open_id') == self._bot_open_id}
                for mention in raw.get('mentions', [])
            ]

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
                create_time=str(raw.get('create_time', '')),
            )
            await self._on_message(msg)
        except Exception as e:
            print(f'[feishu] process event failed: {e}')

    async def get_message_context(self, msg: InboundMessage) -> dict:
        """读取本次人工群聊 @ 之前的消息；不会把历史消息重新发布为任务。"""
        if msg.sender_type != 'user' or msg.chat_type != 'group':
            return {}
        limit = self.config.get('context_message_limit', 15)
        read_images = self.config.get('read_context_images', True)
        context = {'limit': limit, 'read_context_images': read_images, 'messages': []}
        try:
            if type(limit) is not int or not 1 <= limit <= 50:
                raise ValueError('上文消息条数必须是 1 到 50 的整数')
            if type(read_images) is not bool:
                raise ValueError('上文读图开关必须是布尔值')
            before = int(msg.create_time)
            if before <= 0 or not msg.chat_id or not msg.message_id:
                raise ValueError('缺少当前消息的时间或标识，无法确定上文范围')
            params = {
                'container_id_type': 'chat', 'container_id': msg.chat_id,
                'sort_type': 'ByCreateTimeDesc', 'page_size': min(limit + 1, 50),
                # 飞书查询按秒过滤，结果再按毫秒排除本次及之后的消息。
                'end_time': str(before // 1000 + 1),
            }
            recent = []
            seen_ids = set()
            seen_pages = set()
            while len(recent) < limit:
                data = await self._request('GET', '/open-apis/im/v1/messages', params=params)
                for item in data.get('items') or []:
                    message_id = item.get('message_id', '')
                    created = int(item.get('create_time') or 0)
                    if (not message_id or message_id == msg.message_id or message_id in seen_ids
                            or item.get('chat_id') != msg.chat_id or not 0 < created < before):
                        continue
                    seen_ids.add(message_id)
                    recent.append(item)
                    if len(recent) == limit:
                        break
                if len(recent) == limit or not data.get('has_more'):
                    break
                page_token = data.get('page_token')
                if not page_token or page_token in seen_pages:
                    raise ValueError('飞书历史消息分页未能继续，未获得完整上文')
                seen_pages.add(page_token)
                params['page_token'] = page_token

            for item in reversed(recent):
                msg_type = item.get('msg_type', '')
                sender = item.get('sender') or {}
                files = []
                if item.get('deleted'):
                    text = '[消息已撤回或删除]'
                elif msg_type in ('text', 'image'):
                    text, files = await self._parse_content({
                        'message_id': item['message_id'], 'message_type': msg_type,
                        'content': (item.get('body') or {}).get('content', '{}'),
                    }, download_images=read_images)
                else:
                    text = f'[{msg_type}]'  # 历史中的文件、音视频和表情不自动下载。
                context['messages'].append({
                    'message_id': item['message_id'], 'user_id': sender.get('id', ''),
                    'user_id_type': sender.get('id_type', ''),
                    'sender_type': sender.get('sender_type', ''),
                    'create_time': str(item['create_time']), 'message_type': msg_type,
                    'text': text, 'files': [file.to_dict() for file in files],
                    'mentions': item.get('mentions') or [],
                })
        except Exception as e:
            context['error'] = f'未能完整读取本次指令的群聊上文：{e}'
            print(f'[feishu] history read failed: {e}')
        return context

    async def _parse_content(self, raw: dict, content: dict | None = None,
                             *, download_images: bool = True) -> tuple[str, list[Attachment]]:
        msg_type = raw['message_type']
        download_images = download_images and msg_type in ('image', 'post')
        if content is None:
            content = _message_content(raw)

        message_id = raw['message_id']
        attachments: list[Attachment] = []

        if msg_type == 'text':
            return content.get('text', ''), []

        if msg_type in ('image', 'sticker'):
            key = content.get('image_key', '')
            att = (await self._download(message_id, key, 'image', KIND_IMAGE,
                                        name='image.jpg', fallback_ext='.jpg')
                   if download_images else None)
            if att:
                attachments.append(att)
            label = '[表情]' if msg_type == 'sticker' else '[图片]'
            if not att and download_images:
                label += '（下载失败，未获得图片内容）'
            return label, attachments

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
                        att = (await self._download(message_id, el.get('image_key', ''),
                                                    'image', KIND_IMAGE,
                                                    name='image.jpg', fallback_ext='.jpg')
                               if download_images else None)
                        if att:
                            attachments.append(att)
                            parts.append('[图片]')
                        else:
                            parts.append('[图片]' if not download_images
                                         else '[图片下载失败，未获得图片内容]')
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
                        kind: str, *, name: str = '', fallback_ext: str = '') -> Attachment | None:
        """下载消息资源；以消息和资源键复用缓存，避免历史图片重复下载。"""
        if not message_id or not key:
            return None
        from channel import store

        resource_id = hashlib.sha256(f'{res_type}\0{message_id}\0{key}'.encode()).hexdigest()[:32]
        path = store.cached_path(self.channel_id, resource_id, name, fallback_ext)
        cached = store.attachment_from_path(path, kind=kind, name=name)
        if cached:
            return cached
        async with self._resource_locks_guard:
            lock = self._resource_locks.setdefault(resource_id, asyncio.Lock())
        try:
            async with lock:
                cached = store.attachment_from_path(path, kind=kind, name=name)
                if cached:
                    return cached
                try:
                    result = await self._request(
                        'GET', f'/open-apis/im/v1/messages/{message_id}/resources/{key}',
                        params={'type': res_type}, raw=True,
                    )
                except Exception as e:
                    print(f'[feishu] resource download failed ({key}): {e}\n'
                          f'  → 确认应用已获得 "im:message:readonly" 权限并发布新版本')
                    return None

                # raw=True 时返回 (bytes, headers)；若平台回了 JSON（code==0 但无二进制体）则放弃
                if not (isinstance(result, tuple) and isinstance(result[0], (bytes, bytearray))):
                    print(f'[feishu] resource download returned no binary data ({key}): {result!r:.200}')
                    return None
                payload, headers = result
                mime = headers.get('Content-Type', '').split(';')[0] if headers else ''
                return store.save_bytes(self.channel_id, bytes(payload), kind=kind,
                                        name=name, mime=mime, fallback_ext=fallback_ext, path=path)
        finally:
            async with self._resource_locks_guard:
                if not lock.locked():
                    self._resource_locks.pop(resource_id, None)


def _message_content(raw: dict) -> dict:
    """同一消息的文字关联、图片过滤和附件下载复用解析后的内容。"""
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
