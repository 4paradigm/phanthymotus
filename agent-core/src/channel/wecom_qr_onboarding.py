"""Dashboard sessions for the official CLI QR flow; credentials stay on the server."""

import asyncio
import sys
from dataclasses import dataclass

import aiohttp

from channel.manager import _get_channel_configs, add_channel_config, get_channel_config, manager
from channel.qr_session import Session, TTL, active, get as _get_session, qr_data_url, reserve

_GENERATE_URL = 'https://work.weixin.qq.com/ai/qc/generate'
_QUERY_URL = 'https://work.weixin.qq.com/ai/qc/query_result'
_SOURCE = 'wecom_cli_external'
_SESSIONS = {}
_SETUP_LOCK = asyncio.Lock()


@dataclass
class WecomSession(Session):
    requested_channel_id: str = ''


async def _get_json(client, url, params):
    try:
        async with client.get(url, params=params, allow_redirects=False) as response:
            if response.status != 200:
                raise ValueError('WeCom QR request failed')
            result = await response.json(content_type=None)
            data = (result.get('data') or {}) if isinstance(result, dict) else None
            if not isinstance(data, dict):
                raise ValueError('Invalid WeCom QR response')
            return data
    except asyncio.TimeoutError:
        raise ConnectionError('WeCom QR request timed out') from None


async def _scan(session):
    timeout = aiohttp.ClientTimeout(total=15)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as client:
        plat = {'darwin': 1, 'win32': 2, 'linux': 3}.get(sys.platform, 0)
        data = await _get_json(client, _GENERATE_URL, {'source': _SOURCE, 'plat': plat})
        scode, url = data.get('scode'), data.get('auth_url')
        if not isinstance(scode, str) or not scode or not isinstance(url, str) or not url:
            raise ValueError('Invalid WeCom QR response')
        session.qr = qr_data_url(url)
        session.state = 'waiting'

        while True:
            data = await _get_json(client, _QUERY_URL, {'scode': scode})
            if data.get('status') == 'success':
                info = data.get('bot_info') or {}
                if not isinstance(info, dict):
                    raise ValueError('Missing WeCom bot credentials')
                bot_id, secret = info.get('botid'), info.get('secret')
                if (not isinstance(bot_id, str) or not bot_id.strip()
                        or not isinstance(secret, str) or not secret.strip()):
                    raise ValueError('Missing WeCom bot credentials')
                return bot_id.strip(), secret.strip()
            await asyncio.sleep(3)


def _save(channel_id, bot_id, secret):
    configs = _get_channel_configs()
    for channel in configs:
        if channel['platform'] == 'wecom' and channel.get('config', {}).get('bot_id') == bot_id:
            return channel['id'], False
    add_channel_config(channel_id, 'wecom', {'bot_id': bot_id, 'secret': secret}, enabled=True)
    return channel_id, True


async def _run(session):
    try:
        bot_id, secret = await asyncio.wait_for(_scan(session), timeout=TTL)
        session.qr = ''
        async with _SETUP_LOCK:
            session.state = 'configuring'
            channel_id, created = await asyncio.to_thread(
                _save, session.requested_channel_id, bot_id, secret)
            session.channel_id = channel_id
        del bot_id, secret
        if not created:
            session.state = 'duplicate'
            return
        session.state = 'connecting'
        await manager.restart_adapter(channel_id, retries=1)
        adapter = manager._adapters.get(channel_id)
        session.state = 'connected' if adapter and adapter.status() == 'connected' else 'saved'
    except Exception as exc:
        print(f'[wecom] QR setup failed: phase={session.state} error_type={type(exc).__name__}')
        session.state = ('saved' if session.channel_id
                         else 'expired' if isinstance(exc, (asyncio.TimeoutError, TimeoutError))
                         else 'id_conflict' if session.state == 'configuring' and isinstance(exc, ValueError)
                         else 'failed')
    finally:
        session.qr = ''


async def start(channel_id):
    channel_id = channel_id.strip()
    if not channel_id:
        raise ValueError('请先填写渠道 ID。')
    if await asyncio.to_thread(get_channel_config, channel_id):
        raise ValueError('该渠道 ID 已存在，请使用其他 ID。')
    if any(s.requested_channel_id == channel_id and active(s)
           and s.state in ('starting', 'waiting', 'configuring', 'connecting') for s in _SESSIONS.values()):
        raise ValueError('该渠道 ID 正在扫码授权，请完成或取消后再试。')
    session = reserve(_SESSIONS, lambda: WecomSession(requested_channel_id=channel_id), _run)
    return session.snapshot() if session else None


def get(session_id):
    return _get_session(_SESSIONS, session_id)
