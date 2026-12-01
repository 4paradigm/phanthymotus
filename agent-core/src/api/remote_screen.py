"""
api/remote_screen.py — HTTP & WebSocket endpoints for the built-in `remote_screen` card.

Routes mounted under `/api` (`api_router`):
  - POST /api/screen/agent/register    (exempt in auth.py; authenticated by pair_code)
  - GET  /api/screen/agent/poll        (exempt in auth.py; authenticated by agent_token)
  - POST /api/screen/agent/status      (exempt in auth.py; authenticated by agent_token)
  - POST /api/screen/agent/unregister  (exempt in auth.py; authenticated by agent_token)
  - GET  /api/screen/setup-info        (protected by dashboard ACCESS_TOKEN when enabled)

Routes mounted on root `app` (`page_router`, BEFORE `/` StaticFiles mount):
  - GET  /screen                       (fullscreen interactive stage HTML)
  - GET  /screen/setup                 (PC standby agent download / setup page)
  - GET  /screen/public-meta           (non-secret TLS cert & script hashes, pair_code_required)
  - GET  /screen/agent.py              (cross-platform Python PC standby agent)
  - GET  /screen/agent.ps1             (Windows PowerShell PC standby agent)
  - GET  /screen/media/{media_id}      (scoped local media registered by show_media)
  - WS   /ws/screen                    (display WebSocket; authenticated by display_token / pair_code)
"""

import asyncio
import json
import pathlib

import fastapi
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

import remote_screen

_AGENT_CORE_ROOT = pathlib.Path(__file__).resolve().parents[2]
_WEB_DIR = _AGENT_CORE_ROOT / 'web'
_SCREEN_AGENTS_DIR = _AGENT_CORE_ROOT / 'src' / 'screen_agents'
_AGENT_PY_PATH = _SCREEN_AGENTS_DIR / 'screen_agent.py'
_AGENT_PS1_PATH = _SCREEN_AGENTS_DIR / 'screen_agent.ps1'

_NO_CACHE_HEADERS = {'Cache-Control': 'no-cache, no-store, must-revalidate'}

api_router = fastapi.APIRouter(prefix='/screen', tags=['remote_screen'])
page_router = fastapi.APIRouter(tags=['remote_screen'])


# ── Request models ─────────────────────────────────────────────────────────────

class AgentRegisterRequest(BaseModel):
    name: str = ''
    screen_id: str = ''
    code: str = ''
    platform: str = ''
    browser: str = ''


class AgentStatusRequest(BaseModel):
    screen_id: str = ''
    token: str = ''
    status: str = ''
    error: str = ''
    browser: str = ''


class AgentUnregisterRequest(BaseModel):
    screen_id: str = ''
    token: str = ''


# ── API router (/api/screen/...) ──────────────────────────────────────────────

@api_router.post('/agent/register')
async def screen_agent_register(req: AgentRegisterRequest):
    result = await remote_screen.hub.register_pc_agent(
        name=req.name,
        screen_id=req.screen_id,
        code=req.code,
        platform=req.platform,
        browser=req.browser,
    )
    if result.get('error') == 'invalid_pair_code':
        return JSONResponse(status_code=401, content=result)
    return result


@api_router.get('/agent/poll')
async def screen_agent_poll(
    screen_id: str = '',
    token: str = '',
    timeout: float = remote_screen.AGENT_POLL_DEFAULT_S,
):
    result = await remote_screen.hub.poll_pc_agent(
        screen_id,
        token,
        timeout_s=timeout,
    )
    if result.get('error') == 'unauthorized':
        return JSONResponse(status_code=401, content=result)
    return result


@api_router.post('/agent/status')
async def screen_agent_status(req: AgentStatusRequest):
    result = await remote_screen.hub.report_pc_agent_status(
        req.screen_id,
        req.token,
        status=req.status,
        error=req.error,
        browser=req.browser,
    )
    if result.get('error') == 'unauthorized':
        return JSONResponse(status_code=401, content=result)
    return result


@api_router.post('/agent/unregister')
async def screen_agent_unregister(req: AgentUnregisterRequest):
    result = await remote_screen.hub.unregister_pc_agent(
        req.screen_id,
        req.token,
    )
    if result.get('error') == 'unauthorized':
        return JSONResponse(status_code=401, content=result)
    return result


@api_router.get('/setup-info')
async def screen_setup_info():
    """Return display pair code, TLS/script hashes, and current screens (auth-protected)."""
    code = await remote_screen.hub.get_effective_pair_code()
    listing = await remote_screen.hub.list_screens()
    sec = await remote_screen.hub.get_security_metadata()
    return {
        'code': 200,
        'data': {
            'pair_code_required': bool(code),
            'pair_code': code,
            'screens': listing['screens'],
            'cert_sha256': sec['cert_sha256'],
            'cert_spki_sha256': sec['cert_spki_sha256'],
            'agent_py_sha256': sec['agent_py_sha256'],
            'agent_ps1_sha256': sec['agent_ps1_sha256'],
        },
    }


# ── Page / asset / media / WS router (mounted on root app) ────────────────────

@page_router.get('/screen')
async def screen_page():
    path = _WEB_DIR / 'screen.html'
    if not path.is_file():
        raise fastapi.HTTPException(status_code=404, detail='screen.html not found')
    return FileResponse(path, media_type='text/html; charset=utf-8', headers=_NO_CACHE_HEADERS)


@page_router.get('/screen/setup')
async def screen_setup_page():
    path = _WEB_DIR / 'screen-setup.html'
    if not path.is_file():
        raise fastapi.HTTPException(status_code=404, detail='screen-setup.html not found')
    return FileResponse(path, media_type='text/html; charset=utf-8', headers=_NO_CACHE_HEADERS)


@page_router.get('/screen/public-meta')
async def screen_public_meta():
    """Return non-secret public TLS/script hashes and pair_code_required flag.

    Intentionally excludes the `pair_code` value and online `screens` list —
    those remain strictly behind authenticated `GET /api/screen/setup-info`.
    """
    code = await remote_screen.hub.get_effective_pair_code()
    sec = await remote_screen.hub.get_security_metadata()
    return JSONResponse(
        content={
            'cert_sha256': sec['cert_sha256'],
            'cert_spki_sha256': sec['cert_spki_sha256'],
            'agent_py_sha256': sec['agent_py_sha256'],
            'agent_ps1_sha256': sec['agent_ps1_sha256'],
            'pair_code_required': bool(code),
        },
        headers={'Cache-Control': 'no-store'},
    )


@page_router.get('/screen/agent.py')
async def screen_agent_py():
    path = _AGENT_PY_PATH
    if not path.is_file():
        raise fastapi.HTTPException(status_code=404, detail='screen_agent.py not found')
    return FileResponse(
        path,
        media_type='text/x-python; charset=utf-8',
        headers={
            'Content-Disposition': 'attachment; filename="motus_screen_agent.py"',
            **_NO_CACHE_HEADERS,
        },
    )


@page_router.get('/screen/agent.ps1')
async def screen_agent_ps1():
    path = _AGENT_PS1_PATH
    if not path.is_file():
        raise fastapi.HTTPException(status_code=404, detail='screen_agent.ps1 not found')
    return FileResponse(
        path,
        media_type='text/plain; charset=utf-8',
        headers={
            'Content-Disposition': 'attachment; filename="motus_screen_agent.ps1"',
            **_NO_CACHE_HEADERS,
        },
    )


@page_router.get('/screen/media/{media_id}')
async def screen_media(media_id: str):
    item = remote_screen.hub.get_media(media_id)
    if item is None:
        raise fastapi.HTTPException(status_code=404, detail='media not found')
    headers = {
        'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff',
        'Content-Security-Policy': "default-src 'none'; img-src 'self'; media-src 'self'; sandbox",
    }
    if item.file_path is not None:
        if not item.file_path.is_file():
            raise fastapi.HTTPException(status_code=404, detail='media file not found')
        return FileResponse(
            str(item.file_path),
            media_type=item.content_type,
            headers=headers,
        )
    if item.data is None:
        raise fastapi.HTTPException(status_code=404, detail='media content empty')
    return Response(
        content=item.data,
        media_type=item.content_type,
        headers=headers,
    )


@page_router.websocket('/ws/screen')
async def screen_ws(ws: fastapi.WebSocket):
    qp = ws.query_params
    screen_id = qp.get('screen_id', '')
    name = qp.get('name', '')
    token = qp.get('token', '')
    code = qp.get('code', '')

    await ws.accept()
    entry, reason = await remote_screen.hub.attach_ws(
        ws,
        screen_id=screen_id,
        name=name,
        token=token,
        code=code,
    )
    if entry is None:
        await ws.close(code=4401, reason=reason or 'invalid_pair_code')
        return

    try:
        while True:
            raw = await ws.receive_text()
            try:
                payload = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get('type') == 'ping':
                await ws.send_json({'type': 'pong'})
            else:
                await remote_screen.hub.handle_ws_client_message(entry, payload)
    except asyncio.CancelledError:
        raise
    except (fastapi.WebSocketDisconnect, Exception):
        pass
    finally:
        await remote_screen.hub.detach_ws(entry, ws)
