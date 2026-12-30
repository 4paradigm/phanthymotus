"""
canvas.py — Canvas layout persistence + per-tool config storage.

Stores the orchestration canvas layout (card positions) and per-tool
configuration in the SQLite config table.

Includes editor lock: only one session can edit at a time.
"""

import asyncio
import json
import sqlite3
import time
import fastapi
from pydantic import BaseModel
from typing import Any, Optional

import config
import canvas_library
from canvas_config_keys import PREFIX as _TOOL_CONFIG_PREFIX, tool_config_key
from log import logger
from contextlib import contextmanager

router = fastapi.APIRouter(prefix='/canvas', tags=['canvas'])

CONFIG_PUSH_TIMEOUT_S = 15.0

# ── Editor Lock State (in-memory, resets on restart) ─────────────────────────
#
# The lock expires on *idleness*: 60s without a real user action frees it, even
# if the holder's tab is still open. An earlier version keyed the lifetime off the
# holder's /ws/motus connection instead and never timed out a live one, which meant
# a tab left open on the canvas held it hostage indefinitely — the bug this replaces.
# Idleness is measured from real actions only (claim, layout write, /keep-edit,
# which the frontend fires from actual pointer/key/wheel input); a poll must never
# renew it or an open tab renews forever, which is how the old TTL was defeated.
#
# WS liveness is still tracked, but now only to release *faster* than the TTL when
# a tab goes away: api/motus_stream reports connect/disconnect here and a disconnect
# releases after a short grace period. It can no longer keep a lock alive. That
# matters because beforeunload/pagehide never fire on a killed process, a reclaimed
# mobile tab or a crashed page, and sendBeacon may be dropped.

_editor_session: Optional[str] = None   # session_id of current editor
_editor_last_seen: float = 0.0          # monotonic timestamp of last real action
_EDITOR_TIMEOUT = 60.0                  # idle seconds before the lock auto-releases

_live_sessions: dict[str, int] = {}     # session_id → open /ws/motus count
_DISCONNECT_GRACE = 8.0                 # seconds to tolerate a WS reconnect flap

_SWEEP_INTERVAL = 10.0                  # background expiry check cadence

# Why the lock was last freed. Mirrored into /edit-status so a client that missed
# the canvas_editor push (WS down — the very case the poll exists for) can still
# tell "you idled out" from "someone released it".
_last_release_reason = ''

_layout_rev = 0                         # bumped on every canvas_layout write


def _broadcast(event: dict) -> None:
    """Fire-and-forget push to /ws/motus clients.

    Local import breaks the cycle (motus_stream is imported by everything);
    tolerating "no running loop" mirrors apply_tool_config below — a missed
    broadcast degrades cross-tab freshness, not correctness, since clients also
    poll /canvas/edit-status.
    """
    from api.motus_stream import push_event

    try:
        asyncio.create_task(push_event(event))
    except RuntimeError:
        pass


def _broadcast_editor(reason: str) -> None:
    """Tell every client who holds the lock now (None = free)."""
    global _last_release_reason
    if _editor_session is None:
        _last_release_reason = reason
    _broadcast({'type': 'canvas_editor',
                'payload': {'editor': _editor_session, 'reason': reason}})


def notify_layout_changed(session_id: str = '') -> None:
    """Tell every client the saved layout changed, so readers can reload.

    `session_id` is the writer — clients use it to ignore the echo of their own
    save. Also called by api/solutions.py, which rewrites canvas_layout directly.
    """
    global _layout_rev
    _layout_rev += 1
    _broadcast({'type': 'canvas_layout',
                'payload': {'editor': session_id, 'rev': _layout_rev}})


def _check_editor_expired():
    """Release the lock if its holder has been idle past the TTL.

    Deliberately does *not* consult _live_sessions: an open tab is not an active
    editor, and letting a live WS veto expiry is exactly what made the lock
    un-releasable. Only real actions push _editor_last_seen forward.
    """
    global _editor_session, _editor_last_seen
    if not _editor_session:
        return
    if (time.monotonic() - _editor_last_seen) > _EDITOR_TIMEOUT:
        _editor_session = None
        _editor_last_seen = 0.0
        _broadcast_editor('idle')


async def _editor_sweeper() -> None:
    """Expire idle locks even when nothing is polling.

    _check_editor_expired is otherwise lazy, and the frontend's status poll lives
    in a setInterval that browsers throttle hard once the tab is backgrounded — so
    the one tab that most needs its lock reaped is the least likely to ask.
    """
    while True:
        await asyncio.sleep(_SWEEP_INTERVAL)
        try:
            _check_editor_expired()
        except Exception:
            pass                        # a sweep failure must not kill the loop


def start_editor_sweeper() -> None:
    """Launch the sweeper; called from start.py's lifespan."""
    try:
        asyncio.create_task(_editor_sweeper())
    except RuntimeError:
        pass                            # no loop (tests, import-time) — lazy checks still apply


def session_connected(session_id: str) -> None:
    """A /ws/motus connection opened for this session."""
    if not session_id:
        return
    _live_sessions[session_id] = _live_sessions.get(session_id, 0) + 1


def session_disconnected(session_id: str) -> None:
    """A /ws/motus connection closed; release the lock if nothing reconnects.

    Refcounted because one page may hold several connections and a reconnect can
    overlap the old socket's teardown — decrementing to zero is the only reliable
    "this session is gone" signal.
    """
    if not session_id:
        return
    remaining = _live_sessions.get(session_id, 0) - 1
    if remaining > 0:
        _live_sessions[session_id] = remaining
        return
    _live_sessions.pop(session_id, None)
    try:
        asyncio.create_task(_grace_release(session_id))
    except RuntimeError:
        pass


async def _grace_release(session_id: str) -> None:
    """Release `session_id`'s lock unless it reconnects within the grace period."""
    global _editor_session, _editor_last_seen
    await asyncio.sleep(_DISCONNECT_GRACE)
    if _live_sessions.get(session_id):
        return                          # reconnected — keep editing
    if _editor_session != session_id:
        return
    _editor_session = None
    _editor_last_seen = 0.0
    _broadcast_editor('disconnect')


def current_editor() -> Optional[str]:
    """Session id currently holding the edit lock, or None.

    Used by api/solutions.py: applying a solution rewrites canvas_layout behind
    the lock's back, so it has to refuse while someone is editing — their next
    autosave would otherwise clobber the freshly loaded layout.
    """
    _check_editor_expired()
    return _editor_session


def apply_tool_config(mcp_id: str, tool_name: str, body: Any,
                      instance_id: str = '') -> None:
    """Push a saved config down to the MCP plugin (fire-and-forget).

    Shared by the tool-config endpoints below and by api/solutions.py when a
    solution is applied, so both paths send the exact same `action: config`
    call shape.

    The body is partitioned by declared scope — shared settings are sent
    without instance_id even when saved under an instance key, because plugins
    holding one engine per process reject shared keys addressed to a single
    instance. See split_config_by_scope for why unknown keys are dropped.
    """
    from api.mcp_manage import mcp_call_tool, MCPCallRequest
    from tool_config import find_tool, plan_config_calls

    cfg = dict(body) if isinstance(body, dict) else {}
    tool_obj = find_tool(mcp_id, tool_name)
    if instance_id:
        calls = plan_config_calls(tool_obj, {}, cfg, instance_id)
    else:
        calls = plan_config_calls(tool_obj, cfg, {}, '')

    async def _apply():
        for cfg_body, extra_args in calls:
            try:
                req = MCPCallRequest(tool=tool_name,
                                     arguments={'action': 'config', **cfg_body, **extra_args})
                await asyncio.wait_for(mcp_call_tool(mcp_id, req), CONFIG_PUSH_TIMEOUT_S)
            except asyncio.TimeoutError:
                logger.warning('Timed out applying saved configuration to %s / %s', mcp_id, tool_name)
                _broadcast({'type': 'tool_config_timeout', 'payload': {'mcp_id': mcp_id, 'tool': tool_name}})
                return
            except Exception:
                pass

        # Read instance topics only after the config calls have finished; the
        # save endpoint returns before this background task applies them.
        if calls:
            _broadcast({'type': 'tool_config_updated', 'payload': {
                'mcp_id': mcp_id, 'tool': tool_name, 'instance_id': instance_id,
            }})

    try:
        task = asyncio.get_running_loop().create_task(_apply())
        _config_tasks.add(task)
        task.add_done_callback(_config_tasks.discard)
    except RuntimeError:
        # No running loop (called from a sync context outside a request). The
        # config row is already persisted, and mcp_manage._restore_saved_configs
        # re-sends it when the device next comes online — so skipping the live
        # push here degrades timing, not correctness.
        pass


class CanvasLayout(BaseModel):
    cards:           list  = []
    connections:     list  = []
    execConnections: list  = []
    transform:       dict  = {}
    session_id:      Optional[str] = None
    generation: str = ''


def library_state():
    return config.main.get(canvas_library.INDEX, canvas_library.default_state())


def guard_canvas_write(generation):
    if canvas_changing():
        raise fastapi.HTTPException(409, '画布正在切换，请稍后刷新')
    try:
        canvas_library.check_write(library_state(), generation)
    except canvas_library.CanvasConflict as exc:
        raise fastapi.HTTPException(409, str(exc)) from exc


_other_canvas_writes = 0
_config_tasks = set()
_switch_task = None


def canvas_changing():
    return _switch_task is not None and not _switch_task.done()


@contextmanager
def writing_canvas():
    global _other_canvas_writes
    _other_canvas_writes += 1
    try:
        yield
    finally:
        _other_canvas_writes -= 1


class CanvasChange(BaseModel):
    action: str
    generation: str
    session_id: str
    name: str = ''
    target: str = ''


@router.post('/library')
async def change_canvas(req: CanvasChange):
    global _switch_task
    if canvas_changing():
        raise fastapi.HTTPException(409, '画布正在切换，请稍候')
    _switch_task = asyncio.create_task(_change_canvas(req))
    _switch_task.add_done_callback(lambda task: None if task.cancelled() else task.exception())
    return await asyncio.shield(_switch_task)


def _check_switch_allowed(req):
    from api import config as project
    if not req.session_id or current_editor() != req.session_id:
        raise fastapi.HTTPException(423, '请先取得画布编辑权')
    stop_state = project.canvas_stop_state()
    if stop_state == 'stopping':
        raise fastapi.HTTPException(409, '设备正在停止，请等待停止确认后再切换')
    if stop_state == 'unconfirmed' and req.action != 'snapshot':
        raise fastapi.HTTPException(409, project.unconfirmed_stop_message(),
                                    headers={'X-Canvas-Stop-State': stop_state})
    if config.main.get('core', {}).get('project_running') or project.start_project_running():
        raise fastapi.HTTPException(409, '请先停止智能控制，并确认设备已停止后再切换')
    if _other_canvas_writes or _config_tasks:
        raise fastapi.HTTPException(409, '画布仍在保存，请稍后再试')


async def _change_canvas(req):
    from api.config import stop_cards
    _check_switch_allowed(req)
    args = req.generation, req.action, req.name, req.target
    def read_or_write(operation):
        return operation(config._get_conn(), *args)
    try:
        removed = await asyncio.to_thread(read_or_write, canvas_library.departing_devices)
        if removed:
            receipts = await stop_cards(removed)
            failed = [card for idx, card in enumerate(removed) if idx >= len(receipts) or not receipts[idx]['ok']]
            if failed:
                devices = '、'.join(f"{card['mcpId']} / {card['toolName']}" for card in failed)
                raise canvas_library.CanvasConflict(
                    f'设备停止未确认：{devices}。仍在原画布，请恢复连接后重试。'
                    '若已确认对应驱动从未部署，可先另存为开发副本，仅在副本中移除对应卡片后再切换。')
        _check_switch_allowed(req)
        state = await asyncio.to_thread(read_or_write, canvas_library.change)
    except sqlite3.OperationalError as exc:
        if 'locked' not in str(exc).lower() and 'busy' not in str(exc).lower():
            raise
        raise fastapi.HTTPException(409, '数据库正忙，画布未切换，请稍后重试') from exc
    except canvas_library.CanvasConflict as exc:
        raise fastapi.HTTPException(409, str(exc)) from exc
    notify_layout_changed(req.session_id if req.action == 'snapshot' else '')
    return {'code': 200, 'library': canvas_library.public_state(state)}


# ── Editor Lock Endpoints ────────────────────────────────────────────────────

class OfflineLayout(BaseModel, extra='allow'):
    cards: list[dict] = []
    connections: list[dict] = []
    execConnections: list[dict] = []
    transform: dict = {}


class OfflineRevision(BaseModel):
    session_id: str
    generation: str
    revision: str


class OfflineSave(OfflineRevision):
    layout: OfflineLayout
    configs: dict[str, Any]


async def _offline_request(target, request=None, document=None):
    options = {}
    if request is not None:
        if not request.session_id or current_editor() != request.session_id:
            raise fastapi.HTTPException(423, '请先取得画布编辑权')
        if canvas_changing():
            raise fastapi.HTTPException(409, '画布正在切换，请稍后重试')
        options = dict(revision=request.revision, generation=request.generation, document=document)

    def run():
        return canvas_library.offline_canvas(config._get_conn(), target, **options)

    try:
        with writing_canvas():
            return await asyncio.to_thread(run)
    except canvas_library.CanvasConflict as exc:
        raise fastapi.HTTPException(409, str(exc)) from exc
    except sqlite3.OperationalError as exc:
        if 'locked' in str(exc).lower() or 'busy' in str(exc).lower():
            raise fastapi.HTTPException(409, '数据库正忙，请稍后重试') from exc
        raise


@router.get('/library/{target}/offline')
async def read_offline(target: str):
    return await _offline_request(target)


@router.put('/library/{target}/offline')
async def save_offline(target: str, request: OfflineSave):
    return await _offline_request(target, request, {'layout': request.layout.model_dump(exclude_unset=True),
                                                   'configs': request.configs})


@router.delete('/library/{target}/offline')
async def delete_offline(target: str, request: OfflineRevision):
    result = await _offline_request(target, request)
    notify_layout_changed(request.session_id)
    return result

@router.post('/claim-edit')
async def claim_edit(body: dict = fastapi.Body(...)):
    """Request edit permission. Returns 423 if someone else is editing."""
    global _editor_session, _editor_last_seen
    _check_editor_expired()

    session_id = body.get('session_id', '')
    if not session_id:
        return fastapi.responses.JSONResponse(
            status_code=400, content={'code': 400, 'message': 'session_id required'})

    if _editor_session and _editor_session != session_id:
        return fastapi.responses.JSONResponse(
            status_code=423, content={'code': 423, 'message': 'Canvas is locked by another editor',
                                      'editor': _editor_session})

    _editor_session = session_id
    _editor_last_seen = time.monotonic()
    _broadcast_editor('claim')
    return {'code': 200, 'editor': session_id}


@router.post('/release-edit')
async def release_edit(request: fastapi.Request):
    """Release edit permission.

    Body is parsed by hand rather than via Body(...) because the page-close path
    uses navigator.sendBeacon, which sends Content-Type: text/plain — FastAPI only
    JSON-decodes an `application/*json` body, so a declared dict param 422'd and
    the lock was never released.
    """
    global _editor_session, _editor_last_seen
    _check_editor_expired()

    try:
        body = json.loads(await request.body() or b'{}')
    except (ValueError, TypeError):
        body = {}
    session_id = body.get('session_id', '') if isinstance(body, dict) else ''

    if not session_id or _editor_session != session_id:
        return fastapi.responses.JSONResponse(
            status_code=409, content={'code': 409, 'message': 'Not the current editor',
                                      'editor': _editor_session})

    _editor_session = None
    _editor_last_seen = 0.0
    _broadcast_editor('release')
    return {'code': 200}


@router.post('/keep-edit')
async def keep_edit(body: dict = fastapi.Body(...)):
    """Renew the idle TTL. Sent by the frontend on real user input, throttled.

    This is the only heartbeat — /edit-status deliberately does not renew, because
    it is polled unconditionally and would keep any open tab's lock alive forever.
    """
    global _editor_last_seen
    _check_editor_expired()

    session_id = body.get('session_id', '')
    if not session_id or _editor_session != session_id:
        # Already expired or taken — a ping cannot resurrect it, the client has to
        # re-claim. Returning the real holder lets it fix its local state in place.
        return fastapi.responses.JSONResponse(
            status_code=409, content={'code': 409, 'message': 'Not the current editor',
                                      'editor': _editor_session})

    _editor_last_seen = time.monotonic()
    return {'code': 200, 'editor': _editor_session}


@router.get('/edit-status')
async def edit_status(session_id: str = ''):
    """Check who is currently editing. Pure query — does not renew the TTL."""
    _check_editor_expired()
    return {'code': 200, 'editor': _editor_session, 'generation': library_state()['generation'],
            'reason': '' if _editor_session else _last_release_reason}


# ── Layout Endpoints ─────────────────────────────────────────────────────────

@router.get('/layout')
async def get_layout():
    """Return the saved canvas layout + current editor info."""
    _check_editor_expired()
    data = config.main.get('canvas_layout', {'cards': []})
    return {'code': 200, 'data': data, 'editor': _editor_session, 'rev': _layout_rev,
            'library': canvas_library.public_state(library_state())}


@router.post('/layout')
async def save_layout(layout: CanvasLayout):
    """Persist the canvas layout. Only the current editor can save."""
    global _editor_session, _editor_last_seen
    _check_editor_expired()

    session_id = layout.session_id
    if not session_id or session_id != _editor_session:
        return fastapi.responses.JSONResponse(
            status_code=403, content={'code': 403, 'message': 'Not the current editor',
                                      'editor': _editor_session})

    _editor_last_seen = time.monotonic()

    guard_canvas_write(layout.generation)
    save_data = layout.dict(exclude={'generation'})
    save_data.pop('session_id', None)
    old_cards = (config.main.get('canvas_layout', {}) or {}).get('cards', [])
    config.main['canvas_layout'] = save_data
    # A card that leaves the layout is unreachable afterwards — stop-project only
    # walks the saved cards — so its plugin instance would keep running forever.
    from api.config import stop_removed_cards
    with writing_canvas():
        await stop_removed_cards(old_cards, save_data.get('cards', []))
    notify_layout_changed(session_id or '')
    return {'code': 200}


# ── Per-tool config CRUD ─────────────────────────────────────────────────────

@router.get('/tool-config/{mcp_id}/{tool_name}')
async def get_tool_config(mcp_id: str, tool_name: str):
    """Get saved config for a tool."""
    data = config.main.get(tool_config_key(mcp_id, tool_name), None)
    return {'code': 200, 'data': data}


def all_tool_configs() -> dict:
    """Every saved tool config, keyed by "mcp_id:tool_name[:instance_id]"."""
    result = {}
    try:
        conn = config._get_conn()
        rows = conn.execute(
            "SELECT key, value FROM config WHERE key LIKE ?",
            (f'{_TOOL_CONFIG_PREFIX}%',)
        ).fetchall()
        for key, value in rows:
            tool_key = key[len(_TOOL_CONFIG_PREFIX):]  # "mcp_id:tool_name"
            result[tool_key] = json.loads(value)
    except Exception:
        pass
    return result


def delete_all_tool_configs() -> int:
    """Drop every saved tool config. Returns the number of rows removed.

    Only used when a solution replaces the whole canvas: the incoming cards
    bring their own configs, and leftovers would keep pushing stale settings
    (old topics, old device paths) to plugins that the new canvas reuses.
    """
    try:
        conn = config._get_conn()
        cur = conn.execute("DELETE FROM config WHERE key LIKE ?",
                           (f'{_TOOL_CONFIG_PREFIX}%',))
        conn.commit()
        return cur.rowcount or 0
    except Exception:
        return 0


@router.get('/tool-configs')
async def get_all_tool_configs():
    """Batch-get all tool configs."""
    return {'code': 200, 'data': all_tool_configs()}



@router.put('/tool-config/{mcp_id}/{tool_name}')
async def save_tool_config(mcp_id: str, tool_name: str, body: Any = fastapi.Body(...), generation: str = ''):
    """Save config for a tool and apply it to the MCP plugin."""
    guard_canvas_write(generation)
    config.main[tool_config_key(mcp_id, tool_name)] = body
    apply_tool_config(mcp_id, tool_name, body)
    return {'code': 200}


@router.delete('/tool-config/{mcp_id}/{tool_name}')
async def delete_tool_config(mcp_id: str, tool_name: str, generation: str = ''):
    """Delete config for a tool."""
    guard_canvas_write(generation)
    try:
        conn = config._get_conn()
        conn.execute("DELETE FROM config WHERE key = ?",
                     (tool_config_key(mcp_id, tool_name),))
        conn.commit()
    except Exception:
        pass
    return {'code': 200}


# ── Per-instance config CRUD ────────────────────────────────────────────────

@router.get('/tool-config/{mcp_id}/{tool_name}/{instance_id}')
async def get_instance_config(mcp_id: str, tool_name: str, instance_id: str):
    """Get saved config for a specific tool instance."""
    data = config.main.get(tool_config_key(mcp_id, tool_name, instance_id), None)
    return {'code': 200, 'data': data}


@router.put('/tool-config/{mcp_id}/{tool_name}/{instance_id}')
async def save_instance_config(mcp_id: str, tool_name: str, instance_id: str, body: Any = fastapi.Body(...), generation: str = ''):
    """Save config for a specific tool instance and apply it."""
    guard_canvas_write(generation)
    config.main[tool_config_key(mcp_id, tool_name, instance_id)] = body
    apply_tool_config(mcp_id, tool_name, body, instance_id)
    return {'code': 200}


@router.delete('/tool-config/{mcp_id}/{tool_name}/{instance_id}')
async def delete_instance_config(mcp_id: str, tool_name: str, instance_id: str, generation: str = ''):
    """Delete config for a specific tool instance."""
    guard_canvas_write(generation)
    try:
        conn = config._get_conn()
        conn.execute("DELETE FROM config WHERE key = ?",
                     (tool_config_key(mcp_id, tool_name, instance_id),))
        conn.commit()
    except Exception:
        pass
    return {'code': 200}
