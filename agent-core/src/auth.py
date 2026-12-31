"""
auth.py — Access token authentication for Dashboard and API.

Token source: /opt/phanthy-motus/.env file (volume-mounted from host).
Read once at startup. Restart container to apply .env changes.
"""

import pathlib
import re

from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse


_ENV_PATH = pathlib.Path('/opt/phanthy-motus/.env')
# Fallback for local dev
_ENV_PATH_DEV = pathlib.Path('.env')

_token: str = ''
_auth_enabled: bool = False


def _read_token_from_env() -> str:
    """Read ACCESS_TOKEN from .env file."""
    env_file = _ENV_PATH if _ENV_PATH.exists() else _ENV_PATH_DEV
    if not env_file.exists():
        return ''
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line.startswith('ACCESS_TOKEN=') and not line.startswith('#'):
            return line.split('=', 1)[1].strip()
    return ''


def init():
    """Read token from .env and cache it. Called once at startup."""
    global _token, _auth_enabled
    _token = _read_token_from_env()
    _auth_enabled = bool(_token)
    if _auth_enabled:
        print(f'[auth] Token authentication enabled')
    else:
        print(f'[auth] No ACCESS_TOKEN in .env — authentication disabled')


def get_token() -> str:
    return _token


def is_enabled() -> bool:
    return _auth_enabled


def verify(token: str) -> bool:
    if not _auth_enabled:
        return True
    return bool(token) and token == _token


_LOOPBACK_HOSTS = frozenset({'127.0.0.1', '::1', 'localhost', '::ffff:127.0.0.1'})


def from_loopback(request: Request) -> bool:
    """Public alias. Three other modules reached for `_from_loopback`; a name
    two packages depend on is part of the interface whatever the underscore
    says."""
    return _from_loopback(request)


def _from_loopback(request: Request) -> bool:
    """Whether this request originated on this machine.

    Driver and perception containers run with `network_mode: host` and post to
    `https://localhost:15678` (see AGENT_CORE_URL), so the legitimate callers of the
    driver-facing exemptions below are all loopback.
    """
    client = request.client
    host = (client.host if client else '') or ''
    return host in _LOOPBACK_HOSTS


async def auth_middleware(request: Request, call_next):
    """FastAPI middleware: enforce token auth on /api/* and /ws/* paths."""
    if not _auth_enabled:
        return await call_next(request)

    path = request.url.path

    # Static files and HTML — no auth needed
    if not path.startswith('/api/') and not path.startswith('/ws/'):
        return await call_next(request)

    # Exempt paths
    if path == '/api/auth/verify':
        return await call_next(request)
    # The same-host driver reads whether a skill may run unattended before every
    # preview. Read-only: it cannot create a permission, only observe one, which
    # is why loopback alone is enough. (A companion exemption for a one-use
    # session receipt was removed with the session-grant feature itself.)
    if (path == '/api/skills/package/execution/read'
            and request.method == 'POST' and _from_loopback(request)):
        return await call_next(request)
    if path.startswith('/api/channel/webhook/'):
        return await call_next(request)
    # Payment gateway webhooks & external OMS inbound orders authenticate via
    # provider-specific cryptographic signatures (HMAC/platform certs), not ACCESS_TOKEN.
    # Invariant: every path exempted here MUST verify its provider signature inside
    # `api/payment.py::payment_webhook` or `api/payment.py::external_oms_order` (returning 403 on unknown/invalid).
    if request.method == 'POST' and '..' not in path and '%2e' not in path.lower() and (
        re.fullmatch(r'/api/payment/webhook/[^/]+', path)
        or re.fullmatch(r'/api/commerce/external/[^/]+/orders', path)
    ):
        return await call_next(request)
    # MCP registration from driver containers
    if path == '/api/mcp' and request.method == 'POST':
        return await call_next(request)
    # ACP completion callback from driver containers — loopback only.
    #
    # This was exempt with no origin check at all, on a server bound to 0.0.0.0.
    # An action_id is the only thing needed to clear a barrier, and clearing one
    # makes the agent proceed as though an action finished: anyone on the office LAN
    # could tell a robot its speech had played, or that a navigation had arrived.
    # A peer must use the signed /api/peer/inbox/acp_complete route instead, which
    # verifies an Ed25519 signature and checks the action belongs to a call that
    # peer actually made.
    if path == '/api/acp/complete' and request.method == 'POST':
        if _from_loopback(request):
            return await call_next(request)
        # Loud rather than silent: if some deployment really does run a driver off
        # the host network, the symptom would otherwise be barriers timing out with
        # no explanation, which is the exact failure mode this work exists to end.
        _client = request.client
        print(f'[auth] REJECTED /api/acp/complete from non-loopback '
              f'{(_client.host if _client else "?")} — drivers must reach agent-core '
              f'over localhost; peers must use /api/peer/inbox/acp_complete')
    # System hooks fire (internal/driver calls)
    if path == '/api/hooks/fire' and request.method == 'POST':
        return await call_next(request)
    # /ws/mic stays open (internal browser mic)
    if path == '/ws/mic':
        return await call_next(request)
    # Peer-facing endpoints — authenticated by Ed25519 signature, not ACCESS_TOKEN.
    # The list lives in peer/transport.py so it cannot drift from the routes;
    # a hardcoded '/api/peer/inbox/' prefix here previously 401'd the tool-proxy
    # and delegation endpoints, which are equally peer-facing.
    try:
        from peer.transport import is_peer_facing
        if is_peer_facing(path):
            return await call_next(request)
    except ImportError:
        pass

    # Check token
    token = _extract_token(request)
    if not verify(token):
        return JSONResponse(status_code=401, content={'detail': 'Unauthorized'})

    return await call_next(request)


def check_ws_token(websocket: WebSocket) -> bool:
    """Check token in WebSocket query params."""
    if not _auth_enabled:
        return True
    token = websocket.query_params.get('token', '')
    return verify(token)


def _extract_token(request: Request) -> str:
    """Extract token from Authorization header or query param."""
    auth = request.headers.get('authorization', '')
    if auth.startswith('Bearer '):
        return auth[7:]
    return request.query_params.get('token', '')

