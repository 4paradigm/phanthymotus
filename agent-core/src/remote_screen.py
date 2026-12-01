"""
remote_screen.py — Built-in remote screen hub and interactive stage scenes.

Supports two ways for a screen to appear in `list_screens`:

1. **PC standby agent (`mode="pc_agent"`)**:
   A zero-dependency script (`screen_agent.py` or `screen_agent.ps1`) runs quietly
   in the background on a Windows/macOS/Linux PC. The desktop stays untouched while
   idle. When the robot or operator calls `connect(screen_id)`, the agent launches
   an isolated-profile fullscreen browser window (`--kiosk` / `--app`) pointed at
   `/screen`, which attaches to `/ws/screen` for 60fps animations. Calling
   `disconnect` tells the agent to close only that browser window and return the
   PC to its normal desktop.

2. **Direct web screen (`mode="web"`)**:
   Any browser (tablet, phone, TV browser, or dev laptop) opens `/screen` and
   registers in `standby` mode (showing its screen name and a credential-free
   `motus-screen:<screen_id>` QR code for optional `barcode` scanning).

Design invariants:
* **Explicit connect / disconnect**: standby screens are never hijacked
  automatically. Display actions (`roll_dice`, `rps`, `draw`, `show_text`,
  `show_media`, `clear`) require an explicitly connected screen.
* **Display-only auth boundary**: screens and PC agents authenticate with a
  dedicated display-only `pair_code` / per-screen `display_token` — never with
  the robot's `ACCESS_TOKEN`.
* **Non-blocking event loop**: SQLite config access (`config.main`) is always
  offloaded via `asyncio.to_thread` when invoked from async code.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import hashlib
import hmac
import json
import mimetypes
import os
import pathlib
import re
import secrets
import ssl
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode, urlparse

# ── Constants ──────────────────────────────────────────────────────────────────

_AGENT_CORE_ROOT = pathlib.Path(__file__).resolve().parents[1]
CERT_PEM_PATH = _AGENT_CORE_ROOT / 'resource' / 'certs' / 'cert.pem'
AGENT_PY_PATH = _AGENT_CORE_ROOT / 'src' / 'screen_agents' / 'screen_agent.py'
AGENT_PS1_PATH = _AGENT_CORE_ROOT / 'src' / 'screen_agents' / 'screen_agent.ps1'

_PEM_CERT_RE = re.compile(
    r'-----BEGIN CERTIFICATE-----\s+[\sA-Za-z0-9+/=]+-----END CERTIFICATE-----'
)

AGENT_STALE_S = 45.0
AGENT_POLL_DEFAULT_S = 25.0
CONNECT_WAIT_DEFAULT_S = 8.0
MAX_MEDIA_ITEMS = 20
MAX_MEDIA_BYTES = 15 * 1024 * 1024  # 15 MB (images)
MAX_VIDEO_BYTES = 150 * 1024 * 1024  # 150 MB (videos)
MAX_DRAW_ITEMS = 500
MAX_DRAW_POOL_RANGE = 10_000
MAX_DRAW_OPEN_RANGE = 1_000_000
ALLOWED_LOCAL_MEDIA_ROOTS = ('/work', '/tmp')
ALLOWED_IMAGE_EXTS = frozenset({'.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp', '.svg'})
ALLOWED_VIDEO_EXTS = frozenset({'.mp4', '.webm', '.mov', '.m4v', '.ogv', '.ogg'})
ALLOWED_MEDIA_EXTS = ALLOWED_IMAGE_EXTS | ALLOWED_VIDEO_EXTS
ALLOWED_THEMES = frozenset({'dark', 'gold', 'emerald', 'crimson', 'ocean'})

_MEDIA_MIME_FALLBACKS = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.gif': 'image/gif',
    '.bmp': 'image/bmp',
    '.svg': 'image/svg+xml',
    '.mp4': 'video/mp4',
    '.m4v': 'video/mp4',
    '.webm': 'video/webm',
    '.mov': 'video/quicktime',
    '.ogv': 'video/ogg',
    '.ogg': 'video/ogg',
}

_SCREEN_ID_RE = re.compile(r'[^A-Za-z0-9._-]')
_QR_PREFIX = 'motus-screen:'

_RPS_ALIASES = {
    'rock': 'rock', 'stone': 'rock', 'r': 'rock', '石头': 'rock',
    'paper': 'paper', 'cloth': 'paper', 'p': 'paper', '布': 'paper',
    'scissors': 'scissors', 'scissor': 'scissors', 's': 'scissors', '剪刀': 'scissors',
}
_RPS_LABELS_ZH = {'rock': '石头', 'paper': '布', 'scissors': '剪刀'}
_RPS_BEATS = {'rock': 'scissors', 'scissors': 'paper', 'paper': 'rock'}


def normalize_screen_id(raw: str) -> str:
    """Normalise a screen id or strip the `motus-screen:` QR prefix."""
    s = (raw or '').strip()
    if s.lower().startswith(_QR_PREFIX):
        s = s[len(_QR_PREFIX):].strip()
    cleaned = _SCREEN_ID_RE.sub('-', s).strip('-')[:48]
    return cleaned


def _clean_text(raw: Any, max_len: int) -> str:
    if raw is None:
        return ''
    text = str(raw).strip()
    if len(text) > max_len:
        return text[:max_len]
    return text


def _new_pair_code() -> str:
    alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'  # no ambiguous 0/O/1/I
    return ''.join(secrets.choice(alphabet) for _ in range(6))


def _is_safe_http_url(url: str) -> bool:
    u = (url or '').strip()
    return u.startswith('http://') or u.startswith('https://')


def _is_allowed_local_media(path_str: str) -> tuple[pathlib.Path | None, str]:
    raw = (path_str or '').strip()
    if not raw:
        return None, 'image_path is empty'
    try:
        resolved = pathlib.Path(raw).resolve(strict=True)
    except OSError:
        return None, f'image_path not found: {raw}'
    if not resolved.is_file():
        return None, f'image_path is not a file: {raw}'

    # Restrict to allowed directories on POSIX containers (on Windows unit tests,
    # also allow system tempdir so local tests can pass temporary image files).
    allowed_roots = [pathlib.Path(r).resolve() for r in ALLOWED_LOCAL_MEDIA_ROOTS]
    if os.name == 'nt':
        import tempfile
        allowed_roots.append(pathlib.Path(tempfile.gettempdir()).resolve())

    under_root = False
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            under_root = True
            break
        except ValueError:
            continue
    if not under_root:
        return None, 'image_path must be inside /work or /tmp'

    ext = resolved.suffix.lower()
    if ext not in ALLOWED_MEDIA_EXTS:
        return None, f'unsupported media extension: {ext or "(none)"}'

    try:
        size = resolved.stat().st_size
    except OSError as exc:
        return None, f'cannot stat media file: {exc}'
    max_bytes = MAX_VIDEO_BYTES if ext in ALLOWED_VIDEO_EXTS else MAX_MEDIA_BYTES
    if size <= 0 or size > max_bytes:
        return None, f'media size must be between 1 byte and {max_bytes} bytes'

    return resolved, ''


# ── Pair code persistence (sync helpers, called via asyncio.to_thread) ────────

def _read_pair_code_sync() -> tuple[str, str]:
    """Return (configured_code, auto_code) from SQLite config."""
    try:
        import config
        tool_cfg = config.main.get('tool_config:agentcore:remote_screen') or {}
        configured = str(tool_cfg.get('pair_code') or '').strip()
        settings = config.main.get('remote_screen_settings') or {}
        auto_code = str(settings.get('auto_pair_code') or '').strip()
        return configured, auto_code
    except Exception:
        return '', ''


def _save_auto_pair_code_sync(code: str) -> None:
    try:
        import config
        settings = dict(config.main.get('remote_screen_settings') or {})
        settings['auto_pair_code'] = code
        config.main['remote_screen_settings'] = settings
    except Exception:
        pass


def _save_configured_pair_code_sync(code: str) -> None:
    try:
        import config
        tool_cfg = dict(config.main.get('tool_config:agentcore:remote_screen') or {})
        tool_cfg['pair_code'] = code
        config.main['tool_config:agentcore:remote_screen'] = tool_cfg
    except Exception:
        pass


def _auth_enabled() -> bool:
    try:
        import auth
        return bool(auth.is_enabled())
    except Exception:
        return False


def _robot_access_token() -> str:
    try:
        import auth
        return str(auth.get_token() or '')
    except Exception:
        return ''


# ── TLS certificate fingerprint & agent script integrity helpers ──────────────

def _read_der_tlv(buf: bytes, offset: int) -> tuple[int, int, int, int]:
    """Read one ASN.1 DER TLV starting at `offset`.

    Returns `(tag, tlv_start, val_start, val_end)`.
    """
    n = len(buf)
    if offset >= n:
        raise ValueError('unexpected end of DER buffer')
    tag = buf[offset]
    i = offset + 1
    if (tag & 0x1F) == 0x1F:
        # High-tag-number form (rare in X.509 header fields, handled for completeness)
        while True:
            if i >= n:
                raise ValueError('truncated DER high-tag')
            b = buf[i]
            i += 1
            if not (b & 0x80):
                break
    if i >= n:
        raise ValueError('truncated DER length')
    length_byte = buf[i]
    i += 1
    if length_byte < 0x80:
        length = length_byte
    else:
        num_octets = length_byte & 0x7F
        if num_octets == 0 or i + num_octets > n:
            raise ValueError('invalid DER length')
        length = int.from_bytes(buf[i:i + num_octets], 'big')
        i += num_octets
    val_start = i
    val_end = i + length
    if val_end > n:
        raise ValueError('DER value extends past buffer')
    return tag, offset, val_start, val_end


def _extract_spki_der(cert_der: bytes) -> bytes:
    """Extract the DER-encoded SubjectPublicKeyInfo TLV from an X.509 DER cert."""
    # Certificate ::= SEQUENCE { tbsCertificate, signatureAlgorithm, signatureValue }
    tag, _, cert_val_start, cert_val_end = _read_der_tlv(cert_der, 0)
    if tag != 0x30:
        raise ValueError('certificate outer element is not SEQUENCE')
    # tbsCertificate ::= SEQUENCE { [0] version OPTIONAL, serialNumber, signature, issuer, validity, subject, subjectPublicKeyInfo, ... }
    tbs_tag, _, tbs_pos, tbs_end = _read_der_tlv(cert_der, cert_val_start)
    if tbs_tag != 0x30 or tbs_end > cert_val_end:
        raise ValueError('tbsCertificate is not SEQUENCE')

    # Optional explicit [0] version tag (0xA0)
    field_tag, _, _, field_end = _read_der_tlv(cert_der, tbs_pos)
    if field_tag == 0xA0:
        tbs_pos = field_end

    # Skip 5 required fields: serialNumber, signature, issuer, validity, subject
    for _ in range(5):
        _, _, _, tbs_pos = _read_der_tlv(cert_der, tbs_pos)
        if tbs_pos > tbs_end:
            raise ValueError('tbsCertificate ended before subjectPublicKeyInfo')

    spki_tag, spki_start, _, spki_end = _read_der_tlv(cert_der, tbs_pos)
    if spki_tag != 0x30 or spki_end > tbs_end:
        raise ValueError('subjectPublicKeyInfo is not SEQUENCE')
    return cert_der[spki_start:spki_end]


def compute_cert_fingerprints_from_pem(pem_text: str) -> tuple[str, str]:
    """Return `(cert_sha256_hex, cert_spki_sha256_b64)` from a PEM certificate."""
    match = _PEM_CERT_RE.search(pem_text or '')
    if not match:
        return '', ''
    try:
        cert_der = ssl.PEM_cert_to_DER_cert(match.group(0))
    except Exception:
        return '', ''
    cert_sha256 = hashlib.sha256(cert_der).hexdigest().lower()
    spki_sha256 = ''
    try:
        spki_der = _extract_spki_der(cert_der)
        spki_sha256 = base64.b64encode(hashlib.sha256(spki_der).digest()).decode('ascii')
    except Exception:
        spki_sha256 = ''
    return cert_sha256, spki_sha256


def _sha256_file_hex(path: pathlib.Path) -> str:
    try:
        if not path.is_file():
            return ''
        return hashlib.sha256(path.read_bytes()).hexdigest().lower()
    except OSError:
        return ''


def _read_security_metadata_sync(
    cert_path: pathlib.Path | None = None,
    agent_py_path: pathlib.Path | None = None,
    agent_ps1_path: pathlib.Path | None = None,
) -> dict[str, str]:
    c_path = CERT_PEM_PATH if cert_path is None else cert_path
    py_path = AGENT_PY_PATH if agent_py_path is None else agent_py_path
    ps1_path = AGENT_PS1_PATH if agent_ps1_path is None else agent_ps1_path

    cert_sha256 = ''
    cert_spki_sha256 = ''
    try:
        if c_path.is_file():
            pem_text = c_path.read_text(encoding='utf-8', errors='replace')
            cert_sha256, cert_spki_sha256 = compute_cert_fingerprints_from_pem(pem_text)
    except OSError:
        pass

    return {
        'cert_sha256': cert_sha256,
        'cert_spki_sha256': cert_spki_sha256,
        'agent_py_sha256': _sha256_file_hex(py_path),
        'agent_ps1_sha256': _sha256_file_hex(ps1_path),
    }


def _stopped_error() -> dict[str, Any]:
    return {
        'ok': False,
        'error': 'screen_stopped',
        'message': 'remote_screen 卡片当前已停止，请先启动卡片（start）后再连接或展示',
    }


# ── Screen state & hub ────────────────────────────────────────────────────────

@dataclass
class ScreenEntry:
    screen_id: str
    name: str
    mode: str  # 'pc_agent' | 'web'
    state: str = 'standby'  # 'standby' | 'connecting' | 'connected'
    agent_token: str = ''
    display_token: str = ''
    agent_connected: bool = False
    agent_last_seen: float = 0.0
    platform: str = ''
    browser: str = ''
    last_error: str = ''
    created_at: float = field(default_factory=time.time)
    connected_at: float = 0.0
    agent_cmd_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    ws_clients: list[Any] = field(default_factory=list)
    ws_ready_event: asyncio.Event = field(default_factory=asyncio.Event)
    current_scene: dict[str, Any] | None = None
    draw_pools: dict[str, list[Any]] = field(default_factory=dict)
    rps_score: dict[str, int] = field(default_factory=lambda: {'robot': 0, 'player': 0, 'draw': 0})

    def is_alive(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        if self.ws_clients:
            return True
        if self.mode == 'pc_agent' and self.agent_connected:
            return (now - self.agent_last_seen) <= AGENT_STALE_S
        return False

    def public_dict(self) -> dict[str, Any]:
        return {
            'screen_id': self.screen_id,
            'name': self.name,
            'mode': self.mode,
            'state': self.state,
            'viewer_online': len(self.ws_clients) > 0,
            'agent_online': self.mode == 'pc_agent' and self.agent_connected,
            'platform': self.platform or None,
            'browser': self.browser or None,
            'scene': (self.current_scene or {}).get('kind') if self.state == 'connected' else None,
            'last_error': self.last_error or None,
        }


@dataclass
class MediaItem:
    media_id: str
    data: bytes | None
    content_type: str
    created_at: float
    file_path: pathlib.Path | None = None


class ScreenHub:
    """Central registry for standby PC agents, web screens, and display scenes."""

    def __init__(self) -> None:
        self._screens: dict[str, ScreenEntry] = {}
        self._media: collections.OrderedDict[str, MediaItem] = collections.OrderedDict()
        self._media_lock = threading.Lock()
        self._pair_code_override: str | None = None  # optional in-memory override (e.g. tests)
        self._auto_pair_code_cache: str = ''
        self._started: bool = True

    def reset_for_tests(self) -> None:
        self._screens.clear()
        with self._media_lock:
            self._media.clear()
        self._pair_code_override = None
        self._auto_pair_code_cache = ''
        self._started = True

    async def get_security_metadata(self) -> dict[str, str]:
        """Compute TLS cert fingerprints and agent script SHA-256 off the event loop."""
        return await asyncio.to_thread(_read_security_metadata_sync)

    # ── Pair code management ──────────────────────────────────────────────────

    async def get_effective_pair_code(self) -> str:
        """Return the active display-only pairing code (empty string = open LAN)."""
        if self._pair_code_override is not None:
            return self._pair_code_override
        configured, auto_code = await asyncio.to_thread(_read_pair_code_sync)
        if configured:
            return configured
        if not _auth_enabled():
            return ''
        if auto_code:
            self._auto_pair_code_cache = auto_code
            return auto_code
        if not self._auto_pair_code_cache:
            # Generate a display-only code guaranteed distinct from ACCESS_TOKEN.
            access_tok = _robot_access_token()
            code = _new_pair_code()
            while access_tok and code == access_tok:
                code = _new_pair_code()
            self._auto_pair_code_cache = code
            await asyncio.to_thread(_save_auto_pair_code_sync, code)
        return self._auto_pair_code_cache

    async def verify_pair_code(self, provided: str) -> bool:
        expected = await self.get_effective_pair_code()
        if not expected:
            return True
        if not provided:
            return False
        return hmac.compare_digest(str(provided).strip(), expected)

    def verify_agent_token(self, screen_id: str, token: str) -> ScreenEntry | None:
        sid = normalize_screen_id(screen_id)
        entry = self._screens.get(sid)
        if not entry or entry.mode != 'pc_agent' or not entry.agent_token or not token:
            return None
        if not hmac.compare_digest(entry.agent_token, token):
            return None
        return entry

    async def verify_ws_auth(self, screen_id: str, token: str, code: str) -> bool:
        sid = normalize_screen_id(screen_id)
        entry = self._screens.get(sid)
        if entry and entry.display_token and token:
            if hmac.compare_digest(entry.display_token, token):
                return True
        return await self.verify_pair_code(code)

    # ── Housekeeping ──────────────────────────────────────────────────────────

    def _prune_stale(self) -> None:
        now = time.time()
        dead = [sid for sid, e in self._screens.items() if not e.is_alive(now)]
        for sid in dead:
            self._screens.pop(sid, None)

    def _find_screen(self, identifier: str) -> tuple[ScreenEntry | None, str]:
        """Look up a live screen by screen_id (stripping QR prefix) or unique name."""
        self._prune_stale()
        raw = (identifier or '').strip()
        if not raw:
            return None, 'empty'

        sid = normalize_screen_id(raw)
        if sid in self._screens:
            return self._screens[sid], ''

        lowered = raw.lower()
        matches = [e for e in self._screens.values() if e.name.lower() == lowered]
        if len(matches) == 1:
            return matches[0], ''
        if len(matches) > 1:
            return None, 'ambiguous_name'
        return None, 'not_found'

    # ── PC standby agent endpoints ────────────────────────────────────────────

    async def register_pc_agent(
        self,
        *,
        name: str,
        screen_id: str = '',
        code: str = '',
        platform: str = '',
        browser: str = '',
    ) -> dict[str, Any]:
        if not await self.verify_pair_code(code):
            return {'ok': False, 'error': 'invalid_pair_code', 'message': '屏幕配对码无效'}

        self._prune_stale()
        sid = normalize_screen_id(screen_id) or f'PC-{secrets.token_hex(2).upper()}'
        clean_name = _clean_text(name, 60) or sid
        now = time.time()

        entry = self._screens.get(sid)
        if entry is None:
            entry = ScreenEntry(
                screen_id=sid,
                name=clean_name,
                mode='pc_agent',
                state='standby',
                agent_token=secrets.token_urlsafe(24),
                display_token=secrets.token_urlsafe(24),
                agent_connected=True,
                agent_last_seen=now,
                platform=_clean_text(platform, 32),
                browser=_clean_text(browser, 32),
            )
            self._screens[sid] = entry
        else:
            entry.name = clean_name
            entry.mode = 'pc_agent'
            entry.agent_connected = True
            entry.agent_last_seen = now
            entry.platform = _clean_text(platform, 32) or entry.platform
            entry.browser = _clean_text(browser, 32) or entry.browser
            entry.last_error = ''
            if not entry.agent_token:
                entry.agent_token = secrets.token_urlsafe(24)
            if not entry.display_token:
                entry.display_token = secrets.token_urlsafe(24)
            if not entry.ws_clients:
                entry.state = 'standby'

        return {
            'ok': True,
            'screen_id': entry.screen_id,
            'name': entry.name,
            'agent_token': entry.agent_token,
            'state': entry.state,
        }

    async def poll_pc_agent(
        self,
        screen_id: str,
        agent_token: str,
        timeout_s: float = AGENT_POLL_DEFAULT_S,
    ) -> dict[str, Any]:
        entry = self.verify_agent_token(screen_id, agent_token)
        if entry is None:
            return {'ok': False, 'error': 'unauthorized', 'message': '无效的屏幕代理会话，请重新注册'}

        entry.agent_connected = True
        entry.agent_last_seen = time.time()
        wait = max(0.2, min(float(timeout_s), 30.0))

        try:
            cmd = await asyncio.wait_for(entry.agent_cmd_queue.get(), timeout=wait)
            entry.agent_last_seen = time.time()
            return {'ok': True, 'command': cmd}
        except asyncio.TimeoutError:
            entry.agent_last_seen = time.time()
            return {'ok': True, 'command': None}

    async def report_pc_agent_status(
        self,
        screen_id: str,
        agent_token: str,
        *,
        status: str = '',
        error: str = '',
        browser: str = '',
    ) -> dict[str, Any]:
        entry = self.verify_agent_token(screen_id, agent_token)
        if entry is None:
            return {'ok': False, 'error': 'unauthorized'}

        entry.agent_last_seen = time.time()
        if browser:
            entry.browser = _clean_text(browser, 32)
        if error:
            entry.last_error = _clean_text(error, 200)
            if entry.state == 'connecting':
                entry.state = 'standby'
            entry.ws_ready_event.set()
        elif status == 'closed':
            entry.last_error = ''
            if not entry.ws_clients:
                entry.state = 'standby'
                entry.current_scene = None
        return {'ok': True}

    async def unregister_pc_agent(self, screen_id: str, agent_token: str) -> dict[str, Any]:
        entry = self.verify_agent_token(screen_id, agent_token)
        if entry is None:
            return {'ok': False, 'error': 'unauthorized'}
        entry.agent_connected = False
        await self._send_ws_all(entry, {'type': 'disconnected', 'autoclose': True})
        self._screens.pop(entry.screen_id, None)
        return {'ok': True}

    # ── WebSocket viewer lifecycle ────────────────────────────────────────────

    async def attach_ws(
        self,
        ws: Any,
        *,
        screen_id: str = '',
        name: str = '',
        token: str = '',
        code: str = '',
    ) -> tuple[ScreenEntry | None, str]:
        if not await self.verify_ws_auth(screen_id, token, code):
            return None, 'invalid_pair_code'

        self._prune_stale()
        sid = normalize_screen_id(screen_id) or f'WEB-{secrets.token_hex(2).upper()}'
        clean_name = _clean_text(name, 60)

        entry = self._screens.get(sid)
        if entry is None:
            entry = ScreenEntry(
                screen_id=sid,
                name=clean_name or sid,
                mode='web',
                state='standby',
                display_token=secrets.token_urlsafe(24),
            )
            self._screens[sid] = entry
        else:
            if clean_name and entry.mode == 'web':
                entry.name = clean_name
            if not entry.display_token:
                entry.display_token = secrets.token_urlsafe(24)

        if ws not in entry.ws_clients:
            entry.ws_clients.append(ws)

        # If this viewer was launched by a PC agent in response to `connect()`,
        # complete the transition to `connected`.
        if entry.mode == 'pc_agent' and entry.state == 'connecting':
            entry.state = 'connected'
            entry.connected_at = time.time()
            entry.last_error = ''
        entry.ws_ready_event.set()

        welcome = {
            'type': 'hello',
            'screen_id': entry.screen_id,
            'name': entry.name,
            'mode': entry.mode,
            'state': entry.state,
            'display_token': entry.display_token,
            'qr_payload': f'{_QR_PREFIX}{entry.screen_id}',
            'scene': entry.current_scene if entry.state == 'connected' else None,
        }
        await self._send_ws_one(entry, ws, welcome)
        return entry, ''

    async def detach_ws(self, entry: ScreenEntry, ws: Any) -> None:
        if ws in entry.ws_clients:
            entry.ws_clients.remove(ws)
        if not entry.ws_clients:
            entry.ws_ready_event.clear()
            if entry.mode == 'web':
                self._screens.pop(entry.screen_id, None)
            elif entry.mode == 'pc_agent':
                # Browser closed on the PC; return PC agent to standby if still alive.
                if entry.state == 'connected':
                    entry.state = 'standby'
                    entry.current_scene = None

    async def handle_ws_client_message(self, entry: ScreenEntry, payload: dict[str, Any]) -> None:
        msg_type = payload.get('type', '')
        if msg_type == 'rename':
            new_name = _clean_text(payload.get('name'), 60)
            if new_name:
                entry.name = new_name
                await self._send_ws_all(entry, {
                    'type': 'meta',
                    'screen_id': entry.screen_id,
                    'name': entry.name,
                    'state': entry.state,
                })

    async def _send_ws_one(self, entry: ScreenEntry, ws: Any, payload: dict[str, Any]) -> bool:
        try:
            await ws.send_json(payload)
            return True
        except Exception:
            if ws in entry.ws_clients:
                entry.ws_clients.remove(ws)
            return False

    async def _send_ws_all(self, entry: ScreenEntry, payload: dict[str, Any]) -> int:
        sent = 0
        for ws in list(entry.ws_clients):
            if await self._send_ws_one(entry, ws, payload):
                sent += 1
        return sent

    # ── Scoped local media storage for `show_media` ───────────────────────────

    def register_media_bytes(self, data: bytes, content_type: str) -> str:
        media_id = secrets.token_urlsafe(18)
        item = MediaItem(media_id=media_id, data=data, content_type=content_type, created_at=time.time())
        with self._media_lock:
            self._media[media_id] = item
            while len(self._media) > MAX_MEDIA_ITEMS:
                self._media.popitem(last=False)
        return media_id

    def register_media_file(self, path: pathlib.Path, content_type: str) -> str:
        media_id = secrets.token_urlsafe(18)
        item = MediaItem(
            media_id=media_id,
            data=None,
            content_type=content_type,
            created_at=time.time(),
            file_path=path,
        )
        with self._media_lock:
            self._media[media_id] = item
            while len(self._media) > MAX_MEDIA_ITEMS:
                self._media.popitem(last=False)
        return media_id

    def get_media(self, media_id: str) -> MediaItem | None:
        with self._media_lock:
            return self._media.get(media_id)

    # ── Card / LLM tool actions ───────────────────────────────────────────────

    async def list_screens(self) -> dict[str, Any]:
        self._prune_stale()
        screens = [
            e.public_dict()
            for e in sorted(self._screens.values(), key=lambda s: (s.state != 'connected', s.name.lower(), s.screen_id))
        ]
        connected_count = sum(1 for s in screens if s['state'] == 'connected')
        return {
            'ok': True,
            'screens': screens,
            'connected_count': connected_count,
            'total_count': len(screens),
        }

    async def connect(
        self,
        screen_id: str = '',
        *,
        name: str = '',
        timeout_s: float = CONNECT_WAIT_DEFAULT_S,
    ) -> dict[str, Any]:
        if not self._started:
            return _stopped_error()
        target_key = (screen_id or name or '').strip()
        if not target_key:
            listing = await self.list_screens()
            return {
                'ok': False,
                'error': 'screen_id_required',
                'message': '请指定要连接的 screen_id 或屏幕名称（先调用 list_screens 查看在线屏幕，或扫码获取 screen_id）',
                'available_screens': listing['screens'],
            }

        entry, reason = self._find_screen(target_key)
        if entry is None:
            listing = await self.list_screens()
            msg = (
                f'有多个同名屏幕 "{target_key}"，请改用具体的 screen_id'
                if reason == 'ambiguous_name'
                else f'未找到在线屏幕 "{target_key}"'
            )
            return {
                'ok': False,
                'error': reason,
                'message': msg,
                'available_screens': listing['screens'],
            }

        if entry.mode == 'web':
            if not entry.ws_clients:
                return {
                    'ok': False,
                    'error': 'viewer_offline',
                    'message': f'网页屏幕 "{entry.name}" 已离线',
                }
            entry.state = 'connected'
            entry.connected_at = time.time()
            entry.current_scene = {'kind': 'ready', 'title': f'已连接到 {entry.name}', 'ts': time.time()}
            await self._send_ws_all(entry, {
                'type': 'connected',
                'screen_id': entry.screen_id,
                'name': entry.name,
                'scene': entry.current_scene,
            })
            return {
                'ok': True,
                'action': 'connect',
                'screen_id': entry.screen_id,
                'name': entry.name,
                'mode': entry.mode,
                'state': entry.state,
            }

        # PC standby agent mode: launch isolated fullscreen browser window on PC.
        if not entry.agent_connected:
            return {
                'ok': False,
                'error': 'agent_offline',
                'message': f'电脑待机代理 "{entry.name}" 当前离线',
            }

        if entry.state == 'connected' and entry.ws_clients:
            return {
                'ok': True,
                'action': 'connect',
                'screen_id': entry.screen_id,
                'name': entry.name,
                'mode': entry.mode,
                'state': 'connected',
                'browser_ready': True,
                'already_connected': True,
            }

        entry.display_token = secrets.token_urlsafe(24)
        entry.last_error = ''
        entry.ws_ready_event.clear()
        entry.state = 'connecting'
        entry.current_scene = {'kind': 'ready', 'title': f'已连接到 {entry.name}', 'ts': time.time()}

        query = urlencode({
            'screen_id': entry.screen_id,
            'token': entry.display_token,
            'autoclose': '1',
        })
        await entry.agent_cmd_queue.put({
            'cmd': 'open',
            'screen_id': entry.screen_id,
            'path': f'/screen?{query}',
        })

        wait = max(0.2, min(float(timeout_s), 20.0))
        try:
            await asyncio.wait_for(entry.ws_ready_event.wait(), timeout=wait)
        except asyncio.TimeoutError:
            return {
                'ok': True,
                'action': 'connect',
                'screen_id': entry.screen_id,
                'name': entry.name,
                'mode': entry.mode,
                'state': entry.state,
                'browser_ready': False,
                'warning': '已通知目标电脑弹出全屏窗口，浏览器仍在启动中，请稍候 1–2 秒后再展示内容',
            }

        if entry.last_error:
            return {
                'ok': False,
                'error': 'browser_launch_failed',
                'screen_id': entry.screen_id,
                'name': entry.name,
                'message': entry.last_error,
            }

        entry.state = 'connected'
        entry.connected_at = time.time()
        await self._send_ws_all(entry, {
            'type': 'connected',
            'screen_id': entry.screen_id,
            'name': entry.name,
            'scene': entry.current_scene,
        })
        return {
            'ok': True,
            'action': 'connect',
            'screen_id': entry.screen_id,
            'name': entry.name,
            'mode': entry.mode,
            'state': 'connected',
            'browser_ready': True,
        }

    async def disconnect(self, screen_id: str = '', *, name: str = '') -> dict[str, Any]:
        self._prune_stale()
        target_key = (screen_id or name or '').strip()

        if target_key:
            entry, reason = self._find_screen(target_key)
            if entry is None:
                return {
                    'ok': False,
                    'error': reason,
                    'message': f'未找到在线屏幕 "{target_key}"',
                }
            targets = [entry]
        else:
            targets = [
                e for e in self._screens.values()
                if e.state in ('connected', 'connecting')
            ]

        disconnected = []
        for entry in targets:
            autoclose = entry.mode == 'pc_agent'
            await self._send_ws_all(entry, {
                'type': 'disconnected',
                'screen_id': entry.screen_id,
                'autoclose': autoclose,
            })
            if entry.mode == 'pc_agent' and entry.agent_connected:
                await entry.agent_cmd_queue.put({
                    'cmd': 'close',
                    'screen_id': entry.screen_id,
                })
            entry.state = 'standby'
            entry.current_scene = None
            entry.draw_pools.clear()
            entry.rps_score = {'robot': 0, 'player': 0, 'draw': 0}
            entry.ws_ready_event.clear()
            disconnected.append({'screen_id': entry.screen_id, 'name': entry.name, 'mode': entry.mode})

        return {
            'ok': True,
            'action': 'disconnect',
            'disconnected': disconnected,
            'count': len(disconnected),
        }

    def _resolve_connected_target(self, screen_id: str = '', name: str = '') -> tuple[ScreenEntry | None, dict[str, Any] | None]:
        if not self._started:
            return None, _stopped_error()
        self._prune_stale()
        target_key = (screen_id or name or '').strip()
        if target_key:
            entry, reason = self._find_screen(target_key)
            if entry is None:
                return None, {
                    'ok': False,
                    'error': reason,
                    'message': f'未找到在线屏幕 "{target_key}"',
                    'available_screens': [e.public_dict() for e in self._screens.values()],
                }
            if entry.state != 'connected':
                return None, {
                    'ok': False,
                    'error': 'screen_not_connected',
                    'screen_id': entry.screen_id,
                    'state': entry.state,
                    'message': f'屏幕 "{entry.name}" ({entry.screen_id}) 当前状态为 {entry.state}，请先调用 connect 连接后再展示',
                }
            return entry, None

        connected = [e for e in self._screens.values() if e.state == 'connected']
        if len(connected) == 1:
            return connected[0], None
        if len(connected) == 0:
            return None, {
                'ok': False,
                'error': 'no_screen_connected',
                'message': '当前没有已连接的屏幕，请先调用 list_screens 查看在线屏幕并主动调用 connect 连接',
                'available_screens': [e.public_dict() for e in self._screens.values()],
            }
        return None, {
            'ok': False,
            'error': 'multiple_screens_connected',
            'message': '当前同时连接了多块屏幕，请指定 screen_id',
            'connected_screens': [e.public_dict() for e in connected],
        }

    async def _push_scene(self, entry: ScreenEntry, scene: dict[str, Any]) -> int:
        entry.current_scene = scene
        return await self._send_ws_all(entry, {
            'type': 'scene',
            'screen_id': entry.screen_id,
            'scene': scene,
        })

    async def roll_dice(self, args: dict[str, Any]) -> dict[str, Any]:
        entry, err = self._resolve_connected_target(args.get('screen_id', ''), args.get('name', ''))
        if err:
            return err

        try:
            count = int(args.get('count', 1))
            sides = int(args.get('sides', 6))
            duration_ms = int(args.get('duration_ms', 2200))
        except (TypeError, ValueError):
            return {'ok': False, 'error': 'invalid_arguments', 'message': 'count/sides/duration_ms 必须是整数'}

        if not (1 <= count <= 6):
            return {'ok': False, 'error': 'invalid_count', 'message': 'count 必须在 1 到 6 之间'}
        if not (2 <= sides <= 100):
            return {'ok': False, 'error': 'invalid_sides', 'message': 'sides 必须在 2 到 100 之间'}
        duration_ms = max(600, min(duration_ms, 6000))
        title = _clean_text(args.get('title'), 120) or '掷骰子'

        values = [1 + secrets.randbelow(sides) for _ in range(count)]
        total = sum(values)
        scene = {
            'kind': 'dice',
            'title': title,
            'values': values,
            'total': total,
            'sides': sides,
            'duration_ms': duration_ms,
            'ts': time.time(),
        }
        await self._push_scene(entry, scene)
        return {
            'ok': True,
            'action': 'roll_dice',
            'screen_id': entry.screen_id,
            'name': entry.name,
            'values': values,
            'total': total,
            'sides': sides,
            'duration_ms': duration_ms,
        }

    async def rps(self, args: dict[str, Any]) -> dict[str, Any]:
        entry, err = self._resolve_connected_target(args.get('screen_id', ''), args.get('name', ''))
        if err:
            return err

        if args.get('reset_score'):
            entry.rps_score = {'robot': 0, 'player': 0, 'draw': 0}

        raw_move = _clean_text(args.get('move'), 20).lower()
        if raw_move:
            move = _RPS_ALIASES.get(raw_move)
            if not move:
                return {'ok': False, 'error': 'invalid_move', 'message': 'move 必须是 rock/paper/scissors（或 石头/剪刀/布）'}
        else:
            move = secrets.choice(('rock', 'paper', 'scissors'))

        raw_player = _clean_text(args.get('player_move'), 20).lower()
        player_move = None
        outcome = None
        if raw_player:
            player_move = _RPS_ALIASES.get(raw_player)
            if not player_move:
                return {'ok': False, 'error': 'invalid_player_move', 'message': 'player_move 必须是 rock/paper/scissors（或 石头/剪刀/布）'}
            if move == player_move:
                outcome = 'draw'
                entry.rps_score['draw'] += 1
            elif _RPS_BEATS[move] == player_move:
                outcome = 'robot_win'
                entry.rps_score['robot'] += 1
            else:
                outcome = 'player_win'
                entry.rps_score['player'] += 1

        try:
            countdown_ms = int(args.get('countdown_ms', 1800))
        except (TypeError, ValueError):
            countdown_ms = 1800
        countdown_ms = max(0, min(countdown_ms, 5000))
        title = _clean_text(args.get('title'), 120) or '石头剪刀布'

        scene = {
            'kind': 'rps',
            'title': title,
            'move': move,
            'move_zh': _RPS_LABELS_ZH[move],
            'player_move': player_move,
            'player_move_zh': _RPS_LABELS_ZH[player_move] if player_move else None,
            'outcome': outcome,
            'score': dict(entry.rps_score),
            'countdown_ms': countdown_ms,
            'ts': time.time(),
        }
        await self._push_scene(entry, scene)
        return {
            'ok': True,
            'action': 'rps',
            'screen_id': entry.screen_id,
            'name': entry.name,
            'move': move,
            'move_zh': _RPS_LABELS_ZH[move],
            'player_move': player_move,
            'outcome': outcome,
            'score': dict(entry.rps_score),
            'countdown_ms': countdown_ms,
        }

    async def draw(self, args: dict[str, Any]) -> dict[str, Any]:
        entry, err = self._resolve_connected_target(args.get('screen_id', ''), args.get('name', ''))
        if err:
            return err

        try:
            count = int(args.get('count', 1))
            duration_ms = int(args.get('duration_ms', 3000))
        except (TypeError, ValueError):
            return {'ok': False, 'error': 'invalid_arguments', 'message': 'count/duration_ms 必须是整数'}

        if not (1 <= count <= 20):
            return {'ok': False, 'error': 'invalid_count', 'message': 'count 必须在 1 到 20 之间'}
        duration_ms = max(800, min(duration_ms, 8000))

        no_repeat = bool(args.get('no_repeat', False))
        reset_pool = bool(args.get('reset_pool', False))
        pool_name = _clean_text(args.get('pool_name'), 40) or 'default'
        title = _clean_text(args.get('title'), 120) or '幸运抽取'

        raw_items = args.get('items')
        remaining: int | None = None

        if isinstance(raw_items, str):
            text_items = raw_items.strip()
            if not text_items:
                raw_items = None
            elif text_items.startswith('['):
                try:
                    parsed_items = json.loads(text_items)
                    raw_items = parsed_items if isinstance(parsed_items, list) else []
                except Exception:
                    raw_items = [p.strip() for p in re.split(r'[,，、;\n]+', text_items) if p.strip()]
            else:
                raw_items = [p.strip() for p in re.split(r'[,，、;\n]+', text_items) if p.strip()]

        if raw_items is not None:
            if not isinstance(raw_items, list) or not raw_items:
                return {'ok': False, 'error': 'invalid_items', 'message': 'items 必须是非空数组'}
            if len(raw_items) > MAX_DRAW_ITEMS:
                return {'ok': False, 'error': 'too_many_items', 'message': f'items 最多支持 {MAX_DRAW_ITEMS} 项'}
            candidates = [_clean_text(x, 80) for x in raw_items if _clean_text(x, 80)]
            if not candidates:
                return {'ok': False, 'error': 'invalid_items', 'message': 'items 中没有有效内容'}

            if no_repeat:
                if reset_pool or pool_name not in entry.draw_pools:
                    entry.draw_pools[pool_name] = list(candidates)
                pool = entry.draw_pools[pool_name]
                if len(pool) < count:
                    return {
                        'ok': False,
                        'error': 'pool_exhausted',
                        'message': f'奖池 "{pool_name}" 仅剩 {len(pool)} 项，不足抽取 {count} 项（可传 reset_pool=true 重置）',
                        'remaining': len(pool),
                    }
                winners = []
                for _ in range(count):
                    idx = secrets.randbelow(len(pool))
                    winners.append(pool.pop(idx))
                remaining = len(pool)
            else:
                if count <= len(candidates):
                    pool_copy = list(candidates)
                    winners = [pool_copy.pop(secrets.randbelow(len(pool_copy))) for _ in range(count)]
                else:
                    winners = [secrets.choice(candidates) for _ in range(count)]

            reel_samples = candidates[:40]
            mode_label = 'items'
        else:
            try:
                lo = int(args.get('min', 1))
                hi = int(args.get('max', 100))
            except (TypeError, ValueError):
                return {'ok': False, 'error': 'invalid_range', 'message': 'min/max 必须是整数'}
            if lo > hi:
                return {'ok': False, 'error': 'invalid_range', 'message': 'min 不能大于 max'}
            span = hi - lo + 1
            if span > MAX_DRAW_OPEN_RANGE:
                return {'ok': False, 'error': 'range_too_large', 'message': f'数字区间跨度不能超过 {MAX_DRAW_OPEN_RANGE}'}

            if no_repeat:
                if span > MAX_DRAW_POOL_RANGE:
                    return {'ok': False, 'error': 'range_too_large_for_pool',
                            'message': f'不重复抽取（no_repeat=true）区间跨度不能超过 {MAX_DRAW_POOL_RANGE}'}
                if reset_pool or pool_name not in entry.draw_pools:
                    entry.draw_pools[pool_name] = list(range(lo, hi + 1))
                pool = entry.draw_pools[pool_name]
                if len(pool) < count:
                    return {
                        'ok': False,
                        'error': 'pool_exhausted',
                        'message': f'数字池 "{pool_name}" 仅剩 {len(pool)} 个，不足抽取 {count} 个（可传 reset_pool=true 重置）',
                        'remaining': len(pool),
                    }
                winners = [pool.pop(secrets.randbelow(len(pool))) for _ in range(count)]
                remaining = len(pool)
            else:
                if count <= span and span <= MAX_DRAW_POOL_RANGE:
                    chosen: list[int] = []
                    seen: set[int] = set()
                    while len(chosen) < count:
                        v = lo + secrets.randbelow(span)
                        if v not in seen:
                            seen.add(v)
                            chosen.append(v)
                    winners = chosen
                else:
                    winners = [lo + secrets.randbelow(span) for _ in range(count)]

            reel_samples = [str(lo + secrets.randbelow(span)) for _ in range(min(36, max(12, span)))]
            mode_label = 'number'

        scene = {
            'kind': 'draw',
            'mode': mode_label,
            'title': title,
            'winners': [str(w) for w in winners],
            'reel_samples': reel_samples,
            'duration_ms': duration_ms,
            'remaining': remaining,
            'ts': time.time(),
        }
        await self._push_scene(entry, scene)
        return {
            'ok': True,
            'action': 'draw',
            'screen_id': entry.screen_id,
            'name': entry.name,
            'winners': winners,
            'remaining': remaining,
            'duration_ms': duration_ms,
        }

    async def show_text(self, args: dict[str, Any]) -> dict[str, Any]:
        entry, err = self._resolve_connected_target(args.get('screen_id', ''), args.get('name', ''))
        if err:
            return err

        title = _clean_text(args.get('title'), 200)
        subtitle = _clean_text(args.get('subtitle'), 500)
        theme = _clean_text(args.get('theme'), 20).lower() or 'dark'
        if theme not in ALLOWED_THEMES:
            theme = 'dark'

        countdown_s = 0
        if args.get('countdown_s') is not None:
            try:
                countdown_s = int(args.get('countdown_s'))
            except (TypeError, ValueError):
                return {'ok': False, 'error': 'invalid_countdown', 'message': 'countdown_s 必须是整数'}
            countdown_s = max(0, min(countdown_s, 86400))

        if not title and not subtitle and countdown_s <= 0:
            return {'ok': False, 'error': 'empty_content', 'message': '请至少提供 title、subtitle 或 countdown_s'}

        now = time.time()
        scene = {
            'kind': 'text',
            'title': title,
            'subtitle': subtitle,
            'theme': theme,
            'countdown_s': countdown_s,
            'countdown_end_ms': int((now + countdown_s) * 1000) if countdown_s > 0 else None,
            'ts': now,
        }
        await self._push_scene(entry, scene)
        return {
            'ok': True,
            'action': 'show_text',
            'screen_id': entry.screen_id,
            'name': entry.name,
            'title': title,
            'countdown_s': countdown_s,
        }

    async def show_media(self, args: dict[str, Any]) -> dict[str, Any]:
        entry, err = self._resolve_connected_target(args.get('screen_id', ''), args.get('name', ''))
        if err:
            return err

        title = _clean_text(args.get('title'), 160)
        caption = _clean_text(args.get('caption'), 300)
        qr_text = _clean_text(args.get('qr_text'), 1000)
        media_file = _clean_text(args.get('media_file'), 500)
        media_url_arg = _clean_text(args.get('media_url'), 2000)
        image_url = _clean_text(args.get('image_url'), 2000)
        image_path = _clean_text(args.get('image_path'), 500)

        media_url = ''
        media_type = ''
        local_path = media_file or image_path
        remote_url = media_url_arg or image_url
        if not local_path and remote_url:
            is_local_path = remote_url.startswith('/') or (
                os.name == 'nt'
                and len(remote_url) >= 3
                and remote_url[0].isalpha()
                and remote_url[1] == ':'
                and remote_url[2] in ('\\', '/')
            )
            if is_local_path:
                local_path = remote_url
                remote_url = ''

        if local_path:
            resolved, path_err = await asyncio.to_thread(_is_allowed_local_media, local_path)
            if path_err or resolved is None:
                return {'ok': False, 'error': 'invalid_image_path', 'message': path_err}
            ext = resolved.suffix.lower()
            media_type = 'video' if ext in ALLOWED_VIDEO_EXTS else 'image'
            ctype = mimetypes.guess_type(str(resolved))[0] or _MEDIA_MIME_FALLBACKS.get(ext, 'application/octet-stream')
            if media_type == 'video':
                media_id = self.register_media_file(resolved, ctype)
            else:
                data = await asyncio.to_thread(resolved.read_bytes)
                media_id = self.register_media_bytes(data, ctype)
            media_url = f'/screen/media/{media_id}'
        elif remote_url:
            if not _is_safe_http_url(remote_url):
                return {'ok': False, 'error': 'invalid_image_url', 'message': 'media_url 必须以 http://、https:// 或 /work、/tmp 本地路径开头'}
            ext = pathlib.Path(urlparse(remote_url).path).suffix.lower()
            media_type = 'video' if ext in ALLOWED_VIDEO_EXTS else 'image'
            media_url = remote_url

        if not media_url and not qr_text:
            return {'ok': False, 'error': 'empty_media', 'message': '请提供 media_file、media_url 或 qr_text'}

        scene = {
            'kind': 'media',
            'title': title,
            'caption': caption,
            'media_type': media_type or None,
            'media_url': media_url or None,
            'image_url': media_url if media_type == 'image' else None,
            'video_url': media_url if media_type == 'video' else None,
            'qr_text': qr_text or None,
            'ts': time.time(),
        }
        await self._push_scene(entry, scene)
        return {
            'ok': True,
            'action': 'show_media',
            'screen_id': entry.screen_id,
            'name': entry.name,
            'media_type': media_type or None,
            'has_image': media_type == 'image',
            'has_video': media_type == 'video',
            'has_qr': bool(qr_text),
        }

    async def clear(self, args: dict[str, Any]) -> dict[str, Any]:
        entry, err = self._resolve_connected_target(args.get('screen_id', ''), args.get('name', ''))
        if err:
            return err

        scene = {'kind': 'ready', 'title': f'已连接到 {entry.name}', 'ts': time.time()}
        await self._push_scene(entry, scene)
        return {
            'ok': True,
            'action': 'clear',
            'screen_id': entry.screen_id,
            'name': entry.name,
        }

    async def detect_for_dialog(self) -> dict[str, Any]:
        """Respond to the config dialog's `x-options-action` refresh button."""
        listing = await self.list_screens()
        code = await self.get_effective_pair_code()
        sec = await self.get_security_metadata()
        screens = listing['screens']
        if screens:
            summary = '、'.join(
                f"{s['name']}({s['screen_id']}, {'已连接' if s['state'] == 'connected' else '待机'})"
                for s in screens
            )
            screen_help = f'当前在线屏幕（{len(screens)} 台）：{summary}'
        else:
            screen_help = '当前无在线屏幕。在目标电脑打开上方「PC 隐形待机接入」下载并运行脚本一次即可上线。'

        if code:
            code_help = f'当前生效配对码：{code}（仅限屏幕只读展示，不是机器人 ACCESS_TOKEN）'
        else:
            code_help = '当前未启用配对码，同局域网屏幕可直接接入。'

        cert_sha256 = sec.get('cert_sha256', '')
        if cert_sha256:
            code_help += f'\nHTTPS 证书指纹（SHA-256）：{cert_sha256}'

        return {
            'help': {
                'screen_access': screen_help,
                'pair_code': code_help,
            },
            'screens': screens,
            'cert_sha256': cert_sha256,
            'cert_spki_sha256': sec.get('cert_spki_sha256', ''),
        }

    async def dispatch(self, action: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(args or {})
        act = (action or 'info').strip()

        if act == 'start':
            self._started = True
            listing = await self.list_screens()
            return {'state': 'running', 'online_screens': listing['total_count'],
                    'connected_screens': listing['connected_count']}
        if act == 'stop':
            self._started = False
            res = await self.disconnect()
            return {'state': 'idle', 'disconnected': res['disconnected']}
        if act == 'config':
            if 'pair_code' in args:
                new_code = _clean_text(args.get('pair_code'), 64)
                self._pair_code_override = None
                await asyncio.to_thread(_save_configured_pair_code_sync, new_code)
            return {'ok': True, 'state': 'running' if self._started else 'idle'}
        if act == 'info':
            listing = await self.list_screens()
            code = await self.get_effective_pair_code()
            return {
                'state': 'running' if self._started else 'idle',
                'screens': listing['screens'],
                'connected_count': listing['connected_count'],
                'total_count': listing['total_count'],
                'pair_code_required': bool(code),
            }
        if act == 'detect':
            return await self.detect_for_dialog()
        if act == 'list_screens':
            return await self.list_screens()
        if act == 'connect':
            raw_timeout = args.get('timeout_s')
            try:
                timeout_s = CONNECT_WAIT_DEFAULT_S if raw_timeout is None else float(raw_timeout)
            except (TypeError, ValueError):
                timeout_s = CONNECT_WAIT_DEFAULT_S
            return await self.connect(
                args.get('screen_id', ''),
                name=args.get('name', ''),
                timeout_s=timeout_s,
            )
        if act == 'disconnect':
            return await self.disconnect(
                args.get('screen_id', ''),
                name=args.get('name', ''),
            )
        if act == 'roll_dice':
            return await self.roll_dice(args)
        if act == 'rps':
            return await self.rps(args)
        if act == 'draw':
            return await self.draw(args)
        if act == 'show_text':
            return await self.show_text(args)
        if act == 'show_media':
            return await self.show_media(args)
        if act == 'clear':
            return await self.clear(args)
        return {'ok': False, 'error': 'unknown_action', 'message': f'未知动作: {act}'}


hub = ScreenHub()


def tool_definition() -> dict[str, Any]:
    """MCP tool schema registered under the internal `agentcore` MCP."""
    return {
        'name': 'remote_screen',
        'type': 'actuator',
        'description': (
            '连接并控制外部屏幕（电脑屏幕 / 网页大屏）进行可视化互动展示：掷骰子、石头剪刀布、'
            '抽数字/抽奖、大字公告与倒计时、图片/视频与二维码。'
            '必须先通过 list_screens 查看在线屏幕（或用 barcode 扫描 motus-screen:<id> 二维码），'
            '再调用 connect 连接指定屏幕；展示结束后调用 disconnect 释放屏幕（PC 端自动关闭全屏窗口）。'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {
                    'type': 'string',
                    'enum': [
                        'list_screens',
                        'connect',
                        'disconnect',
                        'roll_dice',
                        'rps',
                        'draw',
                        'show_text',
                        'show_media',
                        'clear',
                    ],
                    'description': 'Action to perform',
                },
                'screen_id': {
                    'type': 'string',
                    'description': '屏幕 ID、名称或扫码结果（motus-screen:<id>）',
                },
                'count': {
                    'type': 'integer',
                    'minimum': 1,
                    'maximum': 20,
                    'description': '个数（骰子 1–6 / 抽奖 1–20，默认 1）',
                },
                'move': {
                    'type': 'string',
                    'enum': ['', 'rock', 'paper', 'scissors'],
                    'description': 'Robot move (leave blank for random)',
                },
                'player_move': {
                    'type': 'string',
                    'enum': ['', 'rock', 'paper', 'scissors'],
                    'description': 'Player move (optional, enables scoring)',
                },
                'min': {
                    'type': 'integer',
                    'description': '数字下限（默认 1）',
                },
                'max': {
                    'type': 'integer',
                    'description': '数字上限（默认 100）',
                },
                'items': {
                    'type': 'array',
                    'items': {'type': 'string'},
                    'description': '候选名单（逗号分隔或数组；填写后按名单抽奖）',
                },
                'no_repeat': {
                    'type': 'boolean',
                    'description': '不重复抽取（true / false）',
                },
                'title': {
                    'type': 'string',
                    'description': '画面标题',
                },
                'subtitle': {
                    'type': 'string',
                    'description': '副标题或正文（可选）',
                },
                'countdown_s': {
                    'type': 'integer',
                    'minimum': 0,
                    'maximum': 86400,
                    'description': '倒计时秒数（可选）',
                },
                'media_file': {
                    'type': 'string',
                    'format': 'file',
                    'accept': 'image/*,video/*',
                    'description': 'Upload local image or video (or specify robot /work or /tmp file path)',
                },
                'media_url': {
                    'type': 'string',
                    'description': 'Image/video HTTP(S) URL or robot local file path (/work or /tmp)',
                },
                'qr_text': {
                    'type': 'string',
                    'description': '二维码内容（可选）',
                },
            },
            'required': ['action'],
            'x-action-params': {
                'list_screens': {
                    'params': [],
                    'readOnly': True,
                    'description': '查看当前在线的电脑或网页屏幕列表',
                },
                'connect': {
                    'params': ['screen_id'],
                    'required': ['screen_id'],
                    'description': '主动连接指定屏幕（可填屏幕 ID、屏幕名称或扫码结果 motus-screen:<id>）',
                },
                'disconnect': {
                    'params': [],
                    'required': [],
                    'description': '断开并释放当前已连接的屏幕（PC 端自动关闭全屏窗口）',
                },
                'roll_dice': {
                    'params': ['count'],
                    'required': [],
                    'description': '在已连接屏幕上播放掷骰子动画并返回点数',
                },
                'rps': {
                    'params': ['move', 'player_move'],
                    'required': [],
                    'description': '在已连接屏幕上播放石头剪刀布倒计时与出拳动画',
                },
                'draw': {
                    'params': ['min', 'max', 'items', 'count', 'no_repeat'],
                    'required': [],
                    'description': '在已连接屏幕上抽取幸运数字或从名单抽奖',
                },
                'show_text': {
                    'params': ['title', 'subtitle', 'countdown_s'],
                    'required': [],
                    'description': '在已连接屏幕上显示大字公告或倒计时',
                },
                'show_media': {
                    'params': ['media_file', 'media_url', 'qr_text', 'title'],
                    'required': [],
                    'description': '在已连接屏幕上展示图片、视频或大尺寸二维码',
                },
                'clear': {
                    'params': [],
                    'required': [],
                    'description': '清空当前大屏画面并保持连接',
                },
            },
        },
        'configSchema': {
            'type': 'object',
            'properties': {
                'screen_access': {
                    'type': 'string',
                    'format': 'qr',
                    'title': '接入屏幕',
                    'description': '扫码或在目标设备打开链接，把电脑、平板或电视接入为机器人大屏。',
                    'x-qr-options': [
                        {'label': '电脑隐形待机', 'url': '{origin}/screen/setup'},
                        {'label': '平板/电视网页', 'url': '{origin}/screen'},
                    ],
                },
                'pair_code': {
                    'type': 'string',
                    'title': '配对码（可选）',
                    'format': 'password',
                    'x-sensitive': True,
                    'scope': 'shared',
                    'x-options-action': 'detect',
                    'x-options-action-label': '刷新在线屏幕',
                    'description': '留空按默认策略；点右侧按钮查看在线屏幕、生效配对码和证书指纹。',
                },
            },
        },
    }
