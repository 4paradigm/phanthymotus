"""Dashboard session bookkeeping shared by the platforms' QR onboarding flows.

QQ and WeCom hand the operator a QR code, poll the vendor until it is scanned,
then write the credentials the scan produced. Only that middle step differs, so
only `_run` belongs to a platform: the session record, the TTL sweep, the
concurrency caps and the lookup live here once.
"""

import asyncio
import base64
import secrets
import time
from dataclasses import dataclass, field

import qrcode
from qrcode.image.svg import SvgPathImage

TTL = 300
_MAX_SESSIONS = 64
_MAX_ACTIVE = 4


def qr_data_url(url):
    """Render a scan URL as an inline SVG data URL for the Dashboard."""
    return ('data:image/svg+xml;base64,'
            + base64.b64encode(qrcode.make(url, image_factory=SvgPathImage).to_string()).decode('ascii'))


@dataclass
class Session:
    id: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    created: float = field(default_factory=time.monotonic)
    state: str = 'starting'
    qr: str = ''
    channel_id: str = ''
    task: asyncio.Task | None = None

    def snapshot(self):
        return {'session_id': self.id, 'status': self.state,
                'qr_data_url': self.qr, 'channel_id': self.channel_id}

    def cancel(self):
        if self.state in ('starting', 'waiting'):
            self.state = 'cancelled'
            self.qr = ''
            if self.task is not None:
                self.task.cancel()


def active(session):
    return session.task is None or not session.task.done()


def reserve(sessions, build, run):
    """Sweep finished sessions, enforce the caps, and start one. None when full."""
    now = time.monotonic()
    for key, session in list(sessions.items()):
        if not active(session) and (session.state == 'cancelled' or now - session.created > TTL * 3):
            del sessions[key]
    if len(sessions) >= _MAX_SESSIONS or sum(active(s) for s in sessions.values()) >= _MAX_ACTIVE:
        return None
    session = build()
    sessions[session.id] = session
    session.task = asyncio.create_task(run(session))
    return session


def get(sessions, session_id):
    """A session stays addressable for 3x its TTL so the Dashboard can read the outcome."""
    session = sessions.get(session_id)
    return session if session and time.monotonic() - session.created <= TTL * 3 else None
