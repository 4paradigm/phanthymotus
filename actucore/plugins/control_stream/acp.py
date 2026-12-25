"""Shared ACP completion callback helper for ActuCore cards.

Synchronous loopback POST to Agent Core ``/api/acp/complete``; callers invoke
it on a daemon thread so a transient HTTP delay never stalls the 50 Hz control
loop. Kept inside ``actucore/plugins/control_stream`` so ActuCore plugins share
one helper without adding Dockerfile cross-directory copy entries.
"""

from __future__ import annotations

import json
import logging
import os
import ssl
import time
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)

_TLS: ssl.SSLContext | None = None
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _get_tls_context(url: str) -> ssl.SSLContext | None:
    """Relax TLS verification ONLY for loopback Agent Core /api/acp/complete self-signed certs."""
    global _TLS
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        return None
    if _TLS is None:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        _TLS = ctx
    return _TLS


def post_acp_complete(
    tool: str,
    action_id: str,
    status: str,
    result: dict,
    *,
    timeout_s: float = 5.0,
) -> None:
    """POST an ACP completion event to Agent Core ``/api/acp/complete``."""
    url = os.environ.get("AGENT_CORE_URL", "https://localhost:15678").rstrip("/")
    payload = json.dumps(
        {
            "action_id": action_id,
            "status": status,
            "result": result,
            "tool": tool,
            "ts": time.time(),
        }
    ).encode()
    req = urllib.request.Request(
        f"{url}/api/acp/complete",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        urllib.request.urlopen(req, timeout=timeout_s, context=_get_tls_context(url)).read()
        log.info("%s ACP %s: %s", tool, status, result.get("reason", ""))
    except Exception as error:  # noqa: BLE001
        log.warning("%s ACP callback failed (%s): %s", tool, status, error)
