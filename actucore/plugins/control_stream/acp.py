"""Shared ACP completion callback helper for ActuCore cards.

Posts ``/api/acp/complete`` off the 50 Hz control loop thread so a transient
HTTP delay never stalls command publication or trips downstream watchdogs.
"""

from __future__ import annotations

import json
import logging
import os
import ssl
import time
import urllib.request

log = logging.getLogger(__name__)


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
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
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
        urllib.request.urlopen(req, timeout=timeout_s, context=ctx).read()
        log.info("%s ACP %s: %s", tool, status, result.get("reason", ""))
    except Exception as error:  # noqa: BLE001
        log.warning("%s ACP callback failed (%s): %s", tool, status, error)
