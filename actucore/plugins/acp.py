"""Shared non-blocking ACP completion callback helper for ActuCore cards.

Used by finite-action processor cards (`navi`, `ik`, `armnavi`) to report
completion or failure to Agent Core's `/api/acp/complete` endpoint off the
control timer thread.
"""

from __future__ import annotations

import json
import logging
import os
import ssl
import time
import urllib.request

log = logging.getLogger(__name__)

DEFAULT_ACP_CALLBACK_TIMEOUT_S = 5.0


def post_acp(
    action_id: str,
    tool: str,
    status: str,
    result: dict,
    *,
    timeout_s: float = DEFAULT_ACP_CALLBACK_TIMEOUT_S,
) -> bool:
    """POST an ACP completion event to Agent Core. Returns True on HTTP success."""
    if not action_id:
        return False
    url = os.environ.get("AGENT_CORE_URL", "https://localhost:15678").rstrip("/")
    # Agent Core's local HTTPS server uses a self-signed certificate on localhost (see README_dev).
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    try:
        payload = json.dumps(
            {
                "action_id": action_id,
                "status": status,
                "result": result,
                "tool": tool,
                "ts": time.time(),
            },
            allow_nan=False,
        ).encode()
        request = urllib.request.Request(
            f"{url}/api/acp/complete",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout_s, context=context) as resp:
            resp.read()
        log.info("%s ACP %s (%s): %s", tool, status, action_id, result.get("reason"))
        return True
    except Exception as exc:          # noqa: BLE001
        log.warning("%s ACP callback failed (%s): %s", tool, action_id, exc)
        return False
