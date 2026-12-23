"""Shared ACP completion callback helper for ActuCore finite-action cards (`navi`, `armnavi`).

Intentionally standalone from `perception/utils/acp.py` because ActuCore ships in its own
container image without importing the `perception` package.
"""

from __future__ import annotations

import json
import logging
import os
import ssl
import time
import urllib.request

_DEFAULT_TIMEOUT_S = 10.0


def post_completion(
    action_id: str,
    status: str,
    result: dict,
    *,
    tool: str,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    logger: logging.Logger | None = None,
) -> bool:
    """POST an ACP completion event to agent-core from a background worker thread.

    Runs off the control timer thread so a slow or failing HTTP call never
    stalls the real-time command stream.
    """
    log = logger or logging.getLogger(__name__)
    url = os.environ.get("AGENT_CORE_URL", "https://localhost:15678")
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    payload = json.dumps(
        {
            "action_id": action_id,
            "status": status,
            "result": result,
            "tool": tool,
            "ts": time.time(),
        },
        ensure_ascii=False,
    ).encode()
    request = urllib.request.Request(
        f"{url}/api/acp/complete",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        urllib.request.urlopen(request, timeout=timeout_s, context=context).read()
        log.info("%s ACP %s: %s", tool, status, result.get("reason"))
        return True
    except Exception as error:  # noqa: BLE001
        log.warning("%s ACP callback failed: %s", tool, error)
        return False
