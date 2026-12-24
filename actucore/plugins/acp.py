"""Shared non-blocking ACP completion callback helper for ActuCore cards.

Used by finite-action processor cards (`navi`, `ik`, `armnavi`) to report
completion or failure to Agent Core's `/api/acp/complete` endpoint off the
control timer thread.

Note: non-finite floats (`NaN`/`Inf`) in the result payload are sanitized to
JSON `null` (`None`) so strict `allow_nan=False` serialization never drops a
completion callback; callers consuming numeric result fields should tolerate
`None`.
"""

from __future__ import annotations

import json
import logging
import math
import numbers
import os
import ssl
import time
import urllib.request

log = logging.getLogger(__name__)

DEFAULT_ACP_CALLBACK_TIMEOUT_S = 5.0


def _sanitize_json(value, *, path: str = "", dropped: list[str] | None = None):
    """Replace non-finite real numbers (Python float / numpy.floating NaN/Inf) with None
    and coerce numpy scalars to built-in Python types so `allow_nan=False` never drops an ACP completion."""
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        fval = float(value)
        if math.isfinite(fval):
            return fval
        if dropped is not None:
            dropped.append(f"{path or '<root>'}={value!r}")
        return None
    if isinstance(value, dict):
        return {
            k: _sanitize_json(v, path=f"{path}.{k}" if path else str(k), dropped=dropped)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _sanitize_json(v, path=f"{path}[{i}]", dropped=dropped)
            for i, v in enumerate(value)
        ]
    return value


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
        sanitized_fields: list[str] = []
        body = _sanitize_json(
            {
                "action_id": action_id,
                "status": status,
                "result": result,
                "tool": tool,
                "ts": time.time(),
            },
            dropped=sanitized_fields,
        )
        if sanitized_fields:
            log.warning(
                "%s ACP (%s) sanitized non-finite float(s) to null: %s",
                tool,
                action_id,
                ", ".join(sanitized_fields[:8]),
            )
        payload = json.dumps(body, allow_nan=False).encode()
        request = urllib.request.Request(
            f"{url}/api/acp/complete",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout_s, context=context) as resp:
            resp.read()
        reason = result.get("reason") if isinstance(result, dict) else None
        log.info("%s ACP %s (%s): %s", tool, status, action_id, reason)
        return True
    except Exception as exc:          # noqa: BLE001
        log.warning("%s ACP callback failed (%s): %s", tool, action_id, exc)
        return False
