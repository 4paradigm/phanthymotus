"""Shared ACP transport for actuator completion callbacks.

AGENT_CORE_URL must be a loopback host (localhost / 127.0.0.1 / ::1): only
then is Agent Core's self-signed certificate accepted below. A LAN hostname
fails the TLS handshake and burns the whole ACP timeout instead of failing
fast with a readable cause.
"""
import json
import os
import ssl
import urllib.request
from urllib.parse import urlsplit


def post_completion(payload, timeout=2):
    url = os.environ.get("AGENT_CORE_URL", "https://localhost:15678")
    context = ssl.create_default_context()
    if urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1"):
        # Agent Core uses a self-signed certificate on loopback.
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url.rstrip("/") + "/api/acp/complete",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout, context=context) as response:
        response.read()
