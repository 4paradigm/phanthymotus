"""TLS shared by ActuCore registration and Agent Core completion callbacks."""

import os
import ssl
from urllib.parse import urlsplit


def endpoint(path):
    url = os.environ.get("AGENT_CORE_URL", "https://localhost:15678").rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("AGENT_CORE_URL must be an HTTPS URL")
    bundle = os.environ.get("AGENT_CORE_CA_BUNDLE") or None
    verify_hostname = os.environ.get("AGENT_CORE_VERIFY_HOSTNAME", "1") != "0"
    if not verify_hostname and not bundle:
        raise ValueError("AGENT_CORE_CA_BUNDLE is required without hostname verification")
    # A configured bundle replaces system roots. The standard local deployment
    # trusts only Core's self-signed public certificate, which has no SAN.
    context = ssl.create_default_context(cafile=bundle)
    context.check_hostname = verify_hostname
    return f"{url}{path}", context
