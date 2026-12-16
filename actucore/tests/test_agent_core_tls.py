"""Agent Core trust policy shared by registration and navigation ACP."""
import ssl
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugins import agent_core_tls  # noqa: E402


@pytest.mark.parametrize("path", ["/api/mcp", "/api/acp/complete"])
def test_endpoint_uses_pinned_ca_and_keeps_cert_required(monkeypatch, path):
    monkeypatch.setenv("AGENT_CORE_URL", "https://localhost:15678/")
    monkeypatch.setenv("AGENT_CORE_CA_BUNDLE", "/run/certs/agent-core.pem")
    monkeypatch.setenv("AGENT_CORE_VERIFY_HOSTNAME", "0")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    def create_context(*, cafile):
        assert cafile == "/run/certs/agent-core.pem"
        return context

    monkeypatch.setattr(ssl, "create_default_context", create_context)
    assert agent_core_tls.endpoint(path) == (f"https://localhost:15678{path}", context)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is False


def test_endpoint_fails_closed_without_ca_or_https(monkeypatch):
    monkeypatch.setenv("AGENT_CORE_URL", "https://localhost:15678")
    monkeypatch.delenv("AGENT_CORE_CA_BUNDLE", raising=False)
    monkeypatch.setenv("AGENT_CORE_VERIFY_HOSTNAME", "0")
    with pytest.raises(ValueError, match="AGENT_CORE_CA_BUNDLE"):
        agent_core_tls.endpoint("/api/mcp")
    monkeypatch.setenv("AGENT_CORE_URL", "http://localhost:15678")
    with pytest.raises(ValueError, match="HTTPS"):
        agent_core_tls.endpoint("/api/mcp")
