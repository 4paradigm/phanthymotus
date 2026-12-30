"""Single-use cryptographic payment grant issuer and canonical quote hashing.

The quote hash formula here MUST stay byte-for-byte identical to
`phanthymotus-driver/common/payment_grant.py`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import pathlib
import secrets
import threading
import time
import uuid
from typing import Any

try:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519
    _HAS_CRYPTO = True
except ImportError:
    _HAS_CRYPTO = False


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def compute_quote_hash(
    *,
    currency: str,
    machine_ref: str,
    items_priced: list[dict[str, Any]],
    total_fen: int,
    canonical_request: dict[str, Any],
) -> str:
    """Compute canonical SHA-256 digest binding order items, locked prices, and frozen request."""
    normalized_items = [
        {
            'item_key': str(it['item_key']),
            'sku_id': str(it['sku_id']),
            'qty': int(it['qty']),
            'unit_price_fen': int(it['unit_price_fen']),
            'subtotal_fen': int(it.get('subtotal_fen', int(it['unit_price_fen']) * int(it['qty']))),
        }
        for it in items_priced
    ]
    payload = {
        'v': 1,
        'currency': str(currency),
        'machine_ref': str(machine_ref),
        'items_priced': normalized_items,
        'total_fen': int(total_fen),
        'canonical_request': canonical_request,
    }
    return 'sha256:' + hashlib.sha256(canonical_json(payload)).hexdigest()


def grant_signing_bytes(grant_body: dict[str, Any]) -> bytes:
    """Canonical bytes covered by the grant signature (all fields except 'sig')."""
    body = {k: v for k, v in grant_body.items() if k != 'sig'}
    return canonical_json(body)


def _default_commerce_dir() -> pathlib.Path:
    env_dir = os.environ.get('COMMERCE_DATA_DIR', '').strip()
    if env_dir:
        return pathlib.Path(env_dir)
    prod = pathlib.Path('/opt/phanthy-motus/data/commerce')
    if prod.exists() or os.access('/opt/phanthy-motus/data', os.W_OK):
        return prod
    return pathlib.Path('./resource/commerce').resolve()


class GrantIssuer:
    """Issues short-lived, single-use signed `_payment_grant` tokens for paid fulfillment.

    Uses Ed25519 asymmetric signing when `cryptography` is installed (Core holds the
    private key; drivers only need the read-only public key), or HMAC-SHA256 when
    explicitly selected via `MOTUS_PAYMENT_GRANT_ALG=hmac-sha256` / `MOTUS_PAYMENT_GRANT_HMAC_KEY`
    or when `cryptography` is unavailable.
    """

    def __init__(self, data_dir: pathlib.Path | str | None = None):
        self._data_dir = pathlib.Path(data_dir) if data_dir else None
        self._lock = threading.RLock()
        self._alg: str | None = None
        self._ed_priv: Any = None
        self._ed_pub_b64: str = ''
        self._hmac_key: bytes = b''

    def _dir(self) -> pathlib.Path:
        d = self._data_dir or _default_commerce_dir()
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _private_dir(self) -> pathlib.Path:
        p = self._dir() / 'private'
        p.mkdir(parents=True, exist_ok=True)
        os.chmod(p, 0o700)
        return p

    @staticmethod
    def _write_secret_0600(path: pathlib.Path, content: str) -> None:
        """Atomically create/overwrite a signing key with 0600 permissions (no 0644 race window)."""
        fd = os.open(str(path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        owned = True
        try:
            os.fchmod(fd, 0o600)
            owned = False
            with os.fdopen(fd, 'w', encoding='utf-8') as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            if owned:
                os.close(fd)
            raise

    def _ensure_keys(self) -> str:
        with self._lock:
            if self._alg is not None:
                return self._alg

            requested_alg = os.environ.get('MOTUS_PAYMENT_GRANT_ALG', '').strip().lower()
            env_hmac = os.environ.get('MOTUS_PAYMENT_GRANT_HMAC_KEY', '').strip()

            # Require explicit MOTUS_PAYMENT_GRANT_ALG=hmac-sha256 opt-in so a stray env var
            # or missing cryptography package can never silently downgrade from Ed25519 to symmetric HMAC.
            if requested_alg == 'hmac-sha256':
                self._alg = 'hmac-sha256'
                if env_hmac:
                    self._hmac_key = env_hmac.encode('utf-8')
                else:
                    # Dev-only symmetric fallback: store inside 0700 commerce/private/ (NEVER commerce/public/).
                    key_path = self._private_dir() / 'grant_hmac.key'
                    legacy_hmac = self._dir() / 'grant_hmac.key'
                    if key_path.exists():
                        self._hmac_key = key_path.read_text(encoding='utf-8').strip().encode('utf-8')
                    elif legacy_hmac.exists():
                        self._hmac_key = legacy_hmac.read_text(encoding='utf-8').strip().encode('utf-8')
                    else:
                        raw_hex = secrets.token_hex(32)
                        self._write_secret_0600(key_path, raw_hex + '\n')
                        self._hmac_key = raw_hex.encode('utf-8')
                print(
                    '[commerce/grant] WARNING: payment grant signing is explicitly configured '
                    'to symmetric hmac-sha256 (dev-only). Use Ed25519 in production.'
                )
                return self._alg

            if not _HAS_CRYPTO:
                raise RuntimeError(
                    'Ed25519 payment grant signing requires the `cryptography` package. '
                    'Install `cryptography>=43.0` (production) or explicitly set '
                    'MOTUS_PAYMENT_GRANT_ALG=hmac-sha256 for local development.'
                )
            if env_hmac:
                print(
                    '[commerce/grant] WARNING: ignoring MOTUS_PAYMENT_GRANT_HMAC_KEY because '
                    'MOTUS_PAYMENT_GRANT_ALG is not explicitly set to hmac-sha256; keeping Ed25519.'
                )

            # Ed25519 asymmetric mode: private key stays in 0700 commerce/private/ (0600 file);
            # ONLY the read-only public key is placed in commerce/public/ for driver bind-mounts.
            self._alg = 'ed25519'
            priv_path = self._private_dir() / 'grant_private.key'
            legacy_priv = self._dir() / 'grant_private.key'
            pub_dir = self._dir() / 'public'
            pub_dir.mkdir(parents=True, exist_ok=True)
            pub_path = pub_dir / 'grant_public.key'
            existing_priv = priv_path if priv_path.exists() else (legacy_priv if legacy_priv.exists() else None)
            if existing_priv is not None:
                raw_priv = base64.b64decode(existing_priv.read_text(encoding='utf-8').strip())
                self._ed_priv = ed25519.Ed25519PrivateKey.from_private_bytes(raw_priv)
            else:
                self._ed_priv = ed25519.Ed25519PrivateKey.generate()
                raw_priv = self._ed_priv.private_bytes(
                    encoding=serialization.Encoding.Raw,
                    format=serialization.PrivateFormat.Raw,
                    encryption_algorithm=serialization.NoEncryption(),
                )
                self._write_secret_0600(priv_path, base64.b64encode(raw_priv).decode('ascii') + '\n')
            raw_pub = self._ed_priv.public_key().public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            )
            self._ed_pub_b64 = base64.b64encode(raw_pub).decode('ascii')
            if not pub_path.exists() or pub_path.read_text(encoding='utf-8').strip() != self._ed_pub_b64:
                pub_path.write_text(self._ed_pub_b64 + '\n', encoding='utf-8')
                try:
                    os.chmod(pub_path, 0o644)
                except OSError:
                    pass
            return self._alg

    def public_info(self) -> dict[str, Any]:
        alg = self._ensure_keys()
        info: dict[str, Any] = {'alg': alg, 'data_dir': str(self._dir())}
        if alg == 'ed25519':
            info['public_key_b64'] = self._ed_pub_b64
            info['public_key_path'] = str(self._dir() / 'public' / 'grant_public.key')
        else:
            info['hmac_key_configured'] = bool(self._hmac_key)
            info['hmac_key_path'] = str(self._private_dir() / 'grant_hmac.key')
        return info

    def export_verification_material(self) -> dict[str, Any]:
        """For tests / same-host bootstrap: return algorithm + verifier key."""
        alg = self._ensure_keys()
        if alg == 'ed25519':
            return {'alg': 'ed25519', 'public_key_b64': self._ed_pub_b64}
        return {'alg': 'hmac-sha256', 'hmac_key': self._hmac_key.decode('utf-8')}

    def issue(
        self,
        *,
        order_id: str,
        mcp_id: str,
        tool: str,
        quote_hash: str,
        paid_fen: int,
        currency: str,
        fulfill_nonce: str,
        jti: str | None = None,
        ttl_s: int = 300,
        now: float | None = None,
    ) -> dict[str, Any]:
        alg = self._ensure_keys()
        iat = int(time.time() if now is None else now)
        exp = iat + max(30, int(ttl_s))
        body: dict[str, Any] = {
            'v': 1,
            'alg': alg,
            'order_id': str(order_id),
            'jti': str(jti or f'grt_{uuid.uuid4().hex}'),
            'mcp_id': str(mcp_id),
            'tool': str(tool),
            'quote_hash': str(quote_hash),
            'paid_fen': int(paid_fen),
            'currency': str(currency),
            'fulfill_nonce': str(fulfill_nonce),
            'iat': iat,
            'exp': exp,
        }
        payload = grant_signing_bytes(body)
        if alg == 'ed25519':
            sig_bytes = self._ed_priv.sign(payload)
            sig = 'ed25519:' + base64.b64encode(sig_bytes).decode('ascii')
        else:
            mac = hmac.new(self._hmac_key, payload, hashlib.sha256).hexdigest()
            sig = 'hmac-sha256:' + mac
        body['sig'] = sig
        return body


grant_issuer = GrantIssuer()
