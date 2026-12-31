"""Production licensed payment aggregator adapter (Lakala / Allinpay / ChinaUMS / Fuiou / standard).

Uses signed HTTPS JSON transport supporting either RSA-SHA256 PEM keypairs or HMAC-SHA256 shared secrets.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

import aiohttp

from payment.adapter import (
    CloseOrderResult,
    HealthCheckResult,
    PaymentAdapter,
    ProviderConfigError,
    ProviderOperationError,
    QrOrderResult,
    QueryOrderResult,
    RefundResult,
    WebhookEvent,
    validate_https_url,
)

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    _HAS_CRYPTO = True
except ImportError:
    _HAS_CRYPTO = False


class AggregatorAdapter(PaymentAdapter):
    provider_type = 'aggregator'

    def _gateway_url(self) -> str:
        return validate_https_url(self.config.get('gateway_url', ''), 'gateway_url', required=True).rstrip('/')

    def _sign_mode(self) -> str:
        mode = str(self.config.get('sign_mode') or self.config.get('auth_mode') or 'rsa').strip().lower()
        return 'hmac' if mode == 'hmac' else 'rsa'

    def _sign_body(self, ts: str, raw_body: bytes) -> str:
        key = (self.secrets.get('mch_private_key') or '').strip()
        if not key:
            raise ProviderConfigError('mch_private_key is required')
        msg = f'{ts}.'.encode('utf-8') + raw_body
        if self._sign_mode() == 'hmac':
            return hmac.new(key.encode('utf-8'), msg, hashlib.sha256).hexdigest()
        if 'BEGIN ' not in key or not _HAS_CRYPTO:
            raise ProviderConfigError('Aggregator RSA sign_mode requires a PEM mch_private_key and cryptography')
        priv = serialization.load_pem_private_key(key.encode('utf-8'), password=None)
        return base64.b64encode(priv.sign(msg, padding.PKCS1v15(), hashes.SHA256())).decode('ascii')

    def _verify_sig(self, ts: str, raw_body: bytes, sig: str) -> None:
        msg = f'{ts}.'.encode('utf-8') + raw_body
        if self._sign_mode() == 'hmac':
            # Strictly read HMAC webhook secret from the 0600 vault (NEVER from non-secret config!).
            secret = (self.secrets.get('webhook_secret') or '').strip()
            if not secret:
                raise ProviderOperationError('Aggregator HMAC webhook_secret is not configured', code='unconfigured')
            expected = hmac.new(secret.encode('utf-8'), msg, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig.strip().lower(), expected.lower()):
                raise ProviderOperationError('Aggregator HMAC signature mismatch', code='bad_signature')
            return

        # RSA mode: strictly verify RSA-SHA256 with platform_public_key PEM; NEVER downgrade to HMAC!
        pub_key = (self.config.get('platform_public_key') or '').strip()
        if not pub_key or 'BEGIN ' not in pub_key or not _HAS_CRYPTO:
            raise ProviderOperationError(
                'Aggregator RSA platform_public_key PEM is not configured or cryptography is unavailable',
                code='unconfigured',
            )
        try:
            pub = serialization.load_pem_public_key(pub_key.encode('utf-8'))
            pub.verify(base64.b64decode(sig), msg, padding.PKCS1v15(), hashes.SHA256())
        except (InvalidSignature, ValueError, TypeError) as exc:
            raise ProviderOperationError('Aggregator RSA signature mismatch', code='bad_signature') from exc

    async def _request(self, method: str, path: str, *, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        ts = str(int(time.time()))
        raw = json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode('utf-8') if payload is not None else b''
        headers = {
            'Content-Type': 'application/json',
            'X-Vendor': str(self.config.get('vendor') or 'generic'),
            'X-App-Id': str(self.config.get('app_id') or ''),
            'X-Mch-No': str(self.config.get('mch_no') or ''),
            'X-Term-No': str(self.config.get('term_no') or ''),
            'X-Timestamp': ts,
            'X-Signature': self._sign_body(ts, raw),
        }
        timeout = aiohttp.ClientTimeout(total=15)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.request(
                    method, self._gateway_url() + path, data=raw if payload is not None else None, headers=headers,
                ) as resp:
                    text = await resp.text()
                    try:
                        data = json.loads(text) if text else {}
                    except ValueError:
                        data = {'raw': text[:500]}
                    if resp.status >= 400:
                        raise ProviderOperationError(
                            f'Aggregator {method} {path} failed ({resp.status}): {data.get("message") or data.get("error")}',
                            code=str(data.get('code') or f'http_{resp.status}'),
                            retryable=resp.status >= 500 or resp.status == 429,
                        )
                    return data if isinstance(data, dict) else {}
        except ProviderOperationError:
            raise
        except aiohttp.ClientError as exc:
            raise ProviderOperationError(f'Aggregator network error: {exc}', retryable=True) from exc

    async def create_qr_order(
        self,
        *,
        out_trade_no: str,
        amount_fen: int,
        currency: str,
        description: str,
        expires_in_s: int,
        metadata: dict[str, Any] | None = None,
    ) -> QrOrderResult:
        data = await self._request('POST', '/v1/orders', payload={
            'mch_no': self.config.get('mch_no', ''),
            'term_no': self.config.get('term_no', ''),
            'out_trade_no': out_trade_no,
            'amount_fen': int(amount_fen),
            'currency': currency,
            'description': description[:120],
            'expires_in_s': int(expires_in_s),
            'notify_url': validate_https_url(self.config.get('notify_url', ''), 'notify_url', required=False),
            'metadata': metadata or {},
        })
        qr_url = str(data.get('qr_code_url') or data.get('code_url') or '').strip()
        if not qr_url:
            raise ProviderOperationError('Aggregator response missing qr_code_url')
        return QrOrderResult(
            out_trade_no=out_trade_no,
            qr_code_url=qr_url,
            provider_order_id=str(data.get('provider_order_id') or ''),
            expires_at=float(data.get('expires_at') or (time.time() + expires_in_s)),
            raw=data,
        )

    async def query_order(self, out_trade_no: str) -> QueryOrderResult:
        data = await self._request('GET', f'/v1/orders/{out_trade_no}')
        return QueryOrderResult(
            out_trade_no=str(data.get('out_trade_no') or out_trade_no),
            state=str(data.get('state') or 'UNKNOWN').upper(),
            paid_fen=int(data.get('paid_fen') or 0),
            currency=str(data.get('currency') or 'CNY'),
            provider_txn_id=str(data.get('provider_txn_id') or ''),
            merchant_id=str(data.get('mch_no') or self.config.get('mch_no') or ''),
            paid_at=float(data['paid_at']) if data.get('paid_at') is not None else None,
            raw=data,
        )

    async def close_order(self, out_trade_no: str) -> CloseOrderResult:
        data = await self._request('POST', f'/v1/orders/{out_trade_no}/close', payload={})
        outcome = str(data.get('outcome') or 'CLOSED').upper()
        if outcome not in ('CLOSED', 'ALREADY_PAID', 'NOT_FOUND', 'ERROR'):
            outcome = 'ERROR'
        return CloseOrderResult(out_trade_no=out_trade_no, outcome=outcome, detail=str(data.get('detail') or ''), raw=data)

    async def refund(
        self,
        *,
        out_trade_no: str,
        out_refund_no: str,
        refund_fen: int,
        total_fen: int,
        reason: str,
        metadata: dict[str, Any] | None = None,
    ) -> RefundResult:
        data = await self._request('POST', '/v1/refunds', payload={
            'mch_no': self.config.get('mch_no', ''),
            'out_trade_no': out_trade_no,
            'out_refund_no': out_refund_no,
            'refund_fen': int(refund_fen),
            'total_fen': int(total_fen),
            'reason': reason[:120],
        })
        status = str(data.get('status') or 'PENDING').upper()
        if status not in ('PENDING', 'SUCCEEDED', 'FAILED'):
            status = 'PENDING'
        return RefundResult(
            out_refund_no=out_refund_no,
            status=status,
            provider_refund_id=str(data.get('provider_refund_id') or ''),
            detail=str(data.get('detail') or ''),
            raw=data,
        )

    async def query_refund(self, *, out_trade_no: str, out_refund_no: str) -> RefundResult:
        data = await self._request('GET', f'/v1/refunds/{out_refund_no}')
        status = str(data.get('status') or 'PENDING').upper()
        if status not in ('PENDING', 'SUCCEEDED', 'FAILED'):
            status = 'PENDING'
        return RefundResult(
            out_refund_no=out_refund_no,
            status=status,
            provider_refund_id=str(data.get('provider_refund_id') or ''),
            detail=str(data.get('detail') or ''),
            raw=data,
        )

    async def verify_webhook(self, *, headers: dict[str, str], raw_body: bytes) -> WebhookEvent:
        lower = {k.lower(): v for k, v in (headers or {}).items()}
        ts_raw = lower.get('x-timestamp', '')
        sig = lower.get('x-signature', '')
        if not ts_raw or not sig:
            raise ProviderOperationError('Missing X-Timestamp / X-Signature', code='bad_signature')
        try:
            if abs(time.time() - float(ts_raw)) > 300:
                raise ProviderOperationError('Aggregator webhook outside 300s window', code='stale_webhook')
        except ValueError as exc:
            raise ProviderOperationError('Invalid X-Timestamp', code='bad_signature') from exc
        self._verify_sig(ts_raw, raw_body, sig)
        body = json.loads(raw_body.decode('utf-8') or '{}')
        return WebhookEvent(
            event_type=str(body.get('event_type') or 'PAYMENT').upper(),
            out_trade_no=str(body.get('out_trade_no') or ''),
            out_refund_no=str(body.get('out_refund_no') or ''),
            provider_txn_id=str(body.get('provider_txn_id') or ''),
            raw=body,
        )

    async def health_check(self) -> HealthCheckResult:
        try:
            data = await self._request('GET', '/v1/health')
            return HealthCheckResult(
                ok=True,
                message=str(data.get('message') or f'Aggregator ({self.config.get("vendor", "generic")}) connected'),
                details=data,
            )
        except Exception as exc:
            return HealthCheckResult(ok=False, message=str(exc))
