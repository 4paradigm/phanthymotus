"""CloudCashierAdapter — recommended edge-to-cloud cashier relay adapter.

Merchant private keys remain in the cloud cashier backend; edge robots only hold
a scoped store API key and webhook verification secret, and never need a public IP
when operating in polling mode.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import ssl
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


def _ssl_context(ca_cert_pem: str) -> ssl.SSLContext | None:
    pem = (ca_cert_pem or '').strip()
    if not pem:
        return None
    try:
        return ssl.create_default_context(cadata=pem)
    except (ssl.SSLError, ValueError) as exc:
        raise ProviderConfigError(f'Invalid ca_cert_pem: {exc}') from exc


class CloudCashierAdapter(PaymentAdapter):
    provider_type = 'cloud_cashier'

    def _base_url(self) -> str:
        return validate_https_url(self.config.get('base_url', ''), 'base_url').rstrip('/')

    def _headers(self) -> dict[str, str]:
        api_key = self.secrets.get('api_key', '')
        if not api_key:
            raise ProviderConfigError('api_key secret is not configured')
        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
            'X-Store-Id': str(self.config.get('store_id', '')),
        }
        if self.config.get('device_id'):
            headers['X-Device-Id'] = str(self.config['device_id'])
        if self.config.get('sub_mchid'):
            headers['X-Sub-Mch-Id'] = str(self.config['sub_mchid'])
        return headers

    async def _request(self, method: str, path: str, *, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self._base_url() + path
        ssl_ctx = _ssl_context(self.config.get('ca_cert_pem', ''))
        timeout = aiohttp.ClientTimeout(total=15)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.request(
                    method, url, json=payload, headers=self._headers(), ssl=ssl_ctx,
                ) as resp:
                    text = await resp.text()
                    try:
                        data = json.loads(text) if text else {}
                    except ValueError:
                        data = {'raw': text[:500]}
                    if resp.status >= 400:
                        msg = data.get('message') or data.get('error') or f'HTTP {resp.status}'
                        raise ProviderOperationError(
                            f'cloud_cashier {method} {path} failed: {msg}',
                            code=str(data.get('code') or f'http_{resp.status}'),
                            retryable=resp.status >= 500 or resp.status == 429,
                        )
                    return data if isinstance(data, dict) else {}
        except ProviderOperationError:
            raise
        except aiohttp.ClientError as exc:
            raise ProviderOperationError(f'cloud_cashier network error: {exc}', retryable=True) from exc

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
            'store_id': self.config.get('store_id', ''),
            'device_id': self.config.get('device_id', ''),
            'sub_mchid': self.config.get('sub_mchid', ''),
            'out_trade_no': out_trade_no,
            'amount_fen': int(amount_fen),
            'currency': currency,
            'description': description,
            'expires_in_s': int(expires_in_s),
            'metadata': metadata or {},
        })
        qr_url = str(data.get('qr_code_url') or data.get('code_url') or '').strip()
        if not qr_url:
            raise ProviderOperationError('cloud_cashier response missing qr_code_url')
        return QrOrderResult(
            out_trade_no=out_trade_no,
            qr_code_url=qr_url,
            provider_order_id=str(data.get('provider_order_id') or data.get('order_id') or ''),
            expires_at=float(data.get('expires_at') or (time.time() + expires_in_s)),
            raw=data,
        )

    async def query_order(self, out_trade_no: str) -> QueryOrderResult:
        data = await self._request('GET', f'/v1/orders/{out_trade_no}')
        state = str(data.get('state') or data.get('status') or 'UNKNOWN').upper()
        return QueryOrderResult(
            out_trade_no=str(data.get('out_trade_no') or out_trade_no),
            state=state,
            paid_fen=int(data.get('paid_fen') or 0),
            currency=str(data.get('currency') or 'CNY'),
            provider_txn_id=str(data.get('provider_txn_id') or data.get('transaction_id') or ''),
            merchant_id=str(data.get('merchant_id') or self.config.get('sub_mchid') or self.config.get('store_id') or ''),
            paid_at=float(data['paid_at']) if data.get('paid_at') is not None else None,
            raw=data,
        )

    async def close_order(self, out_trade_no: str) -> CloseOrderResult:
        data = await self._request('POST', f'/v1/orders/{out_trade_no}/close', payload={})
        outcome = str(data.get('outcome') or data.get('status') or 'CLOSED').upper()
        if outcome not in ('CLOSED', 'ALREADY_PAID', 'NOT_FOUND', 'ERROR'):
            outcome = 'ERROR'
        return CloseOrderResult(
            out_trade_no=out_trade_no,
            outcome=outcome,
            detail=str(data.get('detail') or data.get('message') or ''),
            raw=data,
        )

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
            'store_id': self.config.get('store_id', ''),
            'out_trade_no': out_trade_no,
            'out_refund_no': out_refund_no,
            'refund_fen': int(refund_fen),
            'total_fen': int(total_fen),
            'reason': reason,
            'metadata': metadata or {},
        })
        status = str(data.get('status') or 'PENDING').upper()
        if status not in ('PENDING', 'SUCCEEDED', 'FAILED'):
            status = 'PENDING'
        return RefundResult(
            out_refund_no=out_refund_no,
            status=status,
            provider_refund_id=str(data.get('provider_refund_id') or data.get('refund_id') or ''),
            detail=str(data.get('detail') or data.get('message') or ''),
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
            provider_refund_id=str(data.get('provider_refund_id') or data.get('refund_id') or ''),
            detail=str(data.get('detail') or data.get('message') or ''),
            raw=data,
        )

    async def verify_webhook(self, *, headers: dict[str, str], raw_body: bytes) -> WebhookEvent:
        verify_key = self.secrets.get('server_verify_key', '')
        if not verify_key:
            raise ProviderOperationError('server_verify_key not configured', code='unconfigured')
        lower = {k.lower(): v for k, v in (headers or {}).items()}
        ts_raw = lower.get('x-cashier-timestamp', '')
        sig = lower.get('x-cashier-signature', '')
        if not ts_raw or not sig:
            raise ProviderOperationError('Missing webhook signature headers', code='bad_signature')
        try:
            ts = float(ts_raw)
        except ValueError as exc:
            raise ProviderOperationError('Invalid webhook timestamp', code='bad_signature') from exc
        if abs(time.time() - ts) > 300:
            raise ProviderOperationError('Webhook timestamp outside 300s replay window', code='stale_webhook')

        signed_payload = f'{ts_raw}.'.encode('utf-8') + raw_body
        expected = hmac.new(verify_key.encode('utf-8'), signed_payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig.strip().lower(), expected.lower()):
            raise ProviderOperationError('Webhook HMAC signature mismatch', code='bad_signature')

        try:
            body = json.loads(raw_body.decode('utf-8') or '{}')
        except (ValueError, UnicodeDecodeError) as exc:
            raise ProviderOperationError('Invalid webhook JSON body', code='bad_payload') from exc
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
                message=str(data.get('message') or 'Cloud cashier connected'),
                details=data,
            )
        except Exception as exc:
            return HealthCheckResult(ok=False, message=str(exc))
