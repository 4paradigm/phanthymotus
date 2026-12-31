"""ExternalOmsAdapter — integrates an external merchant OMS / POS / mini-program backend.

Supports:
  1. Outbound robot-initiated order creation, close, query, and refund/failure report.
  2. Inbound signed webhook for externally paid orders (e.g. mini-program QR orders)
     to enter the shared local PAID_QUEUED FIFO fulfillment queue.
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


class ExternalOmsAdapter(PaymentAdapter):
    provider_type = 'external_oms'

    @property
    def refund_policy(self) -> str:
        policy = str(self.config.get('refund_policy') or 'auto_refund_via_oms').strip()
        return policy if policy in ('auto_refund_via_oms', 'report_failure_only') else 'auto_refund_via_oms'

    def _base_url(self) -> str:
        return validate_https_url(self.config.get('base_url', ''), 'base_url').rstrip('/')

    def _ssl_context(self) -> ssl.SSLContext | None:
        pem = (self.config.get('ca_cert_pem') or '').strip()
        if not pem:
            return None
        try:
            return ssl.create_default_context(cadata=pem)
        except (ssl.SSLError, ValueError) as exc:
            raise ProviderConfigError(f'Invalid ca_cert_pem: {exc}') from exc

    def _headers(self, raw_body: bytes) -> dict[str, str]:
        api_key = self.secrets.get('api_key', '')
        if not api_key:
            raise ProviderConfigError('api_key secret is not configured')
        headers = {
            'Content-Type': 'application/json',
            'X-Store-Id': str(self.config.get('store_id', '')),
        }
        auth_type = str(self.config.get('auth_type') or 'bearer')
        if auth_type == 'hmac':
            ts = str(int(time.time()))
            sig = hmac.new(api_key.encode('utf-8'), f'{ts}.'.encode('utf-8') + raw_body, hashlib.sha256).hexdigest()
            headers['X-Oms-Timestamp'] = ts
            headers['X-Oms-Signature'] = sig
        else:
            headers['Authorization'] = f'Bearer {api_key}'
        return headers

    async def _request(self, method: str, path: str, *, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self._base_url() + path
        raw = json.dumps(payload, ensure_ascii=False).encode('utf-8') if payload is not None else b''
        timeout = aiohttp.ClientTimeout(total=15)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.request(
                    method, url,
                    data=raw if payload is not None else None,
                    headers=self._headers(raw),
                    ssl=self._ssl_context(),
                ) as resp:
                    text = await resp.text()
                    try:
                        data = json.loads(text) if text else {}
                    except ValueError:
                        data = {'raw': text[:500]}
                    if resp.status >= 400:
                        msg = data.get('message') or data.get('error') or f'HTTP {resp.status}'
                        raise ProviderOperationError(
                            f'external_oms {method} {path} failed: {msg}',
                            code=str(data.get('code') or f'http_{resp.status}'),
                            retryable=resp.status >= 500 or resp.status == 429,
                        )
                    return data if isinstance(data, dict) else {}
        except ProviderOperationError:
            raise
        except aiohttp.ClientError as exc:
            raise ProviderOperationError(f'external_oms network error: {exc}', retryable=True) from exc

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
        data = await self._request('POST', '/orders', payload={
            'store_id': self.config.get('store_id', ''),
            'out_trade_no': out_trade_no,
            'amount_fen': int(amount_fen),
            'currency': currency,
            'description': description,
            'expires_in_s': int(expires_in_s),
            'metadata': metadata or {},
        })
        qr_url = str(data.get('qr_code_url') or data.get('pay_url') or '').strip()
        if not qr_url:
            raise ProviderOperationError('external_oms response missing qr_code_url')
        return QrOrderResult(
            out_trade_no=out_trade_no,
            qr_code_url=qr_url,
            provider_order_id=str(data.get('external_order_id') or data.get('order_id') or ''),
            expires_at=float(data.get('expires_at') or (time.time() + expires_in_s)),
            raw=data,
        )

    async def query_order(self, out_trade_no: str) -> QueryOrderResult:
        data = await self._request('GET', f'/orders/{out_trade_no}')
        return QueryOrderResult(
            out_trade_no=str(data.get('out_trade_no') or out_trade_no),
            state=str(data.get('state') or data.get('status') or 'UNKNOWN').upper(),
            paid_fen=int(data.get('paid_fen') or 0),
            currency=str(data.get('currency') or 'CNY'),
            provider_txn_id=str(data.get('provider_txn_id') or data.get('external_order_id') or ''),
            merchant_id=str(self.config.get('store_id') or ''),
            paid_at=float(data['paid_at']) if data.get('paid_at') is not None else None,
            raw=data,
        )

    async def close_order(self, out_trade_no: str) -> CloseOrderResult:
        data = await self._request('POST', f'/orders/{out_trade_no}/close', payload={})
        outcome = str(data.get('outcome') or 'CLOSED').upper()
        if outcome not in ('CLOSED', 'ALREADY_PAID', 'NOT_FOUND', 'ERROR'):
            outcome = 'ERROR'
        return CloseOrderResult(
            out_trade_no=out_trade_no,
            outcome=outcome,
            detail=str(data.get('detail') or ''),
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
        if self.refund_policy == 'report_failure_only':
            data = await self._request('POST', f'/orders/{out_trade_no}/fulfillment-failure', payload={
                'store_id': self.config.get('store_id', ''),
                'out_refund_no': out_refund_no,
                'suggested_refund_fen': int(refund_fen),
                'reason': reason,
                'metadata': metadata or {},
            })
            return RefundResult(
                out_refund_no=out_refund_no,
                status='REPORTED',
                provider_refund_id=str(data.get('report_id') or ''),
                detail='Reported failure to external OMS (report_failure_only policy)',
                raw=data,
            )
        data = await self._request('POST', '/refunds', payload={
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
            detail=str(data.get('detail') or ''),
            raw=data,
        )

    async def query_refund(self, *, out_trade_no: str, out_refund_no: str) -> RefundResult:
        if self.refund_policy == 'report_failure_only':
            return RefundResult(out_refund_no=out_refund_no, status='REPORTED', detail='report_failure_only')
        data = await self._request('GET', f'/refunds/{out_refund_no}')
        status = str(data.get('status') or 'PENDING').upper()
        if status not in ('PENDING', 'SUCCEEDED', 'FAILED'):
            status = 'PENDING'
        return RefundResult(
            out_refund_no=out_refund_no,
            status=status,
            provider_refund_id=str(data.get('provider_refund_id') or data.get('refund_id') or ''),
            detail=str(data.get('detail') or ''),
            raw=data,
        )

    async def report_fulfillment(self, external_order_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Notify external OMS about local fulfillment completion/failure."""
        return await self._request('POST', f'/orders/{external_order_id}/fulfillment', payload=payload)

    def verify_inbound_signature(self, *, headers: dict[str, str], raw_body: bytes) -> dict[str, Any]:
        verify_key = self.secrets.get('inbound_verify_key', '')
        if not verify_key:
            raise ProviderOperationError('inbound_verify_key not configured', code='unconfigured')
        lower = {k.lower(): v for k, v in (headers or {}).items()}
        ts_raw = lower.get('x-oms-timestamp', '')
        sig = lower.get('x-oms-signature', '')
        if not ts_raw or not sig:
            raise ProviderOperationError('Missing X-Oms-Timestamp / X-Oms-Signature headers', code='bad_signature')
        try:
            ts = float(ts_raw)
        except ValueError as exc:
            raise ProviderOperationError('Invalid X-Oms-Timestamp', code='bad_signature') from exc
        if abs(time.time() - ts) > 300:
            raise ProviderOperationError('Inbound OMS timestamp outside 300s replay window', code='stale_webhook')
        expected = hmac.new(
            verify_key.encode('utf-8'),
            f'{ts_raw}.'.encode('utf-8') + raw_body,
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(sig.strip().lower(), expected.lower()):
            raise ProviderOperationError('Inbound OMS HMAC signature mismatch', code='bad_signature')
        try:
            body = json.loads(raw_body.decode('utf-8') or '{}')
        except (ValueError, UnicodeDecodeError) as exc:
            raise ProviderOperationError('Invalid inbound OMS JSON body', code='bad_payload') from exc
        if not isinstance(body, dict):
            raise ProviderOperationError('Inbound OMS body must be a JSON object', code='bad_payload')
        return body

    async def verify_webhook(self, *, headers: dict[str, str], raw_body: bytes) -> WebhookEvent:
        body = self.verify_inbound_signature(headers=headers, raw_body=raw_body)
        return WebhookEvent(
            event_type=str(body.get('event_type') or 'PAYMENT').upper(),
            out_trade_no=str(body.get('out_trade_no') or body.get('external_order_id') or ''),
            out_refund_no=str(body.get('out_refund_no') or ''),
            provider_txn_id=str(body.get('provider_txn_id') or ''),
            raw=body,
        )

    async def health_check(self) -> HealthCheckResult:
        try:
            data = await self._request('GET', '/health')
            return HealthCheckResult(ok=True, message=str(data.get('message') or 'External OMS reachable'), details=data)
        except Exception as exc:
            return HealthCheckResult(ok=False, message=str(exc))
