"""MockPaymentAdapter — development & automated-test gateway adapter.

Strictly gated behind ALLOW_MOCK_PAYMENT=1 so it can never be enabled accidentally
in production. Supports deterministic payment, close races (ALREADY_PAID),
expiration, and refund simulation.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any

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
    is_mock_payment_allowed,
)


class MockPaymentAdapter(PaymentAdapter):
    provider_type = 'mock'

    # Shared in-process ledger keyed by (provider_id, out_trade_no) so manager lookups
    # and dev simulation endpoints operate on the same simulated gateway state.
    _lock = threading.RLock()
    _orders: dict[tuple[str, str], dict[str, Any]] = {}
    _refunds: dict[tuple[str, str], dict[str, Any]] = {}
    _next_refund_fail: dict[str, bool] = {}

    def _require_enabled(self) -> None:
        if not is_mock_payment_allowed():
            raise ProviderConfigError('Mock payment adapter requires ALLOW_MOCK_PAYMENT=1')

    @classmethod
    def reset_state(cls, provider_id: str | None = None) -> None:
        with cls._lock:
            if provider_id is None:
                cls._orders.clear()
                cls._refunds.clear()
                cls._next_refund_fail.clear()
            else:
                for k in [k for k in cls._orders if k[0] == provider_id]:
                    cls._orders.pop(k, None)
                for k in [k for k in cls._refunds if k[0] == provider_id]:
                    cls._refunds.pop(k, None)
                cls._next_refund_fail.pop(provider_id, None)

    @classmethod
    def simulate_pay(
        cls,
        provider_id: str,
        out_trade_no: str,
        *,
        paid_fen: int | None = None,
        allow_after_close: bool = False,
    ) -> dict[str, Any]:
        """Mark a mock gateway attempt as PAID (supports simulating close races)."""
        with cls._lock:
            rec = cls._orders.get((provider_id, out_trade_no))
            if not rec:
                raise ProviderOperationError(f'Mock order not found: {out_trade_no}', code='not_found')
            if rec['state'] in ('CLOSED', 'EXPIRED') and not allow_after_close:
                raise ProviderOperationError(
                    f'Mock order {out_trade_no} already {rec["state"]}',
                    code='already_closed',
                )
            rec['state'] = 'PAID'
            rec['paid_fen'] = rec['amount_fen'] if paid_fen is None else int(paid_fen)
            rec['provider_txn_id'] = rec.get('provider_txn_id') or f'mock_txn_{uuid.uuid4().hex[:12]}'
            rec['paid_at'] = time.time()
            return dict(rec)

    @classmethod
    def simulate_expire(cls, provider_id: str, out_trade_no: str) -> dict[str, Any]:
        with cls._lock:
            rec = cls._orders.get((provider_id, out_trade_no))
            if not rec:
                raise ProviderOperationError(f'Mock order not found: {out_trade_no}', code='not_found')
            if rec['state'] == 'OPEN':
                rec['state'] = 'EXPIRED'
            return dict(rec)

    @classmethod
    def set_next_refund_fail(cls, provider_id: str, fail: bool) -> None:
        with cls._lock:
            cls._next_refund_fail[provider_id] = bool(fail)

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
        self._require_enabled()
        now = time.time()
        expires_at = now + max(10, int(expires_in_s))
        provider_order_id = f'mock_ord_{uuid.uuid4().hex[:10]}'
        qr_url = f'mockpay://pay?provider={self.provider_id}&out_trade_no={out_trade_no}&amount_fen={amount_fen}'

        auto_pay_at = None
        if str(self.config.get('simulate_mode') or 'manual') == 'auto_delay':
            try:
                delay = max(1.0, float(self.config.get('auto_delay_s', 5) or 5))
            except (TypeError, ValueError):
                delay = 5.0
            auto_pay_at = now + delay

        rec = {
            'out_trade_no': out_trade_no,
            'provider_order_id': provider_order_id,
            'amount_fen': int(amount_fen),
            'paid_fen': 0,
            'currency': currency,
            'description': description,
            'qr_code_url': qr_url,
            'state': 'OPEN',
            'provider_txn_id': '',
            'paid_at': None,
            'expires_at': expires_at,
            'auto_pay_at': auto_pay_at,
            'created_at': now,
            'metadata': dict(metadata or {}),
        }
        with self._lock:
            self._orders[(self.provider_id, out_trade_no)] = rec
        return QrOrderResult(
            out_trade_no=out_trade_no,
            qr_code_url=qr_url,
            provider_order_id=provider_order_id,
            expires_at=expires_at,
            raw={'mock': True},
        )

    async def query_order(self, out_trade_no: str) -> QueryOrderResult:
        self._require_enabled()
        now = time.time()
        with self._lock:
            rec = self._orders.get((self.provider_id, out_trade_no))
            if not rec:
                return QueryOrderResult(out_trade_no=out_trade_no, state='NOTPAY')
            if rec['state'] == 'OPEN':
                if rec.get('auto_pay_at') and now >= rec['auto_pay_at']:
                    rec['state'] = 'PAID'
                    rec['paid_fen'] = rec['amount_fen']
                    rec['provider_txn_id'] = f'mock_txn_{uuid.uuid4().hex[:12]}'
                    rec['paid_at'] = now
                elif now >= rec['expires_at']:
                    rec['state'] = 'EXPIRED'
            return QueryOrderResult(
                out_trade_no=out_trade_no,
                state=rec['state'],
                paid_fen=int(rec['paid_fen']),
                currency=rec['currency'],
                provider_txn_id=rec['provider_txn_id'],
                merchant_id=f'mock:{self.provider_id}',
                paid_at=rec['paid_at'],
                raw={'mock': True},
            )

    async def close_order(self, out_trade_no: str) -> CloseOrderResult:
        self._require_enabled()
        with self._lock:
            rec = self._orders.get((self.provider_id, out_trade_no))
            if not rec:
                return CloseOrderResult(out_trade_no=out_trade_no, outcome='NOT_FOUND', detail='not found')
            if rec['state'] == 'PAID':
                return CloseOrderResult(
                    out_trade_no=out_trade_no,
                    outcome='ALREADY_PAID',
                    detail='Customer already completed payment before close',
                )
            rec['state'] = 'CLOSED'
            return CloseOrderResult(out_trade_no=out_trade_no, outcome='CLOSED', detail='closed')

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
        self._require_enabled()
        with self._lock:
            existing = self._refunds.get((self.provider_id, out_refund_no))
            if existing is not None:
                return RefundResult(
                    out_refund_no=out_refund_no,
                    status=existing['status'],
                    provider_refund_id=existing['provider_refund_id'],
                    detail=existing.get('detail', 'idempotent replay'),
                )
            if self._next_refund_fail.pop(self.provider_id, False):
                return RefundResult(
                    out_refund_no=out_refund_no,
                    status='FAILED',
                    detail='simulated gateway refund failure',
                )
            rec = self._orders.get((self.provider_id, out_trade_no))
            if not rec or rec['state'] != 'PAID':
                return RefundResult(
                    out_refund_no=out_refund_no,
                    status='FAILED',
                    detail='order not in PAID state at mock gateway',
                )
            already_refunded = sum(
                r['refund_fen']
                for (pid, _), r in self._refunds.items()
                if pid == self.provider_id and r['out_trade_no'] == out_trade_no and r['status'] == 'SUCCEEDED'
            )
            if already_refunded + refund_fen > rec['paid_fen']:
                return RefundResult(
                    out_refund_no=out_refund_no,
                    status='FAILED',
                    detail='refund_fen exceeds paid_fen',
                )
            provider_refund_id = f'mock_rf_{uuid.uuid4().hex[:10]}'
            self._refunds[(self.provider_id, out_refund_no)] = {
                'out_trade_no': out_trade_no,
                'out_refund_no': out_refund_no,
                'refund_fen': int(refund_fen),
                'status': 'SUCCEEDED',
                'provider_refund_id': provider_refund_id,
                'reason': reason,
            }
            return RefundResult(
                out_refund_no=out_refund_no,
                status='SUCCEEDED',
                provider_refund_id=provider_refund_id,
                detail='mock refund succeeded',
            )

    async def query_refund(self, *, out_trade_no: str, out_refund_no: str) -> RefundResult:
        self._require_enabled()
        with self._lock:
            rec = self._refunds.get((self.provider_id, out_refund_no))
            if rec is None:
                return RefundResult(out_refund_no=out_refund_no, status='FAILED', detail='not found')
            return RefundResult(
                out_refund_no=out_refund_no,
                status=rec['status'],
                provider_refund_id=rec.get('provider_refund_id', ''),
                detail=rec.get('detail', ''),
            )

    async def verify_webhook(self, *, headers: dict[str, str], raw_body: bytes) -> WebhookEvent:
        self._require_enabled()
        try:
            body = json.loads(raw_body.decode('utf-8') or '{}')
        except (ValueError, UnicodeDecodeError) as exc:
            raise ProviderOperationError('invalid mock webhook payload', code='bad_payload') from exc
        return WebhookEvent(
            event_type=str(body.get('event_type') or 'PAYMENT').upper(),
            out_trade_no=str(body.get('out_trade_no') or ''),
            out_refund_no=str(body.get('out_refund_no') or ''),
            provider_txn_id=str(body.get('provider_txn_id') or ''),
            raw=body,
        )

    async def health_check(self) -> HealthCheckResult:
        if not is_mock_payment_allowed():
            return HealthCheckResult(ok=False, message='ALLOW_MOCK_PAYMENT=1 is not set')
        return HealthCheckResult(
            ok=True,
            message='Mock payment adapter ready (DEV/TEST ONLY)',
            details={'simulate_mode': self.config.get('simulate_mode', 'manual')},
        )
