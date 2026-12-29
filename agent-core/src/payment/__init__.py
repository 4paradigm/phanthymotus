"""Pluggable payment provider subsystem for PhanthyMotus Agent Core."""

from __future__ import annotations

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
    PROVIDER_SCHEMAS,
    is_mock_payment_allowed,
)
from payment.manager import PaymentManager, payment_manager

__all__ = [
    'CloseOrderResult',
    'HealthCheckResult',
    'PROVIDER_SCHEMAS',
    'PaymentAdapter',
    'PaymentManager',
    'ProviderConfigError',
    'ProviderOperationError',
    'QrOrderResult',
    'QueryOrderResult',
    'RefundResult',
    'WebhookEvent',
    'is_mock_payment_allowed',
    'payment_manager',
]
