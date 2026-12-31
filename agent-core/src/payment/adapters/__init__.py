"""Built-in payment & commerce adapters."""

from __future__ import annotations

from payment.adapters.aggregator import AggregatorAdapter
from payment.adapters.alipay_f2f import AlipayF2fAdapter
from payment.adapters.cloud_cashier import CloudCashierAdapter
from payment.adapters.driver_hosted import DriverHostedAdapter
from payment.adapters.external_oms import ExternalOmsAdapter
from payment.adapters.mock import MockPaymentAdapter
from payment.adapters.wechat_native import WechatNativeAdapter

ADAPTER_CLASSES = {
    'cloud_cashier': CloudCashierAdapter,
    'wechat_native': WechatNativeAdapter,
    'alipay_f2f': AlipayF2fAdapter,
    'aggregator': AggregatorAdapter,
    'external_oms': ExternalOmsAdapter,
    'driver_hosted': DriverHostedAdapter,
    'mock': MockPaymentAdapter,
}

__all__ = [
    'ADAPTER_CLASSES',
    'AggregatorAdapter',
    'AlipayF2fAdapter',
    'CloudCashierAdapter',
    'DriverHostedAdapter',
    'ExternalOmsAdapter',
    'MockPaymentAdapter',
    'WechatNativeAdapter',
]
