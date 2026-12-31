"""PaymentAdapter ABC, standard data models, and per-provider config schemas."""

from __future__ import annotations

import abc
import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse


def is_mock_payment_allowed() -> bool:
    """Mock payment provider is strictly opt-in via ALLOW_MOCK_PAYMENT=1."""
    return os.environ.get('ALLOW_MOCK_PAYMENT', '').strip().lower() in ('1', 'true', 'yes')


def allow_local_http_test() -> bool:
    """Permit http://127.0.0.1 / localhost endpoints only in explicit test runs."""
    return os.environ.get('ALLOW_LOCAL_HTTP_PAYMENT_TEST', '').strip().lower() in ('1', 'true', 'yes')


def validate_https_url(url: str, field_name: str, *, required: bool = True) -> str:
    """Validate an HTTPS URL (fail-closed on plaintext HTTP in production)."""
    cleaned = str(url or '').strip()
    if not cleaned:
        if required:
            raise ProviderConfigError(f'{field_name} is required')
        return ''
    parsed = urlparse(cleaned)
    if parsed.scheme == 'https' and parsed.hostname:
        return cleaned
    if (allow_local_http_test()
            and parsed.scheme == 'http'
            and parsed.hostname in ('127.0.0.1', 'localhost', '::1')):
        return cleaned
    raise ProviderConfigError(f'{field_name} must be a valid HTTPS URL')


class ProviderConfigError(ValueError):
    """Raised when provider configuration or credentials are invalid."""


class ProviderOperationError(RuntimeError):
    """Raised when an upstream payment gateway call fails."""

    def __init__(self, message: str, *, code: str = 'gateway_error', retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


@dataclass
class QrOrderResult:
    out_trade_no: str
    qr_code_url: str
    provider_order_id: str = ''
    expires_at: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)
    vendor_item_refs: dict[str, str] = field(default_factory=dict)
    vendor_total_fen: int | None = None
    auto_fulfills_on_pay: bool = False
    qr_render_mode: str = 'encode_qr'  # 'encode_qr' (QR text payload) | 'image_url' (direct PNG/image URL)


@dataclass
class QueryOrderResult:
    out_trade_no: str
    state: str  # OPEN | PAID | CLOSED | EXPIRED | NOTPAY | UNKNOWN
    paid_fen: int = 0
    currency: str = 'CNY'
    provider_txn_id: str = ''
    merchant_id: str = ''
    paid_at: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class CloseOrderResult:
    out_trade_no: str
    outcome: str  # CLOSED | ALREADY_PAID | NOT_FOUND | ERROR
    detail: str = ''
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class RefundResult:
    out_refund_no: str
    status: str  # PENDING | SUCCEEDED | FAILED | REPORTED
    provider_refund_id: str = ''
    detail: str = ''
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class HealthCheckResult:
    ok: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class WebhookEvent:
    event_type: str  # PAYMENT | REFUND | EXTERNAL_ORDER
    out_trade_no: str = ''
    out_refund_no: str = ''
    provider_txn_id: str = ''
    raw: dict[str, Any] = field(default_factory=dict)


# Default per-provider auto-refund risk limits (integer fen).
DEFAULT_RISK_LIMITS: dict[str, Any] = {
    'auto_refund_enabled': True,
    'max_single_auto_refund_fen': 20000,   # ¥200.00
    'max_window_auto_refunds': 5,          # max 5 auto-refunds per 10 min
    'window_seconds': 600,
    'max_daily_auto_refund_fen': 100000,   # ¥1000.00
    'poll_interval_s': 2.0,
}


# Per-provider field schema definitions used by backend validation and UI dynamic forms.
# Secret fields (`secret: True`) are stored ONLY in payment/vault.py (0600) and never returned.
PROVIDER_SCHEMAS: dict[str, dict[str, Any]] = {
    'cloud_cashier': {
        'label': '云端收银中转 (推荐·聚合单码)',
        'category': 'payment',
        'recommended': True,
        'description': '商户主私钥驻留云端收银台，机器人端仅持受限调用凭据；支持单码通扫微信/支付宝，边端无需公网 IP。',
        'fields': [
            {'key': 'base_url', 'label': '云端收银 API 地址', 'type': 'url', 'required': True,
             'placeholder': 'https://cashier.example.com'},
            {'key': 'store_id', 'label': '门店/点位 ID (store_id)', 'type': 'text', 'required': True,
             'placeholder': 'store_sh_01'},
            {'key': 'api_key', 'label': '调用密钥 (API Key / Secret)', 'type': 'password', 'required': True, 'secret': True},
            {'key': 'server_verify_key', 'label': '服务端回调验签密钥', 'type': 'password', 'required': True, 'secret': True},
            {'key': 'device_id', 'label': '设备编号 (可选)', 'type': 'text', 'required': False, 'placeholder': 'robot_cafe_01'},
            {'key': 'sub_mchid', 'label': '特约商户号 sub_mchid (服务商模式可选)', 'type': 'text', 'required': False},
            {'key': 'transport_mode', 'label': '结果回传模式', 'type': 'select', 'required': False, 'default': 'polling',
             'options': [
                 {'value': 'polling', 'label': '主动轮询查单 (无需公网 IP)'},
                 {'value': 'webhook', 'label': 'Webhook 回调 + 主动复核'},
             ]},
            {'key': 'ca_cert_pem', 'label': '自定义 CA 证书 PEM (可选)', 'type': 'textarea', 'required': False, 'secret': False},
        ],
    },
    'wechat_native': {
        'label': '微信支付 Native v3 直连',
        'category': 'payment',
        'description': '直连微信支付商户号或服务商特约商户模式，资金 100% 直进商户账户。',
        'fields': [
            {'key': 'mch_mode', 'label': '商户模式', 'type': 'select', 'required': True, 'default': 'direct',
             'options': [
                 {'value': 'direct', 'label': '普通直连商户'},
                 {'value': 'partner', 'label': '微信服务商 (特约商户 sub_mchid)'},
             ]},
            {'key': 'appid', 'label': '公众号/小程序 AppID', 'type': 'text', 'required': True,
             'show_when': {'mch_mode': 'direct'}, 'placeholder': 'wx...'},
            {'key': 'mchid', 'label': '微信商户号 (mchid)', 'type': 'text', 'required': True,
             'show_when': {'mch_mode': 'direct'}, 'placeholder': '1600000000'},
            {'key': 'sp_appid', 'label': '服务商 AppID (sp_appid)', 'type': 'text', 'required': True,
             'show_when': {'mch_mode': 'partner'}},
            {'key': 'sp_mchid', 'label': '服务商商户号 (sp_mchid)', 'type': 'text', 'required': True,
             'show_when': {'mch_mode': 'partner'}},
            {'key': 'sub_mchid', 'label': '特约商户号 (sub_mchid)', 'type': 'text', 'required': True,
             'show_when': {'mch_mode': 'partner'}},
            {'key': 'sub_appid', 'label': '特约商户 AppID (可选)', 'type': 'text', 'required': False,
             'show_when': {'mch_mode': 'partner'}},
            {'key': 'mch_serial_no', 'label': '商户 API 证书序列号', 'type': 'text', 'required': True},
            {'key': 'apiclient_key_pem', 'label': '商户 API 私钥 (apiclient_key.pem)', 'type': 'textarea',
             'required': True, 'secret': True},
            {'key': 'verify_mode', 'label': '平台验签方式', 'type': 'select', 'required': True, 'default': 'public_key',
             'options': [
                 {'value': 'public_key', 'label': '新版微信支付公钥 (推荐)'},
                 {'value': 'platform_cert', 'label': '旧版平台证书 (自动拉取)'},
             ]},
            {'key': 'wxpay_public_key_id', 'label': '微信支付公钥 ID', 'type': 'text', 'required': True,
             'show_when': {'verify_mode': 'public_key'}},
            {'key': 'wxpay_public_key_pem', 'label': '微信支付公钥 PEM', 'type': 'textarea', 'required': True,
             'show_when': {'verify_mode': 'public_key'}},
            {'key': 'apiv3_key', 'label': 'APIv3 密钥 (32 字节；平台证书模式或 Webhook 解密必填)', 'type': 'password',
             'required': False, 'secret': True},
            {'key': 'notify_url', 'label': '支付通知 URL (微信接口要求 HTTPS)', 'type': 'url', 'required': True,
             'placeholder': 'https://your-domain/api/payment/webhook/wechat_main'},
            {'key': 'refund_notify_url', 'label': '退款通知 URL (可选 HTTPS)', 'type': 'url', 'required': False},
        ],
    },
    'alipay_f2f': {
        'label': '支付宝当面付直连',
        'category': 'payment',
        'description': '直连支付宝当面付 alipay.trade.precreate，支持无公网 IP 纯轮询查单。',
        'fields': [
            {'key': 'app_id', 'label': '支付宝应用 AppID', 'type': 'text', 'required': True},
            {'key': 'app_private_key', 'label': '应用私钥 (RSA2 2048 PEM)', 'type': 'textarea',
             'required': True, 'secret': True},
            {'key': 'sign_mode', 'label': '验签模式', 'type': 'select', 'required': True, 'default': 'public_key',
             'options': [
                 {'value': 'public_key', 'label': '普通公钥模式'},
                 {'value': 'cert', 'label': '公钥证书模式 (资金/复杂接口)'},
             ]},
            {'key': 'alipay_public_key', 'label': '支付宝公钥 (注意：不是应用公钥)', 'type': 'textarea',
             'required': True, 'show_when': {'sign_mode': 'public_key'}},
            {'key': 'app_cert_pem', 'label': '应用公钥证书 (appCertPublicKey.crt)', 'type': 'textarea',
             'required': True, 'show_when': {'sign_mode': 'cert'}},
            {'key': 'alipay_cert_pem', 'label': '支付宝公钥证书 (alipayCertPublicKey_RSA2.crt)', 'type': 'textarea',
             'required': True, 'show_when': {'sign_mode': 'cert'}},
            {'key': 'alipay_root_cert_pem', 'label': '支付宝根证书 (alipayRootCert.crt)', 'type': 'textarea',
             'required': True, 'show_when': {'sign_mode': 'cert'}},
            {'key': 'seller_id', 'label': '收款支付宝 PID (2088... 可选校验)', 'type': 'text', 'required': False},
            {'key': 'app_auth_token', 'label': 'ISV 特约商户授权令牌 (可选)', 'type': 'password', 'required': False, 'secret': True},
            {'key': 'notify_url', 'label': '异步通知 HTTPS URL (无公网可留空纯轮询)', 'type': 'url', 'required': False},
            {'key': 'sandbox', 'label': '使用支付宝沙箱环境', 'type': 'boolean', 'required': False, 'default': False},
        ],
    },
    'aggregator': {
        'label': '持牌聚合支付直连',
        'category': 'payment',
        'description': '适配拉卡拉、通联、银联商务、富友等持牌聚合机构，单码通扫、清算合规。',
        'fields': [
            {'key': 'vendor', 'label': '聚合服务商标识', 'type': 'select', 'required': True, 'default': 'generic',
             'options': [
                 {'value': 'generic', 'label': '标准聚合协议'},
                 {'value': 'lakala', 'label': '拉卡拉'},
                 {'value': 'allinpay', 'label': '通联支付'},
                 {'value': 'chinaums', 'label': '银联商务'},
                 {'value': 'fuiou', 'label': '富友支付'},
             ]},
            {'key': 'gateway_url', 'label': '聚合网关地址 (HTTPS)', 'type': 'url', 'required': True},
            {'key': 'mch_no', 'label': '聚合商户号 (mch_no)', 'type': 'text', 'required': True},
            {'key': 'term_no', 'label': '终端/门店号 (term_no / store_id)', 'type': 'text', 'required': True},
            {'key': 'app_id', 'label': '应用/机构 ID (app_id / org_id)', 'type': 'text', 'required': True},
            {'key': 'sign_mode', 'label': '签名验签模式', 'type': 'select', 'required': True, 'default': 'rsa',
             'options': [
                 {'value': 'rsa', 'label': 'RSA-SHA256 非对称密钥对 (推荐)'},
                 {'value': 'hmac', 'label': 'HMAC-SHA256 共享密钥'},
             ]},
            {'key': 'mch_private_key', 'label': '商户私钥 PEM / 出向签名密钥', 'type': 'textarea', 'required': True, 'secret': True},
            {'key': 'platform_public_key', 'label': '平台验签公钥 PEM (RSA 模式)', 'type': 'textarea',
             'required': True, 'show_when': {'sign_mode': 'rsa'}},
            {'key': 'webhook_secret', 'label': '平台回调验签密钥 (HMAC 模式)', 'type': 'password',
             'required': True, 'secret': True, 'show_when': {'sign_mode': 'hmac'}},
            {'key': 'notify_url', 'label': '回调通知 URL (可选 HTTPS)', 'type': 'url', 'required': False},
        ],
    },
    'external_oms': {
        'label': '外部订单管理系统 (OMS / POS / 小程序)',
        'category': 'commerce',
        'description': '对接门店已有 POS / 小程序订单后台：支持机器人代下单，并接收外部已付单入站统一排队制作。',
        'fields': [
            {'key': 'base_url', 'label': '外部 OMS API 地址 (HTTPS)', 'type': 'url', 'required': True,
             'placeholder': 'https://oms.merchant.com/api'},
            {'key': 'store_id', 'label': '门店 ID (store_id)', 'type': 'text', 'required': True},
            {'key': 'auth_type', 'label': '认证方式', 'type': 'select', 'required': True, 'default': 'bearer',
             'options': [
                 {'value': 'bearer', 'label': 'Bearer Token / API Key'},
                 {'value': 'hmac', 'label': 'AppKey + HMAC-SHA256 签名'},
             ]},
            {'key': 'api_key', 'label': '出向调用密钥 / Token', 'type': 'password', 'required': True, 'secret': True},
            {'key': 'inbound_verify_key', 'label': '入站订单验签密钥 (HMAC-SHA256)', 'type': 'password',
             'required': True, 'secret': True},
            {'key': 'refund_policy', 'label': '履约失败退款策略', 'type': 'select', 'required': True,
             'default': 'auto_refund_via_oms',
             'options': [
                 {'value': 'auto_refund_via_oms', 'label': '经外部 OMS 自动申请退款 (受本地六道防线保护)'},
                 {'value': 'report_failure_only', 'label': '仅回传失败实证，由外部 OMS 财务侧决定退款'},
             ]},
            {'key': 'ca_cert_pem', 'label': '自定义 CA 证书 PEM (可选)', 'type': 'textarea', 'required': False},
        ],
    },
    'driver_hosted': {
        'label': '设备/厂商自带收银 (托管支付)',
        'category': 'payment',
        'description': '复用付费设备驱动自带的厂商云端下单与收款能力（如厂商微信二维码收银），无需在 Core 重复配置商户私钥；大屏二维码、语音两步改单、账本与对账照常生效。',
        'fields': [
            {'key': 'price_sync_mode', 'label': '价格核对策略', 'type': 'select', 'required': False, 'default': 'strict_match',
             'options': [
                 {'value': 'strict_match', 'label': '严格核对 Core 价目表（与厂商实收不一致即拦截，推荐）'},
                 {'value': 'follow_vendor_within_bounds', 'label': '跟随厂商云端实时价格（受 Core 价格上下限保护）'},
             ]},
            {'key': 'auto_refund_via_driver', 'label': '异常自动经驱动退款', 'type': 'select', 'required': False, 'default': 'disabled',
             'options': [
                 {'value': 'disabled', 'label': '关闭（异常转人工复核，确认厂商支持真微信原路退款后再开启）'},
                 {'value': 'enabled', 'label': '开启（异常时调用驱动 hosted_refund 发起退款）'},
             ]},
            {'key': 'allow_unrevoked_close', 'label': '厂商无未支付关单接口时的处理', 'type': 'select', 'required': False, 'default': 'allow_with_late_poll',
             'options': [
                 {'value': 'allow_with_late_poll', 'label': '允许撤下大屏旧码，并在超时窗口内持续轮询防迟付（推荐）'},
                 {'value': 'reject_without_close', 'label': '拒绝改单/取消（严格要求厂商先作废旧码）'},
             ]},
            {'key': 'allowed_qr_hosts', 'label': 'IM 通道允许代拉取二维码图片的 HTTPS 域名白名单 (可选)', 'type': 'text', 'required': False,
             'placeholder': '例如 coffee.qarmbot.cn（逗号分隔；留空则 IM 仅发文本不从 Core 侧代拉图片，防 SSRF）'},
        ],
    },
    'mock': {
        'label': 'Mock 模拟支付通道 (仅开发联调)',
        'category': 'payment',
        'requires_env': 'ALLOW_MOCK_PAYMENT=1',
        'description': '本地开发与自动化测试专用模拟通道，需在宿主机显式设置 ALLOW_MOCK_PAYMENT=1 才可启用。',
        'fields': [
            {'key': 'simulate_mode', 'label': '模拟收款方式', 'type': 'select', 'required': False, 'default': 'manual',
             'options': [
                 {'value': 'manual', 'label': '手动触发 (在订单面板点击模拟付款)'},
                 {'value': 'auto_delay', 'label': '延迟自动付款 (用于演示/压测)'},
             ]},
            {'key': 'auto_delay_s', 'label': '自动付款延迟秒数', 'type': 'number', 'required': False, 'default': 5,
             'show_when': {'simulate_mode': 'auto_delay'}},
        ],
    },
}


def secret_keys_for(provider_type: str) -> set[str]:
    schema = PROVIDER_SCHEMAS.get(provider_type) or {}
    return {f['key'] for f in schema.get('fields', []) if f.get('secret')}


def non_secret_keys_for(provider_type: str) -> set[str]:
    schema = PROVIDER_SCHEMAS.get(provider_type) or {}
    return {f['key'] for f in schema.get('fields', []) if not f.get('secret')}


def validate_provider_fields(
    provider_type: str,
    config: dict[str, Any],
    secrets: dict[str, str],
) -> None:
    """Validate required fields and show_when dependencies for a provider type."""
    schema = PROVIDER_SCHEMAS.get(provider_type)
    if not schema:
        raise ProviderConfigError(f'Unsupported provider type: {provider_type}')
    if provider_type == 'mock' and not is_mock_payment_allowed():
        raise ProviderConfigError(
            'Mock payment provider is disabled in production; '
            'set ALLOW_MOCK_PAYMENT=1 explicitly to enable it for development/testing.'
        )

    merged = {**config, **secrets}
    for field_def in schema.get('fields', []):
        key = field_def['key']
        show_when = field_def.get('show_when')
        if show_when:
            visible = all(str(merged.get(ck, '')) == str(cv) for ck, cv in show_when.items())
            if not visible:
                continue
        val = merged.get(key)
        is_empty = val is None or (isinstance(val, str) and not val.strip())
        if field_def.get('required') and is_empty:
            raise ProviderConfigError(f'Missing required field "{key}" ({field_def["label"]})')
        if field_def.get('type') == 'url' and not is_empty:
            validate_https_url(str(val), key, required=bool(field_def.get('required')))


class PaymentAdapter(abc.ABC):
    """Abstract interface implemented by all payment/commerce gateway adapters."""

    provider_type: str = ''

    def __init__(self, provider_id: str, config: dict[str, Any], secrets: dict[str, str]):
        self.provider_id = provider_id
        self.config = dict(config or {})
        self.secrets = dict(secrets or {})

    @property
    def is_mock(self) -> bool:
        return self.provider_type == 'mock'

    @abc.abstractmethod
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
        """Create a dynamic per-order payment QR code at the gateway."""

    @abc.abstractmethod
    async def query_order(self, out_trade_no: str) -> QueryOrderResult:
        """Actively query authoritative order status from the gateway."""

    @abc.abstractmethod
    async def close_order(self, out_trade_no: str) -> CloseOrderResult:
        """Close an unpaid order at the gateway before cancel or reissue."""

    @abc.abstractmethod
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
        """Initiate an idempotent refund against the original payment attempt."""

    @abc.abstractmethod
    async def query_refund(self, *, out_trade_no: str, out_refund_no: str) -> RefundResult:
        """Actively query authoritative refund settlement status from the gateway."""

    @abc.abstractmethod
    async def verify_webhook(
        self,
        *,
        headers: dict[str, str],
        raw_body: bytes,
    ) -> WebhookEvent:
        """Verify incoming webhook signature and extract a hint event."""

    @abc.abstractmethod
    async def health_check(self) -> HealthCheckResult:
        """Verify credentials and connectivity without creating real charges."""
