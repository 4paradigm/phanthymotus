"""Production Alipay Face-to-Face (当面付) adapter (Public Key & 3-Cert modes).

Implements official Alipay OpenAPI RSA2 (PKCS#1 v1.5 + SHA-256) signing and verification,
exact Decimal fen<->yuan conversion (zero float arithmetic), certificate SN derivation,
precreate, active query, safe close-with-race check, refund, refund query, and webhook verify.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import time
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any
from urllib.parse import parse_qsl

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
    from cryptography import x509
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    _HAS_CRYPTO = True
except ImportError:
    _HAS_CRYPTO = False


_PROD_GATEWAY = 'https://openapi.alipay.com/gateway.do'
_SANDBOX_GATEWAY = 'https://openapi-sandbox.dl.alipaydev.com/gateway.do'
_CN_TZ = datetime.timezone(datetime.timedelta(hours=8))


def fen_to_yuan_str(fen: int) -> str:
    """Convert integer fen to exact Alipay 2-decimal string without floating point."""
    val = int(fen)
    if val < 0:
        raise ValueError('fen must be non-negative')
    return f'{val // 100}.{val % 100:02d}'


def yuan_str_to_fen(raw: Any) -> int:
    """Parse Alipay decimal yuan string to exact integer fen using Decimal."""
    try:
        dec = Decimal(str(raw).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ProviderOperationError(f'Invalid Alipay amount string: {raw!r}', code='bad_amount') from exc
    return int((dec * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))


def _wrap_pem(raw: str, header: str) -> bytes:
    text = (raw or '').strip()
    if '-----BEGIN ' in text:
        return text.encode('utf-8')
    clean = ''.join(text.split())
    lines = [clean[i:i + 64] for i in range(0, len(clean), 64)]
    return (f'-----BEGIN {header}-----\n' + '\n'.join(lines) + f'\n-----END {header}-----\n').encode('utf-8')


def _require_crypto() -> None:
    if not _HAS_CRYPTO:
        raise ProviderConfigError('Alipay F2F requires the `cryptography` package')


def _load_private_key(raw: str):
    _require_crypto()
    text = (raw or '').strip()
    for header in ('PRIVATE KEY', 'RSA PRIVATE KEY'):
        try:
            return serialization.load_pem_private_key(_wrap_pem(text, header), password=None)
        except Exception:
            continue
    raise ProviderConfigError('Invalid Alipay app_private_key (expected RSA2 2048 PEM/base64)')


def _load_public_key(raw: str):
    _require_crypto()
    text = (raw or '').strip()
    try:
        if 'BEGIN CERTIFICATE' in text:
            return x509.load_pem_x509_certificate(text.encode('utf-8')).public_key()
        return serialization.load_pem_public_key(_wrap_pem(text, 'PUBLIC KEY'))
    except Exception as exc:
        raise ProviderConfigError(f'Invalid Alipay public key / certificate: {exc}') from exc


def _cert_sn(cert: Any) -> str:
    """Alipay standard certificate SN: MD5(reverse(issuer_RFC4514) + str(serial_number))."""
    parts = [attr.rfc4514_string() for attr in reversed(list(cert.issuer))]
    src = ','.join(parts) + str(cert.serial_number)
    return hashlib.md5(src.encode('utf-8')).hexdigest()


def _root_cert_sn(pem_bundle: str) -> str:
    _require_crypto()
    sns = []
    for chunk in pem_bundle.split('-----END CERTIFICATE-----'):
        if '-----BEGIN CERTIFICATE-----' not in chunk:
            continue
        pem = (chunk + '-----END CERTIFICATE-----\n').strip().encode('utf-8')
        try:
            cert = x509.load_pem_x509_certificate(pem)
            oid = cert.signature_algorithm_oid.dotted_string
            # Alipay root cert SN includes RSA-SHA1 / RSA-SHA256 certificates only.
            if oid in ('1.2.840.113549.1.1.5', '1.2.840.113549.1.1.11', '1.2.840.113549.1.1.12', '1.2.840.113549.1.1.13'):
                sns.append(_cert_sn(cert))
        except Exception:
            continue
    if not sns:
        raise ProviderConfigError('alipay_root_cert_pem contains no valid RSA X.509 certificates')
    return '_'.join(sns)


def _extract_raw_json_node(raw_text: str, key: str) -> str | None:
    """Extract the exact raw JSON object substring for Alipay response signature verification."""
    marker = f'"{key}"'
    pos = raw_text.find(marker)
    if pos < 0:
        return None
    start = raw_text.find('{', pos + len(marker))
    if start < 0:
        return None
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(raw_text)):
        ch = raw_text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    return raw_text[start:idx + 1]
    return None


class AlipayF2fAdapter(PaymentAdapter):
    provider_type = 'alipay_f2f'

    @property
    def _is_cert_mode(self) -> bool:
        return str(self.config.get('sign_mode') or 'public_key') == 'cert'

    def _gateway_url(self) -> str:
        override = str(self.config.get('gateway_url') or '').strip()
        if override:
            return validate_https_url(override, 'gateway_url')
        return _SANDBOX_GATEWAY if bool(self.config.get('sandbox', False)) else _PROD_GATEWAY

    def _alipay_public_key(self):
        if self._is_cert_mode:
            return _load_public_key(self.config.get('alipay_cert_pem', ''))
        return _load_public_key(self.config.get('alipay_public_key', ''))

    def _sign_content(self, content: str) -> str:
        priv = _load_private_key(self.secrets.get('app_private_key', ''))
        sig = priv.sign(content.encode('utf-8'), padding.PKCS1v15(), hashes.SHA256())
        return base64.b64encode(sig).decode('ascii')

    def _verify_signature(self, content: str, sign_b64: str) -> None:
        pub = self._alipay_public_key()
        try:
            pub.verify(base64.b64decode(sign_b64), content.encode('utf-8'), padding.PKCS1v15(), hashes.SHA256())
        except (InvalidSignature, ValueError, TypeError) as exc:
            raise ProviderOperationError('Alipay RSA2 signature verification failed', code='bad_signature') from exc

    async def _call(self, method: str, biz_content: dict[str, Any], *, notify_url: str = '') -> dict[str, Any]:
        ts = datetime.datetime.now(tz=_CN_TZ).strftime('%Y-%m-%d %H:%M:%S')
        params: dict[str, str] = {
            'app_id': str(self.config.get('app_id') or '').strip(),
            'method': method,
            'format': 'JSON',
            'charset': 'utf-8',
            'sign_type': 'RSA2',
            'timestamp': ts,
            'version': '1.0',
            'biz_content': json.dumps(biz_content, separators=(',', ':'), ensure_ascii=False),
        }
        if notify_url:
            params['notify_url'] = notify_url
        if self.secrets.get('app_auth_token'):
            params['app_auth_token'] = self.secrets['app_auth_token']
        if self._is_cert_mode:
            _require_crypto()
            app_cert = x509.load_pem_x509_certificate(self.config.get('app_cert_pem', '').strip().encode('utf-8'))
            params['app_cert_sn'] = _cert_sn(app_cert)
            params['alipay_root_cert_sn'] = _root_cert_sn(self.config.get('alipay_root_cert_pem', ''))

        unsigned = '&'.join(f'{k}={params[k]}' for k in sorted(params) if params[k] != '')
        params['sign'] = self._sign_content(unsigned)

        timeout = aiohttp.ClientTimeout(total=15)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(self._gateway_url(), data=params) as resp:
                    raw_text = await resp.text()
                    if resp.status >= 400:
                        raise ProviderOperationError(
                            f'Alipay HTTP {resp.status}: {raw_text[:200]}',
                            retryable=resp.status >= 500 or resp.status == 429,
                        )
        except ProviderOperationError:
            raise
        except aiohttp.ClientError as exc:
            raise ProviderOperationError(f'Alipay network error: {exc}', retryable=True) from exc

        try:
            parsed = json.loads(raw_text)
        except ValueError as exc:
            raise ProviderOperationError('Alipay returned non-JSON response', code='bad_payload') from exc

        resp_key = method.replace('.', '_') + '_response'
        if resp_key not in parsed and isinstance(parsed.get('error_response'), dict):
            err_node = parsed['error_response']
            raise ProviderOperationError(
                f'Alipay error_response: {err_node.get("sub_msg") or err_node.get("msg") or err_node.get("code")}',
                code=str(err_node.get('sub_code') or err_node.get('code') or 'alipay_error'),
            )
        sign = parsed.get('sign')
        node_raw = _extract_raw_json_node(raw_text, resp_key)
        if not sign or not node_raw:
            raise ProviderOperationError(f'Alipay response missing {resp_key} or sign', code='bad_signature')
        self._verify_signature(node_raw, str(sign))
        return parsed.get(resp_key) or {}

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
        if currency.upper() != 'CNY':
            raise ProviderConfigError(f'Alipay F2F only supports CNY, got {currency}')
        expires_at = time.time() + max(60, int(expires_in_s))
        time_expire = datetime.datetime.fromtimestamp(expires_at, tz=_CN_TZ).strftime('%Y-%m-%d %H:%M:%S')
        biz = {
            'out_trade_no': out_trade_no,
            'total_amount': fen_to_yuan_str(amount_fen),
            'subject': description[:256],
            'time_expire': time_expire,
        }
        notify_url = validate_https_url(self.config.get('notify_url', ''), 'notify_url', required=False)
        res = await self._call('alipay.trade.precreate', biz, notify_url=notify_url)
        if res.get('code') != '10000' or not res.get('qr_code'):
            raise ProviderOperationError(
                f'Alipay precreate failed: {res.get("sub_msg") or res.get("msg") or res.get("code")}',
                code=str(res.get('sub_code') or res.get('code') or 'precreate_failed'),
            )
        return QrOrderResult(
            out_trade_no=out_trade_no,
            qr_code_url=str(res['qr_code']),
            provider_order_id=out_trade_no,
            expires_at=expires_at,
            raw=res,
        )

    async def query_order(self, out_trade_no: str) -> QueryOrderResult:
        res = await self._call('alipay.trade.query', {'out_trade_no': out_trade_no})
        code = str(res.get('code') or '')
        sub_code = str(res.get('sub_code') or '')
        if code == '40004' and sub_code == 'ACQ.TRADE_NOT_EXIST':
            return QueryOrderResult(out_trade_no=out_trade_no, state='NOTPAY', raw=res)
        if code != '10000':
            raise ProviderOperationError(
                f'Alipay query failed: {res.get("sub_msg") or res.get("msg") or code}',
                code=sub_code or code,
                retryable=code == '20000',
            )

        expected_seller = str(self.config.get('seller_id') or '').strip()
        actual_seller = str(res.get('seller_id') or '').strip()
        if expected_seller and actual_seller and actual_seller != expected_seller:
            raise ProviderOperationError(
                f'Alipay seller_id mismatch: expected {expected_seller}, got {actual_seller}',
                code='merchant_mismatch',
            )

        trade_status = str(res.get('trade_status') or '').upper()
        state_map = {
            'TRADE_SUCCESS': 'PAID',
            'TRADE_FINISHED': 'PAID',
            'WAIT_BUYER_PAY': 'OPEN',
            'TRADE_CLOSED': 'CLOSED',
        }
        paid_fen = yuan_str_to_fen(res['total_amount']) if trade_status in ('TRADE_SUCCESS', 'TRADE_FINISHED') and res.get('total_amount') else 0
        paid_at = None
        if res.get('send_pay_date'):
            try:
                paid_at = datetime.datetime.strptime(res['send_pay_date'], '%Y-%m-%d %H:%M:%S').replace(tzinfo=_CN_TZ).timestamp()
            except ValueError:
                pass
        return QueryOrderResult(
            out_trade_no=str(res.get('out_trade_no') or out_trade_no),
            state=state_map.get(trade_status, 'UNKNOWN'),
            paid_fen=paid_fen,
            currency='CNY',
            provider_txn_id=str(res.get('trade_no') or ''),
            merchant_id=actual_seller or expected_seller,
            paid_at=paid_at,
            raw=res,
        )

    async def close_order(self, out_trade_no: str) -> CloseOrderResult:
        # Use trade.close (NOT trade.cancel, which silently auto-refunds outside our ledger!)
        # followed by authoritative query_order on any non-10000 error to detect payment races.
        res = await self._call('alipay.trade.close', {'out_trade_no': out_trade_no})
        if res.get('code') == '10000':
            return CloseOrderResult(out_trade_no=out_trade_no, outcome='CLOSED', detail='closed', raw=res)
        if res.get('sub_code') == 'ACQ.TRADE_NOT_EXIST':
            return CloseOrderResult(out_trade_no=out_trade_no, outcome='NOT_FOUND', detail='not scanned', raw=res)

        q = await self.query_order(out_trade_no)
        if q.state == 'PAID':
            return CloseOrderResult(out_trade_no=out_trade_no, outcome='ALREADY_PAID', detail='paid on query', raw=q.raw)
        if q.state in ('CLOSED', 'NOTPAY'):
            return CloseOrderResult(out_trade_no=out_trade_no, outcome='CLOSED', detail=q.state, raw=q.raw)
        return CloseOrderResult(
            out_trade_no=out_trade_no, outcome='ERROR', detail=str(res.get('sub_msg') or res.get('sub_code')), raw=res,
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
        res = await self._call('alipay.trade.refund', {
            'out_trade_no': out_trade_no,
            'out_request_no': out_refund_no,
            'refund_amount': fen_to_yuan_str(refund_fen),
            'refund_reason': reason[:256],
        })
        if res.get('code') != '10000':
            return RefundResult(
                out_refund_no=out_refund_no,
                status='FAILED',
                detail=str(res.get('sub_msg') or res.get('msg') or res.get('code')),
                raw=res,
            )
        if str(res.get('fund_change') or '').upper() == 'Y':
            return RefundResult(
                out_refund_no=out_refund_no,
                status='SUCCEEDED',
                provider_refund_id=str(res.get('trade_no') or out_refund_no),
                detail='fund_change=Y',
                raw=res,
            )
        # Idempotent replay or async settlement: actively query refund status
        return await self.query_refund(out_trade_no=out_trade_no, out_refund_no=out_refund_no)

    async def query_refund(self, *, out_trade_no: str, out_refund_no: str) -> RefundResult:
        res = await self._call('alipay.trade.fastpay.refund.query', {
            'out_trade_no': out_trade_no,
            'out_request_no': out_refund_no,
        })
        if res.get('code') != '10000':
            return RefundResult(
                out_refund_no=out_refund_no,
                status='PENDING' if res.get('code') == '20000' else 'FAILED',
                detail=str(res.get('sub_msg') or res.get('msg') or res.get('code')),
                raw=res,
            )
        rstatus = str(res.get('refund_status') or '').upper()
        if rstatus == 'REFUND_SUCCESS' or (res.get('refund_amount') and not rstatus):
            return RefundResult(
                out_refund_no=out_refund_no,
                status='SUCCEEDED',
                provider_refund_id=str(res.get('trade_no') or out_refund_no),
                detail=rstatus or 'confirmed',
                raw=res,
            )
        return RefundResult(out_refund_no=out_refund_no, status='PENDING', detail=rstatus or 'processing', raw=res)

    async def verify_webhook(self, *, headers: dict[str, str], raw_body: bytes) -> WebhookEvent:
        pairs = parse_qsl(raw_body.decode('utf-8'), keep_blank_values=True)
        params = dict(pairs)
        sign = params.pop('sign', '')
        params.pop('sign_type', None)
        if not sign:
            raise ProviderOperationError('Missing Alipay webhook sign', code='bad_signature')
        unsigned = '&'.join(f'{k}={params[k]}' for k in sorted(params) if params[k] != '')
        self._verify_signature(unsigned, sign)
        out_refund_no = str(params.get('out_biz_no') or '')
        return WebhookEvent(
            event_type='REFUND' if out_refund_no and params.get('refund_fee') else 'PAYMENT',
            out_trade_no=str(params.get('out_trade_no') or ''),
            out_refund_no=out_refund_no,
            provider_txn_id=str(params.get('trade_no') or ''),
            raw=params,
        )

    async def health_check(self) -> HealthCheckResult:
        try:
            _load_private_key(self.secrets.get('app_private_key', ''))
            self._alipay_public_key()
            q = await self.query_order('pm_health_probe_000000')
            return HealthCheckResult(
                ok=True,
                message=f'支付宝当面付 RSA2 签名与网关连通正常 ({q.state})',
                details={'sign_mode': self.config.get('sign_mode', 'public_key'),
                         'sandbox': bool(self.config.get('sandbox', False))},
            )
        except Exception as exc:
            return HealthCheckResult(ok=False, message=str(exc))
