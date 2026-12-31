"""Production WeChat Pay Native v3 adapter (direct merchant & partner sub_mchid modes).

Implements full WeChat Pay API v3 cryptography:
  - RSA-SHA256 request signing (`WECHATPAY2-SHA256-RSA2048`)
  - Response & webhook RSA-SHA256 verification (WeChat Pay Public Key OR auto-fetched platform certs)
  - AES-256-GCM AEAD decryption for webhook notifications and `/v3/certificates`
  - Direct and partner (`sub_mchid`) precreate, active order query, close-with-race detection,
    domestic refund, and active refund status query.
"""

from __future__ import annotations

import base64
import datetime
import json
import secrets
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
    from cryptography import x509
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    _HAS_CRYPTO = True
except ImportError:
    _HAS_CRYPTO = False


_DEFAULT_API_BASE = 'https://api.mch.weixin.qq.com'
_PLATFORM_CERT_CACHE_TTL_S = 3600.0
# Module-level cache keyed by provider_id -> (fetched_at, {serial_no: public_key})
_PLATFORM_CERT_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _require_crypto() -> None:
    if not _HAS_CRYPTO:
        raise ProviderConfigError('WeChat Native v3 requires the `cryptography` package')


def _load_rsa_private_key(pem: str):
    _require_crypto()
    try:
        return serialization.load_pem_private_key(pem.strip().encode('utf-8'), password=None)
    except Exception as exc:
        raise ProviderConfigError(f'Invalid merchant apiclient_key_pem: {exc}') from exc


def _load_rsa_public_key(pem: str):
    _require_crypto()
    text = pem.strip()
    try:
        if 'BEGIN CERTIFICATE' in text:
            return x509.load_pem_x509_certificate(text.encode('utf-8')).public_key()
        return serialization.load_pem_public_key(text.encode('utf-8'))
    except Exception as exc:
        raise ProviderConfigError(f'Invalid WeChat public key / certificate PEM: {exc}') from exc


def _decrypt_aes_gcm(apiv3_key: str, *, nonce: str, ciphertext: str, associated_data: str) -> bytes:
    _require_crypto()
    key_bytes = apiv3_key.encode('utf-8')
    if len(key_bytes) != 32:
        raise ProviderConfigError('apiv3_key must be exactly 32 bytes')
    try:
        aes = AESGCM(key_bytes)
        return aes.decrypt(
            nonce.encode('utf-8'),
            base64.b64decode(ciphertext),
            (associated_data or '').encode('utf-8') or None,
        )
    except Exception as exc:
        raise ProviderOperationError(f'WeChat AES-256-GCM decryption failed: {exc}', code='decrypt_failed') from exc


def _rfc3339_utc(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _parse_rfc3339(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return datetime.datetime.fromisoformat(raw.replace('Z', '+00:00')).timestamp()
    except ValueError:
        return None


class WechatNativeAdapter(PaymentAdapter):
    provider_type = 'wechat_native'

    def __init__(self, provider_id: str, config: dict[str, Any], secrets: dict[str, str]):
        super().__init__(provider_id, config, secrets)
        cached = _PLATFORM_CERT_CACHE.get(provider_id)
        if cached and (time.time() - cached[0]) < _PLATFORM_CERT_CACHE_TTL_S:
            self._platform_certs: dict[str, Any] = dict(cached[1])
        else:
            self._platform_certs = {}

    @property
    def _is_partner(self) -> bool:
        return str(self.config.get('mch_mode') or 'direct') == 'partner'

    @property
    def _signer_mchid(self) -> str:
        return str(self.config.get('sp_mchid' if self._is_partner else 'mchid') or '').strip()

    def _api_base(self) -> str:
        override = str(self.config.get('api_base') or '').strip()
        if override:
            return validate_https_url(override, 'api_base').rstrip('/')
        return _DEFAULT_API_BASE

    def _sign_request(self, method: str, path_and_query: str, body_str: str) -> str:
        priv = _load_rsa_private_key(self.secrets.get('apiclient_key_pem', ''))
        ts = str(int(time.time()))
        nonce = secrets.token_hex(16)
        msg = f'{method.upper()}\n{path_and_query}\n{ts}\n{nonce}\n{body_str}\n'.encode('utf-8')
        sig = base64.b64encode(priv.sign(msg, padding.PKCS1v15(), hashes.SHA256())).decode('ascii')
        serial = str(self.config.get('mch_serial_no') or '').strip()
        return (
            f'WECHATPAY2-SHA256-RSA2048 '
            f'mchid="{self._signer_mchid}",nonce_str="{nonce}",'
            f'timestamp="{ts}",serial_no="{serial}",signature="{sig}"'
        )

    async def _resolve_verify_key(self, serial: str, *, allow_fetch: bool = True):
        verify_mode = str(self.config.get('verify_mode') or 'public_key')
        if verify_mode == 'public_key':
            expected_id = str(self.config.get('wxpay_public_key_id') or '').strip()
            if expected_id and serial and serial != expected_id:
                raise ProviderOperationError(
                    f'WeChat response serial mismatch: expected {expected_id}, got {serial}',
                    code='bad_signature',
                )
            return _load_rsa_public_key(self.config.get('wxpay_public_key_pem', ''))

        if serial in self._platform_certs:
            return self._platform_certs[serial]
        if allow_fetch:
            await self._refresh_platform_certs()
            if serial in self._platform_certs:
                return self._platform_certs[serial]
        raise ProviderOperationError(f'Unknown WeChat platform certificate serial: {serial}', code='bad_signature')

    async def _refresh_platform_certs(self) -> None:
        apiv3 = self.secrets.get('apiv3_key', '')
        if not apiv3:
            raise ProviderConfigError('apiv3_key is required to fetch WeChat platform certificates')
        status, data, _ = await self._request('GET', '/v3/certificates', verify_response=False)
        if status != 200:
            raise ProviderOperationError(f'Failed to fetch WeChat platform certificates: HTTP {status}', code='cert_fetch_failed')
        for item in data.get('data') or []:
            serial = str(item.get('serial_no') or '').strip()
            enc = item.get('encrypt_certificate') or {}
            if not serial or not enc.get('ciphertext'):
                continue
            cert_pem = _decrypt_aes_gcm(
                apiv3,
                nonce=str(enc.get('nonce') or ''),
                ciphertext=str(enc.get('ciphertext') or ''),
                associated_data=str(enc.get('associated_data') or ''),
            ).decode('utf-8')
            self._platform_certs[serial] = _load_rsa_public_key(cert_pem)
        if self._platform_certs:
            _PLATFORM_CERT_CACHE[self.provider_id] = (time.time(), dict(self._platform_certs))

    async def _verify_headers(self, headers: dict[str, str], raw_body: bytes, *, check_replay: bool = False) -> None:
        _require_crypto()
        lower = {k.lower(): v for k, v in (headers or {}).items()}
        ts_raw = lower.get('wechatpay-timestamp', '')
        nonce = lower.get('wechatpay-nonce', '')
        sig_b64 = lower.get('wechatpay-signature', '')
        serial = lower.get('wechatpay-serial', '')
        if not ts_raw or not nonce or not sig_b64:
            raise ProviderOperationError('Missing WeChat signature headers', code='bad_signature')
        if check_replay:
            try:
                if abs(time.time() - float(ts_raw)) > 300:
                    raise ProviderOperationError('WeChat webhook timestamp outside 300s window', code='stale_webhook')
            except ValueError as exc:
                raise ProviderOperationError('Invalid Wechatpay-Timestamp', code='bad_signature') from exc
        pub = await self._resolve_verify_key(serial)
        msg = f'{ts_raw}\n{nonce}\n'.encode('utf-8') + raw_body + b'\n'
        try:
            pub.verify(base64.b64decode(sig_b64), msg, padding.PKCS1v15(), hashes.SHA256())
        except (InvalidSignature, ValueError, TypeError) as exc:
            raise ProviderOperationError('WeChat RSA-SHA256 signature verification failed', code='bad_signature') from exc

    async def _request(
        self,
        method: str,
        path_and_query: str,
        *,
        payload: dict[str, Any] | None = None,
        verify_response: bool = True,
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        body_str = json.dumps(payload, separators=(',', ':'), ensure_ascii=False) if payload is not None else ''
        headers = {
            'Authorization': self._sign_request(method, path_and_query, body_str),
            'Accept': 'application/json',
            'User-Agent': 'PhanthyMotus-Payment/1.0',
        }
        if payload is not None:
            headers['Content-Type'] = 'application/json'
        if str(self.config.get('verify_mode') or 'public_key') == 'public_key' and self.config.get('wxpay_public_key_id'):
            headers['Wechatpay-Serial'] = str(self.config['wxpay_public_key_id'])

        url = self._api_base() + path_and_query
        timeout = aiohttp.ClientTimeout(total=15)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.request(
                    method, url, data=body_str.encode('utf-8') if payload is not None else None, headers=headers,
                ) as resp:
                    raw = await resp.read()
                    resp_headers = dict(resp.headers)
                    if verify_response and resp.status != 204:
                        has_sig = any(k.lower() == 'wechatpay-signature' for k in resp_headers)
                        if 200 <= resp.status < 300 or has_sig:
                            await self._verify_headers(resp_headers, raw, check_replay=False)
                    try:
                        data = json.loads(raw.decode('utf-8')) if raw else {}
                    except ValueError:
                        data = {'raw': raw.decode('utf-8', errors='replace')[:500]}
                    return resp.status, (data if isinstance(data, dict) else {}), resp_headers
        except ProviderOperationError:
            raise
        except aiohttp.ClientError as exc:
            raise ProviderOperationError(f'WeChat network error: {exc}', retryable=True) from exc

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
        expires_at = time.time() + max(60, int(expires_in_s))
        notify_url = validate_https_url(self.config.get('notify_url', ''), 'notify_url', required=True)
        body: dict[str, Any] = {
            'description': description[:127],
            'out_trade_no': out_trade_no,
            'time_expire': _rfc3339_utc(expires_at),
            'notify_url': notify_url,
            'amount': {'total': int(amount_fen), 'currency': currency},
        }
        if self._is_partner:
            path = '/v3/pay/partner/transactions/native'
            body['sp_appid'] = str(self.config['sp_appid']).strip()
            body['sp_mchid'] = str(self.config['sp_mchid']).strip()
            body['sub_mchid'] = str(self.config['sub_mchid']).strip()
            if self.config.get('sub_appid'):
                body['sub_appid'] = str(self.config['sub_appid']).strip()
        else:
            path = '/v3/pay/transactions/native'
            body['appid'] = str(self.config['appid']).strip()
            body['mchid'] = str(self.config['mchid']).strip()

        status, data, _ = await self._request('POST', path, payload=body)
        if status >= 400 or not data.get('code_url'):
            raise ProviderOperationError(
                f'WeChat native precreate failed ({status}): {data.get("message") or data.get("code") or data}',
                code=str(data.get('code') or f'http_{status}'),
                retryable=status >= 500 or status == 429,
            )
        return QrOrderResult(
            out_trade_no=out_trade_no,
            qr_code_url=str(data['code_url']),
            provider_order_id=out_trade_no,
            expires_at=expires_at,
            raw=data,
        )

    async def query_order(self, out_trade_no: str) -> QueryOrderResult:
        if self._is_partner:
            sp_mchid = str(self.config['sp_mchid']).strip()
            sub_mchid = str(self.config['sub_mchid']).strip()
            path = f'/v3/pay/partner/transactions/out-trade-no/{out_trade_no}?sp_mchid={sp_mchid}&sub_mchid={sub_mchid}'
            expected_mch = sub_mchid
        else:
            mchid = str(self.config['mchid']).strip()
            path = f'/v3/pay/transactions/out-trade-no/{out_trade_no}?mchid={mchid}'
            expected_mch = mchid

        status, data, _ = await self._request('GET', path)
        if status == 404 and data.get('code') == 'ORDERNOTEXIST':
            return QueryOrderResult(out_trade_no=out_trade_no, state='NOTPAY', raw=data)
        if status >= 400:
            raise ProviderOperationError(
                f'WeChat query_order failed ({status}): {data.get("message") or data.get("code")}',
                code=str(data.get('code') or f'http_{status}'),
                retryable=status >= 500 or status == 429,
            )

        returned_mch = str(data.get('sub_mchid' if self._is_partner else 'mchid') or '').strip()
        if returned_mch and returned_mch != expected_mch:
            raise ProviderOperationError(
                f'WeChat merchant mismatch: expected {expected_mch}, got {returned_mch}',
                code='merchant_mismatch',
            )

        trade_state = str(data.get('trade_state') or 'UNKNOWN').upper()
        state_map = {
            'SUCCESS': 'PAID',
            'NOTPAY': 'OPEN',
            'USERPAYING': 'OPEN',
            'CLOSED': 'CLOSED',
            'REVOKED': 'CLOSED',
            'PAYERROR': 'CLOSED',
            'REFUND': 'PAID',
        }
        amount = data.get('amount') or {}
        paid_fen = int(amount.get('total') or 0) if trade_state in ('SUCCESS', 'REFUND') else 0
        return QueryOrderResult(
            out_trade_no=str(data.get('out_trade_no') or out_trade_no),
            state=state_map.get(trade_state, 'UNKNOWN'),
            paid_fen=paid_fen,
            currency=str(amount.get('currency') or 'CNY'),
            provider_txn_id=str(data.get('transaction_id') or ''),
            merchant_id=returned_mch or expected_mch,
            paid_at=_parse_rfc3339(data.get('success_time')),
            raw=data,
        )

    async def close_order(self, out_trade_no: str) -> CloseOrderResult:
        if self._is_partner:
            path = f'/v3/pay/partner/transactions/out-trade-no/{out_trade_no}/close'
            body = {'sp_mchid': str(self.config['sp_mchid']).strip(), 'sub_mchid': str(self.config['sub_mchid']).strip()}
        else:
            path = f'/v3/pay/transactions/out-trade-no/{out_trade_no}/close'
            body = {'mchid': str(self.config['mchid']).strip()}

        status, data, _ = await self._request('POST', path, payload=body)
        if status == 204 or status == 200:
            return CloseOrderResult(out_trade_no=out_trade_no, outcome='CLOSED', detail='closed')

        code = str(data.get('code') or '').upper()
        if code == 'ORDERPAID':
            return CloseOrderResult(out_trade_no=out_trade_no, outcome='ALREADY_PAID', detail='ORDERPAID', raw=data)

        # For ORDER_CLOSED / ORDERNOTEXIST / ambiguous errors, actively query truth so we NEVER miss a payment!
        q = await self.query_order(out_trade_no)
        if q.state == 'PAID':
            return CloseOrderResult(out_trade_no=out_trade_no, outcome='ALREADY_PAID', detail='paid on query', raw=q.raw)
        if q.state in ('CLOSED', 'NOTPAY', 'EXPIRED'):
            return CloseOrderResult(
                out_trade_no=out_trade_no,
                outcome='NOT_FOUND' if q.state == 'NOTPAY' else 'CLOSED',
                detail=code or q.state,
                raw=data,
            )
        return CloseOrderResult(
            out_trade_no=out_trade_no, outcome='ERROR', detail=str(data.get('message') or code), raw=data,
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
        body: dict[str, Any] = {
            'out_trade_no': out_trade_no,
            'out_refund_no': out_refund_no,
            'reason': reason[:80],
            'amount': {'refund': int(refund_fen), 'total': int(total_fen), 'currency': 'CNY'},
        }
        if self._is_partner:
            body['sub_mchid'] = str(self.config['sub_mchid']).strip()
        if self.config.get('refund_notify_url'):
            body['notify_url'] = validate_https_url(self.config['refund_notify_url'], 'refund_notify_url', required=False)

        status, data, _ = await self._request('POST', '/v3/refund/domestic/refunds', payload=body)
        if status >= 400:
            return RefundResult(
                out_refund_no=out_refund_no,
                status='FAILED',
                detail=str(data.get('message') or data.get('code') or f'HTTP {status}'),
                raw=data,
            )
        return self._parse_refund_response(out_refund_no, data)

    async def query_refund(self, *, out_trade_no: str, out_refund_no: str) -> RefundResult:
        path = f'/v3/refund/domestic/refunds/{out_refund_no}'
        if self._is_partner:
            path += f'?sub_mchid={str(self.config["sub_mchid"]).strip()}'
        status, data, _ = await self._request('GET', path)
        if status >= 400:
            return RefundResult(
                out_refund_no=out_refund_no,
                status='PENDING' if status >= 500 else 'FAILED',
                detail=str(data.get('message') or data.get('code') or f'HTTP {status}'),
                raw=data,
            )
        return self._parse_refund_response(out_refund_no, data)

    @staticmethod
    def _parse_refund_response(out_refund_no: str, data: dict[str, Any]) -> RefundResult:
        wx_status = str(data.get('status') or 'PROCESSING').upper()
        status_map = {'SUCCESS': 'SUCCEEDED', 'PROCESSING': 'PENDING', 'CLOSED': 'FAILED', 'ABNORMAL': 'FAILED'}
        return RefundResult(
            out_refund_no=str(data.get('out_refund_no') or out_refund_no),
            status=status_map.get(wx_status, 'PENDING'),
            provider_refund_id=str(data.get('refund_id') or ''),
            detail=wx_status,
            raw=data,
        )

    async def verify_webhook(self, *, headers: dict[str, str], raw_body: bytes) -> WebhookEvent:
        await self._verify_headers(headers, raw_body, check_replay=True)
        try:
            envelope = json.loads(raw_body.decode('utf-8'))
        except (ValueError, UnicodeDecodeError) as exc:
            raise ProviderOperationError('Invalid WeChat webhook JSON', code='bad_payload') from exc
        apiv3 = self.secrets.get('apiv3_key', '')
        if not apiv3:
            raise ProviderOperationError('apiv3_key is required to decrypt WeChat webhook notifications', code='unconfigured')
        res = envelope.get('resource') or {}
        plain = _decrypt_aes_gcm(
            apiv3,
            nonce=str(res.get('nonce') or ''),
            ciphertext=str(res.get('ciphertext') or ''),
            associated_data=str(res.get('associated_data') or ''),
        )
        body = json.loads(plain.decode('utf-8'))
        ev_type = str(envelope.get('event_type') or '').upper()
        if ev_type.startswith('REFUND.'):
            return WebhookEvent(
                event_type='REFUND',
                out_trade_no=str(body.get('out_trade_no') or ''),
                out_refund_no=str(body.get('out_refund_no') or ''),
                provider_txn_id=str(body.get('refund_id') or ''),
                raw=body,
            )
        if ev_type == 'TRANSACTION.SUCCESS' or not ev_type:
            return WebhookEvent(
                event_type='PAYMENT',
                out_trade_no=str(body.get('out_trade_no') or ''),
                provider_txn_id=str(body.get('transaction_id') or ''),
                raw=body,
            )
        return WebhookEvent(
            event_type='OTHER',
            out_trade_no=str(body.get('out_trade_no') or ''),
            provider_txn_id=str(body.get('transaction_id') or ''),
            raw=body,
        )

    async def health_check(self) -> HealthCheckResult:
        try:
            _load_rsa_private_key(self.secrets.get('apiclient_key_pem', ''))
            if str(self.config.get('verify_mode') or 'public_key') == 'public_key':
                _load_rsa_public_key(self.config.get('wxpay_public_key_pem', ''))
            else:
                await self._refresh_platform_certs()
            # Read-only signed query on sentinel trade no proves mchid + serial + RSA key + WeChat verification
            q = await self.query_order('pm_health_probe_000000')
            return HealthCheckResult(
                ok=True,
                message=f'WeChat Native v3 签名与接口连通正常 ({q.state})',
                details={'mch_mode': self.config.get('mch_mode', 'direct'),
                         'verify_mode': self.config.get('verify_mode', 'public_key')},
            )
        except Exception as exc:
            return HealthCheckResult(ok=False, message=str(exc))
