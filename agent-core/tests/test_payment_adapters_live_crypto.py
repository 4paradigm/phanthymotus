"""Production-grade live crypto, reconciler, kiosk-auth, and cross-repo E2E tests.

Tests real RSA-2048, Ed25519, AES-256-GCM, and X.509 certificate verification against
local aiohttp servers for WeChat Native v3, Alipay F2F, and Aggregator adapters,
plus reconciler crash-recovery, display_token isolation, and true cross-repo E2E with
phanthymotus-driver's CoffeePlugin.

Run:
  cd agent-core && python -m unittest tests/test_payment_adapters_live_crypto.py
"""

from __future__ import annotations

import asyncio
import base64
import datetime
import hashlib
import hmac
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
from urllib.parse import parse_qsl, urlencode

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))

_TMP_ROOT = pathlib.Path(tempfile.mkdtemp(prefix='pm_crypto_test_'))
os.environ['DB_PATH'] = str(_TMP_ROOT / 'data.db')
os.environ['COMMERCE_DB_PATH'] = str(_TMP_ROOT / 'orders.db')
os.environ['PAYMENT_CREDENTIALS_DIR'] = str(_TMP_ROOT / 'secrets')
os.environ['COMMERCE_DATA_DIR'] = str(_TMP_ROOT / 'commerce_data')
os.environ['ALLOW_MOCK_PAYMENT'] = '1'
os.environ['ALLOW_LOCAL_HTTP_PAYMENT_TEST'] = '1'

from aiohttp import web
from fastapi import FastAPI
from fastapi.testclient import TestClient

try:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.x509.oid import NameOID
    _HAS_CRYPTO = True
except ImportError:
    _HAS_CRYPTO = False

import auth
from api import payment as payment_api
from commerce import display as commerce_display
from commerce.dispatcher import FulfillmentDispatcher
from commerce.fsm import OrderEngine, OrderError, _strip_price_fields
from commerce.grant import GrantIssuer
from commerce.pricing import PricingService
from commerce.reconciler import OrderReconciler
from commerce.refund import RefundEngine
from commerce.store import CommerceStore
from payment.adapter import ProviderOperationError, RefundResult
from payment.adapters.aggregator import AggregatorAdapter
from payment.adapters.alipay_f2f import AlipayF2fAdapter, fen_to_yuan_str, yuan_str_to_fen
from payment.adapters.external_oms import ExternalOmsAdapter
from payment.adapters.mock import MockPaymentAdapter
from payment.adapters.wechat_native import WechatNativeAdapter
from payment.manager import PaymentManager


def _gen_rsa_pair():
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode('utf-8')
    pub_pem = priv.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode('utf-8')
    return priv, priv_pem, pub_pem


def _gen_self_signed_cert(priv, cn: str, serial_num: int = 123456789):
    now = datetime.datetime.now(datetime.timezone.utc)
    subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    cert = (
        x509.CertificateBuilder()
        .subject_name(subj)
        .issuer_name(subj)
        .public_key(priv.public_key())
        .serial_number(serial_num)
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .sign(priv, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM).decode('utf-8')


async def _start_aiohttp_server(app: web.Application):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f'http://127.0.0.1:{port}'


# ── 1. WeChat Native v3 Live RSA-2048 & AES-256-GCM Tests ────────────────────

@unittest.skipUnless(_HAS_CRYPTO, 'cryptography package required')
class TestWechatNativeV3LiveCrypto(unittest.TestCase):
    def test_wechat_v3_full_lifecycle_signature_verification_and_fail_closed(self):
        mch_priv, mch_priv_pem, mch_pub_pem = _gen_rsa_pair()
        wx_priv, _, wx_pub_pem = _gen_rsa_pair()
        wx_cert_pem = _gen_self_signed_cert(wx_priv, 'WeChatPlatformCert', serial_num=99887766)
        apiv3_key = '0123456789abcdef0123456789abcdef'  # 32 bytes
        wx_pub_key_id = 'PUB_KEY_ID_01112233'
        wx_cert_serial = 'CERT_SERIAL_998877'

        state = {
            'orders': {},
            'refunds': {},
            'tamper_next_resp': False,
            'strip_next_sig': False,
            'return_wrong_mchid': False,
            'sign_serial': wx_pub_key_id,
        }

        def verify_req_auth(request: web.Request, raw_body: bytes):
            auth_hdr = request.headers.get('Authorization', '')
            assert auth_hdr.startswith('WECHATPAY2-SHA256-RSA2048 ')
            kv = {}
            for part in auth_hdr[len('WECHATPAY2-SHA256-RSA2048 '):].split(','):
                k, v = part.strip().split('=', 1)
                kv[k] = v.strip('"')
            path_q = request.raw_path
            msg = f'{request.method}\n{path_q}\n{kv["timestamp"]}\n{kv["nonce_str"]}\n{raw_body.decode("utf-8")}\n'.encode('utf-8')
            mch_priv.public_key().verify(base64.b64decode(kv['signature']), msg, padding.PKCS1v15(), hashes.SHA256())

        def signed_json(body_obj: dict, status: int = 200) -> web.Response:
            raw = json.dumps(body_obj, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
            ts = str(int(time.time()))
            nonce = 'wxnonce12345'
            sign_raw = raw + b'TAMPER' if state['tamper_next_resp'] else raw
            state['tamper_next_resp'] = False
            msg = f'{ts}\n{nonce}\n'.encode('utf-8') + sign_raw + b'\n'
            sig = base64.b64encode(wx_priv.sign(msg, padding.PKCS1v15(), hashes.SHA256())).decode('ascii')
            headers = {}
            if not state['strip_next_sig']:
                headers = {
                    'Wechatpay-Timestamp': ts,
                    'Wechatpay-Nonce': nonce,
                    'Wechatpay-Signature': sig,
                    'Wechatpay-Serial': state['sign_serial'],
                }
            state['strip_next_sig'] = False
            return web.Response(body=raw, status=status, content_type='application/json', headers=headers)

        async def handle_precreate(request: web.Request):
            raw = await request.read()
            verify_req_auth(request, raw)
            body = json.loads(raw)
            otn = body['out_trade_no']
            state['orders'][otn] = {
                'out_trade_no': otn,
                'mchid': body.get('mchid') or body.get('sub_mchid'),
                'trade_state': 'NOTPAY',
                'amount': {'total': body['amount']['total'], 'currency': 'CNY'},
                'transaction_id': '',
            }
            return signed_json({'code_url': f'weixin://wxpay/bizpayurl?pr={otn}'})

        async def handle_query(request: web.Request):
            raw = await request.read()
            verify_req_auth(request, raw)
            otn = request.match_info['otn']
            rec = state['orders'].get(otn)
            if not rec:
                return signed_json({'code': 'ORDERNOTEXIST', 'message': '订单不存在'}, status=404)
            out = dict(rec)
            if state['return_wrong_mchid']:
                out['mchid'] = '9999999999'
                state['return_wrong_mchid'] = False
            return signed_json(out)

        async def handle_close(request: web.Request):
            raw = await request.read()
            verify_req_auth(request, raw)
            otn = request.match_info['otn']
            rec = state['orders'].get(otn)
            if rec and rec['trade_state'] == 'SUCCESS':
                return signed_json({'code': 'ORDERPAID', 'message': '订单已支付'}, status=400)
            if rec:
                rec['trade_state'] = 'CLOSED'
            return web.Response(status=204)

        async def handle_refund_create(request: web.Request):
            raw = await request.read()
            verify_req_auth(request, raw)
            body = json.loads(raw)
            rno = body['out_refund_no']
            state['refunds'][rno] = {
                'out_refund_no': rno,
                'refund_id': f'wx_rf_{rno[-6:]}',
                'status': 'PROCESSING',
            }
            return signed_json(state['refunds'][rno])

        async def handle_refund_query(request: web.Request):
            raw = await request.read()
            verify_req_auth(request, raw)
            rno = request.match_info['rno']
            rec = state['refunds'][rno]
            rec['status'] = 'SUCCESS'
            return signed_json(rec)

        async def handle_certs(request: web.Request):
            raw = await request.read()
            verify_req_auth(request, raw)
            nonce = '123456789012'
            aad = 'certificate'
            ct = AESGCM(apiv3_key.encode('utf-8')).encrypt(nonce.encode('utf-8'), wx_cert_pem.encode('utf-8'), aad.encode('utf-8'))
            return web.json_response({
                'data': [{
                    'serial_no': wx_cert_serial,
                    'encrypt_certificate': {
                        'nonce': nonce,
                        'associated_data': aad,
                        'ciphertext': base64.b64encode(ct).decode('ascii'),
                    },
                }]
            })

        async def run():
            app = web.Application()
            app.router.add_post('/v3/pay/transactions/native', handle_precreate)
            app.router.add_get('/v3/pay/transactions/out-trade-no/{otn}', handle_query)
            app.router.add_post('/v3/pay/transactions/out-trade-no/{otn}/close', handle_close)
            app.router.add_post('/v3/refund/domestic/refunds', handle_refund_create)
            app.router.add_get('/v3/refund/domestic/refunds/{rno}', handle_refund_query)
            app.router.add_get('/v3/certificates', handle_certs)
            runner, base_url = await _start_aiohttp_server(app)
            try:
                adapter = WechatNativeAdapter(
                    'wx_direct',
                    config={
                        'mch_mode': 'direct',
                        'appid': 'wx12345',
                        'mchid': '1600000001',
                        'mch_serial_no': 'SERIAL_MCH_01',
                        'verify_mode': 'public_key',
                        'wxpay_public_key_id': wx_pub_key_id,
                        'wxpay_public_key_pem': wx_pub_pem,
                        'notify_url': 'https://shop.example.com/api/payment/webhook/wx_direct',
                        'api_base': base_url,
                    },
                    secrets={'apiclient_key_pem': mch_priv_pem, 'apiv3_key': apiv3_key},
                )

                # 1. Health check proves signed query works
                hc = await adapter.health_check()
                self.assertTrue(hc.ok, hc.message)

                # 2. Precreate QR
                qr = await adapter.create_qr_order(
                    out_trade_no='pm_wx_001', amount_fen=1800, currency='CNY',
                    description='冰美式', expires_in_s=180,
                )
                self.assertIn('pm_wx_001', qr.qr_code_url)

                # 3. Fail-closed on tampered OR stripped response signature!
                state['tamper_next_resp'] = True
                with self.assertRaises(ProviderOperationError) as bad_sig:
                    await adapter.query_order('pm_wx_001')
                self.assertEqual(bad_sig.exception.code, 'bad_signature')

                state['strip_next_sig'] = True
                with self.assertRaises(ProviderOperationError) as no_sig:
                    await adapter.query_order('pm_wx_001')
                self.assertEqual(no_sig.exception.code, 'bad_signature')

                # 4. Fail-closed on mchid mismatch!
                state['return_wrong_mchid'] = True
                with self.assertRaises(ProviderOperationError) as bad_mch:
                    await adapter.query_order('pm_wx_001')
                self.assertEqual(bad_mch.exception.code, 'merchant_mismatch')

                # 5. Simulate paid -> close_order detects ALREADY_PAID race!
                state['orders']['pm_wx_001']['trade_state'] = 'SUCCESS'
                state['orders']['pm_wx_001']['transaction_id'] = '420000123456'
                state['orders']['pm_wx_001']['success_time'] = '2026-12-30T09:00:00+08:00'
                q = await adapter.query_order('pm_wx_001')
                self.assertEqual(q.state, 'PAID')
                self.assertEqual(q.paid_fen, 1800)

                close_race = await adapter.close_order('pm_wx_001')
                self.assertEqual(close_race.outcome, 'ALREADY_PAID')

                # 6. Refund (PROCESSING -> PENDING) -> query_refund (SUCCESS -> SUCCEEDED)
                rf1 = await adapter.refund(
                    out_trade_no='pm_wx_001', out_refund_no='rf_wx_001',
                    refund_fen=1800, total_fen=1800, reason='LATE_PAID',
                )
                self.assertEqual(rf1.status, 'PENDING')
                rf2 = await adapter.query_refund(out_trade_no='pm_wx_001', out_refund_no='rf_wx_001')
                self.assertEqual(rf2.status, 'SUCCEEDED')

                # 7. AES-256-GCM Webhook verify (PAYMENT + REFUND)
                for ev_name, inner, expected_type in (
                    ('TRANSACTION.SUCCESS', {'out_trade_no': 'pm_wx_001', 'transaction_id': '420000123456'}, 'PAYMENT'),
                    ('REFUND.SUCCESS', {'out_trade_no': 'pm_wx_001', 'out_refund_no': 'rf_wx_001', 'refund_id': 'wx_rf_1'}, 'REFUND'),
                ):
                    nonce = 'whnonce12345'
                    aad = 'transaction'
                    ct = AESGCM(apiv3_key.encode('utf-8')).encrypt(
                        nonce.encode('utf-8'), json.dumps(inner).encode('utf-8'), aad.encode('utf-8'),
                    )
                    envelope = json.dumps({
                        'event_type': ev_name,
                        'resource': {'nonce': nonce, 'associated_data': aad, 'ciphertext': base64.b64encode(ct).decode('ascii')},
                    }).encode('utf-8')
                    ts = str(int(time.time()))
                    wh_sig = base64.b64encode(
                        wx_priv.sign(f'{ts}\n{nonce}\n'.encode('utf-8') + envelope + b'\n', padding.PKCS1v15(), hashes.SHA256())
                    ).decode('ascii')
                    ev = await adapter.verify_webhook(
                        headers={
                            'Wechatpay-Timestamp': ts,
                            'Wechatpay-Nonce': nonce,
                            'Wechatpay-Signature': wh_sig,
                            'Wechatpay-Serial': wx_pub_key_id,
                        },
                        raw_body=envelope,
                    )
                    self.assertEqual(ev.event_type, expected_type)
                    self.assertEqual(ev.out_trade_no, 'pm_wx_001')

                # 8. Platform certificate auto-fetch & decrypt mode
                state['sign_serial'] = wx_cert_serial
                adapter_cert = WechatNativeAdapter(
                    'wx_cert_mode',
                    config={
                        'mch_mode': 'direct',
                        'appid': 'wx12345',
                        'mchid': '1600000001',
                        'mch_serial_no': 'SERIAL_MCH_01',
                        'verify_mode': 'platform_cert',
                        'notify_url': 'https://shop.example.com/api/payment/webhook/wx_cert_mode',
                        'api_base': base_url,
                    },
                    secrets={'apiclient_key_pem': mch_priv_pem, 'apiv3_key': apiv3_key},
                )
                hc_cert = await adapter_cert.health_check()
                self.assertTrue(hc_cert.ok, hc_cert.message)
            finally:
                await runner.cleanup()

        asyncio.run(run())


# ── 2. Alipay F2F Live RSA2 Tests ────────────────────────────────────────────

@unittest.skipUnless(_HAS_CRYPTO, 'cryptography package required')
class TestAlipayF2fLiveCrypto(unittest.TestCase):
    def test_exact_decimal_fen_yuan_conversion(self):
        for fen, expected in ((0, '0.00'), (1, '0.01'), (10, '0.10'), (1999, '19.99'), (10050, '100.50')):
            self.assertEqual(fen_to_yuan_str(fen), expected)
            self.assertEqual(yuan_str_to_fen(expected), fen)

    def test_alipay_f2f_full_lifecycle_and_fail_closed(self):
        app_priv, app_priv_pem, _ = _gen_rsa_pair()
        ali_priv, _, ali_pub_pem = _gen_rsa_pair()

        state = {
            'orders': {},
            'tamper_next': False,
            'wrong_seller': False,
            'refund_async': False,
        }

        def ali_sign(text: str) -> str:
            return base64.b64encode(
                ali_priv.sign(text.encode('utf-8'), padding.PKCS1v15(), hashes.SHA256())
            ).decode('ascii')

        async def handle_gateway(request: web.Request):
            form = dict(await request.post())
            sig = form.pop('sign', '')
            unsigned = '&'.join(f'{k}={form[k]}' for k in sorted(form) if form[k] != '')
            app_priv.public_key().verify(base64.b64decode(sig), unsigned.encode('utf-8'), padding.PKCS1v15(), hashes.SHA256())

            method = form['method']
            biz = json.loads(form['biz_content'])
            resp_key = method.replace('.', '_') + '_response'

            if method == 'alipay.trade.precreate':
                otn = biz['out_trade_no']
                state['orders'][otn] = {
                    'out_trade_no': otn,
                    'total_amount': biz['total_amount'],
                    'trade_status': 'WAIT_BUYER_PAY',
                    'trade_no': f'20261230{otn[-6:]}',
                }
                node = {'code': '10000', 'msg': 'Success', 'out_trade_no': otn, 'qr_code': f'https://qr.alipay.com/{otn}'}
            elif method == 'alipay.trade.query':
                otn = biz['out_trade_no']
                rec = state['orders'].get(otn)
                if not rec:
                    node = {'code': '40004', 'msg': 'Business Failed', 'sub_code': 'ACQ.TRADE_NOT_EXIST', 'sub_msg': '交易不存在'}
                else:
                    seller = '208899999999' if state['wrong_seller'] else '208811112222'
                    state['wrong_seller'] = False
                    node = {
                        'code': '10000', 'msg': 'Success', 'out_trade_no': otn,
                        'trade_no': rec['trade_no'], 'trade_status': rec['trade_status'],
                        'total_amount': rec['total_amount'], 'seller_id': seller,
                        'send_pay_date': '2026-12-30 10:00:00',
                    }
            elif method == 'alipay.trade.close':
                otn = biz['out_trade_no']
                rec = state['orders'].get(otn)
                if not rec:
                    node = {'code': '40004', 'sub_code': 'ACQ.TRADE_NOT_EXIST', 'sub_msg': '交易不存在'}
                elif rec['trade_status'] == 'TRADE_SUCCESS':
                    node = {'code': '40004', 'sub_code': 'ACQ.REASON_TRADE_STATUS_INVALID', 'sub_msg': '交易状态不合法'}
                else:
                    rec['trade_status'] = 'TRADE_CLOSED'
                    node = {'code': '10000', 'msg': 'Success', 'out_trade_no': otn}
            elif method == 'alipay.trade.refund':
                otn = biz['out_trade_no']
                rec = state['orders'][otn]
                node = {
                    'code': '10000', 'msg': 'Success', 'out_trade_no': otn, 'trade_no': rec['trade_no'],
                    'refund_fee': biz['refund_amount'],
                    'fund_change': 'N' if state['refund_async'] else 'Y',
                }
            elif method == 'alipay.trade.fastpay.refund.query':
                node = {
                    'code': '10000', 'msg': 'Success', 'out_trade_no': biz['out_trade_no'],
                    'out_request_no': biz['out_request_no'], 'trade_no': '20261230rf',
                    'refund_amount': '19.99', 'refund_status': 'REFUND_SUCCESS',
                }
            else:
                node = {'code': '40004', 'msg': 'Unknown method'}

            node_str = json.dumps(node, separators=(',', ':'), ensure_ascii=False)
            sign_input = node_str + 'TAMPER' if state['tamper_next'] else node_str
            state['tamper_next'] = False
            resp_sign = ali_sign(sign_input)
            body = f'{{"{resp_key}":{node_str},"sign":"{resp_sign}"}}'
            return web.Response(text=body, content_type='application/json')

        async def run():
            app = web.Application()
            app.router.add_post('/gateway.do', handle_gateway)
            runner, base_url = await _start_aiohttp_server(app)
            try:
                adapter = AlipayF2fAdapter(
                    'ali_main',
                    config={
                        'app_id': '2021000123456',
                        'sign_mode': 'public_key',
                        'alipay_public_key': ali_pub_pem,
                        'seller_id': '208811112222',
                        'gateway_url': f'{base_url}/gateway.do',
                    },
                    secrets={'app_private_key': app_priv_pem},
                )

                hc = await adapter.health_check()
                self.assertTrue(hc.ok, hc.message)

                qr = await adapter.create_qr_order(
                    out_trade_no='pm_ali_001', amount_fen=1999, currency='CNY',
                    description='热拿铁', expires_in_s=180,
                )
                self.assertEqual(qr.qr_code_url, 'https://qr.alipay.com/pm_ali_001')

                # Tampered response signature -> fail closed!
                state['tamper_next'] = True
                with self.assertRaises(ProviderOperationError) as bad_sig:
                    await adapter.query_order('pm_ali_001')
                self.assertEqual(bad_sig.exception.code, 'bad_signature')

                # Wrong seller_id -> fail closed!
                state['wrong_seller'] = True
                with self.assertRaises(ProviderOperationError) as bad_seller:
                    await adapter.query_order('pm_ali_001')
                self.assertEqual(bad_seller.exception.code, 'merchant_mismatch')

                # Paid -> close_order detects ALREADY_PAID race!
                state['orders']['pm_ali_001']['trade_status'] = 'TRADE_SUCCESS'
                q = await adapter.query_order('pm_ali_001')
                self.assertEqual(q.state, 'PAID')
                self.assertEqual(q.paid_fen, 1999)

                close_race = await adapter.close_order('pm_ali_001')
                self.assertEqual(close_race.outcome, 'ALREADY_PAID')

                # Refund sync + async query_refund
                rf = await adapter.refund(
                    out_trade_no='pm_ali_001', out_refund_no='rf_ali_1',
                    refund_fen=1999, total_fen=1999, reason='LATE_PAID',
                )
                self.assertEqual(rf.status, 'SUCCEEDED')

                state['refund_async'] = True
                rf_async = await adapter.refund(
                    out_trade_no='pm_ali_001', out_refund_no='rf_ali_2',
                    refund_fen=1999, total_fen=1999, reason='RETRY',
                )
                self.assertEqual(rf_async.status, 'SUCCEEDED')

                # Webhook RSA2 verification (URL-encoded form)
                wh_params = {
                    'out_trade_no': 'pm_ali_001',
                    'trade_no': '20261230001',
                    'trade_status': 'TRADE_SUCCESS',
                    'total_amount': '19.99',
                    'gmt_payment': '2026-12-30 10:00:00',
                }
                unsigned = '&'.join(f'{k}={wh_params[k]}' for k in sorted(wh_params))
                wh_params['sign_type'] = 'RSA2'
                wh_params['sign'] = ali_sign(unsigned)
                ev = await adapter.verify_webhook(headers={}, raw_body=urlencode(wh_params).encode('utf-8'))
                self.assertEqual(ev.event_type, 'PAYMENT')
                self.assertEqual(ev.out_trade_no, 'pm_ali_001')

                # Tampered webhook fails closed
                wh_params['total_amount'] = '0.01'
                with self.assertRaises(ProviderOperationError):
                    await adapter.verify_webhook(headers={}, raw_body=urlencode(wh_params).encode('utf-8'))

                # 3-Cert X.509 mode (app_cert_sn + alipay_root_cert_sn + cert public key verification)
                app_cert_pem = _gen_self_signed_cert(app_priv, 'AppCert', serial_num=111222333)
                ali_cert_pem = _gen_self_signed_cert(ali_priv, 'AlipayPublicCert', serial_num=444555666)
                root_priv, _, _ = _gen_rsa_pair()
                root_cert_pem = _gen_self_signed_cert(root_priv, 'AlipayRootCA', serial_num=777888999)
                adapter_cert = AlipayF2fAdapter(
                    'ali_cert',
                    config={
                        'app_id': '2021000123456',
                        'sign_mode': 'cert',
                        'app_cert_pem': app_cert_pem,
                        'alipay_cert_pem': ali_cert_pem,
                        'alipay_root_cert_pem': root_cert_pem,
                        'gateway_url': f'{base_url}/gateway.do',
                    },
                    secrets={'app_private_key': app_priv_pem},
                )
                hc_cert = await adapter_cert.health_check()
                self.assertTrue(hc_cert.ok, hc_cert.message)
            finally:
                await runner.cleanup()

        asyncio.run(run())


@unittest.skipUnless(_HAS_CRYPTO, 'cryptography package required')
class TestAggregatorAndExternalOmsReported(unittest.TestCase):
    def test_aggregator_rsa_live_lifecycle_and_external_oms_report_failure_only(self):
        mch_priv, mch_priv_pem, _ = _gen_rsa_pair()
        plat_priv, _, plat_pub_pem = _gen_rsa_pair()
        oms_reports = []

        async def handle_agg_create(request: web.Request):
            raw = await request.read()
            ts = request.headers['X-Timestamp']
            sig = request.headers['X-Signature']
            mch_priv.public_key().verify(base64.b64decode(sig), f'{ts}.'.encode('utf-8') + raw, padding.PKCS1v15(), hashes.SHA256())
            body = json.loads(raw)
            return web.json_response({'qr_code_url': f'https://agg.example/qr/{body["out_trade_no"]}', 'provider_order_id': 'agg_1'})

        async def handle_agg_query(request: web.Request):
            otn = request.match_info['otn']
            return web.json_response({'out_trade_no': otn, 'state': 'PAID', 'paid_fen': 1800, 'provider_txn_id': 'agg_txn_1'})

        async def handle_agg_refund(request: web.Request):
            body = await request.json()
            return web.json_response({'out_refund_no': body['out_refund_no'], 'status': 'SUCCEEDED', 'provider_refund_id': 'agg_rf_1'})

        async def handle_agg_health(request: web.Request):
            return web.json_response({'message': 'aggregator ok'})

        async def handle_oms_failure_report(request: web.Request):
            body = await request.json()
            oms_reports.append(body)
            return web.json_response({'report_id': 'rep_001'})

        async def run():
            app = web.Application()
            app.router.add_post('/v1/orders', handle_agg_create)
            app.router.add_get('/v1/orders/{otn}', handle_agg_query)
            app.router.add_post('/v1/refunds', handle_agg_refund)
            app.router.add_get('/v1/health', handle_agg_health)
            app.router.add_post('/orders/{otn}/fulfillment-failure', handle_oms_failure_report)
            runner, base_url = await _start_aiohttp_server(app)
            try:
                agg = AggregatorAdapter(
                    'agg_1',
                    config={
                        'vendor': 'lakala',
                        'gateway_url': base_url,
                        'mch_no': 'M001',
                        'term_no': 'T001',
                        'app_id': 'A001',
                        'platform_public_key': plat_pub_pem,
                    },
                    secrets={'mch_private_key': mch_priv_pem},
                )
                self.assertTrue((await agg.health_check()).ok)
                qr = await agg.create_qr_order(out_trade_no='pm_agg_1', amount_fen=1800, currency='CNY', description='冰美式', expires_in_s=180)
                self.assertIn('pm_agg_1', qr.qr_code_url)
                q = await agg.query_order('pm_agg_1')
                self.assertEqual(q.state, 'PAID')
                rf = await agg.refund(out_trade_no='pm_agg_1', out_refund_no='rf_agg_1', refund_fen=1800, total_fen=1800, reason='test')
                self.assertEqual(rf.status, 'SUCCEEDED')

                # RSA webhook verify
                wh_raw = json.dumps({'event_type': 'PAYMENT', 'out_trade_no': 'pm_agg_1'}).encode('utf-8')
                ts = str(int(time.time()))
                wh_sig = base64.b64encode(
                    plat_priv.sign(f'{ts}.'.encode('utf-8') + wh_raw, padding.PKCS1v15(), hashes.SHA256())
                ).decode('ascii')
                ev = await agg.verify_webhook(headers={'X-Timestamp': ts, 'X-Signature': wh_sig}, raw_body=wh_raw)
                self.assertEqual(ev.event_type, 'PAYMENT')

                # ExternalOms report_failure_only -> status='REPORTED' -> order MANUAL_REVIEW with refunded_fen=0!
                tmpdir = pathlib.Path(tempfile.mkdtemp(prefix='pm_oms_rep_'))
                os.environ['PAYMENT_CREDENTIALS_DIR'] = str(tmpdir / 'secrets')
                store = CommerceStore(tmpdir / 'orders.db')
                try:
                    pm = PaymentManager(store)
                    pm.add_provider(
                        provider_id='oms_rep',
                        provider_type='external_oms',
                        display_name='OMS Report Only',
                        merchant_display_name='Shop',
                        config={'base_url': base_url, 'store_id': 's1', 'auth_type': 'bearer', 'refund_policy': 'report_failure_only'},
                        secrets={'api_key': 'k1', 'inbound_verify_key': 'k2'},
                    )
                    store.create_order_with_attempt(
                        order={
                            'id': 'ord_oms_rep_1', 'status': 'FULFILLING', 'cashier_card_id': 'external:oms_rep',
                            'provider_id': 'oms_rep', 'mcp_id': 'armcafe', 'tool_name': 'coffee_maker',
                            'target_action': 'make', 'currency': 'CNY', 'total_fen': 1800, 'paid_fen': 1800,
                            'quote_hash': 'sha256:abc', 'canonical_request': {}, 'display_code': 'W1',
                            'external_order_id': 'EXT_001', 'expires_at': time.time() + 300,
                        },
                        items=[{
                            'id': 'ord_oms_rep_1_item_0', 'item_key': 'item_0', 'sku_id': '101', 'name': '冰美式',
                            'qty': 1, 'list_price_fen': 1800, 'unit_price_fen': 1800,
                            'subtotal_fen': 1800, 'allocated_paid_fen': 1800,
                        }],
                    )
                    ref_eng = RefundEngine(store=store, providers=pm)
                    res = await ref_eng.auto_refund(
                        'ord_oms_rep_1', reason_code='PRE_DISPATCH_UNAVAILABLE', reason_detail='offline',
                    )
                    self.assertTrue(res.get('reported'))
                    ord_after = store.get_order('ord_oms_rep_1')
                    self.assertEqual(ord_after['status'], 'MANUAL_REVIEW')
                    self.assertEqual(ord_after['refunded_fen'], 0)
                    self.assertEqual(ord_after['items'][0]['refund_status'], 'REPORTED')
                    self.assertEqual(len(oms_reports), 1)
                finally:
                    store.close()
            finally:
                await runner.cleanup()

        asyncio.run(run())


# ── 3. Hardened Reconciler, Nonce, Price-Strip, Busy Re-Queue & Kiosk Auth ───

class TestHardeningAndKioskIsolation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = pathlib.Path(tempfile.mkdtemp(prefix='pm_hard_case_'))
        os.environ['PAYMENT_CREDENTIALS_DIR'] = str(self.tmpdir / 'secrets')
        os.environ['COMMERCE_DATA_DIR'] = str(self.tmpdir / 'commerce_data')
        os.environ['ALLOW_MOCK_PAYMENT'] = '1'
        MockPaymentAdapter.reset_state()

        self.store = CommerceStore(self.tmpdir / 'orders.db')
        self.providers = PaymentManager(self.store)
        self.pricing = PricingService(self.store)
        self.issuer = GrantIssuer(self.tmpdir / 'commerce_data')
        self.driver_calls = []
        self.driver_script = {'next_make': [], 'fulfill_status': {}}

        async def driver_caller(mcp_id, tool_name, args):
            self.driver_calls.append(dict(args))
            act = args.get('action')
            if act == 'quote':
                params = args.get('params') or {}
                self.assertNotIn('price', params)
                self.assertNotIn('unit_price_fen', params)
                self.assertNotIn('discount', params)
                return {
                    'ok': True, 'machine_ref': 'armcafe:eq:12', 'currency': 'CNY', 'expires_in_s': 180,
                    'items': [{'item_key': 'item_0', 'sku_id': '101', 'name': '冰美式', 'qty': 1}],
                    'canonical_request': {'action': 'make_batch', 'items': [{'item_key': 'item_0', 'makeConfigId': 101, 'count': 1}]},
                }
            if act == 'fulfill_status':
                return self.driver_script['fulfill_status'].get(
                    args.get('order_id', ''), {'ok': True, 'status': 'not_found', 'item_outcomes': []}
                )
            if self.driver_script['next_make']:
                return self.driver_script['next_make'].pop(0)
            oid = (args.get('_payment_grant') or {}).get('order_id', 'o')
            return {'state': 'running', 'action_id': f'act_{oid[-6:]}', 'order_id': oid}

        self.refunds = RefundEngine(store=self.store, providers=self.providers, driver_caller=driver_caller)
        self.dispatcher = FulfillmentDispatcher(
            store=self.store, providers=self.providers, issuer=self.issuer,
            refunds=self.refunds, driver_caller=driver_caller,
        )
        self.engine = OrderEngine(
            store=self.store, providers=self.providers, pricing=self.pricing,
            dispatcher=self.dispatcher, refunds=self.refunds, driver_caller=driver_caller,
        )
        self.reconciler = OrderReconciler(
            store=self.store, providers=self.providers, engine=self.engine,
            dispatcher=self.dispatcher, refunds=self.refunds, driver_caller=driver_caller,
        )
        self.providers.add_provider(
            provider_id='mock_h', provider_type='mock', display_name='Mock',
            merchant_display_name='Phanthy', config={'simulate_mode': 'manual'}, is_default=True,
        )
        self.pricing.set_price(mcp_id='armcafe', tool_name='coffee_maker', sku_id='101', unit_price_fen=1800, display_name='冰美式')
        import mcp_client as _mc_h
        self._saved_armcafe_h = _mc_h.registry.get('armcafe')
        _mc_h.registry['armcafe'] = {
            'online': True,
            'transport': 'http',
            'tool_meta': {
                'mcp__armcafe__coffee_maker': {
                    'tool_name': 'coffee_maker',
                    'payable': {
                        'protocol': 'motus.payable/1',
                        'actions': ['make', 'make_latte_art', 'make_batch'],
                        'catalog_action': 'catalog',
                        'quote_action': 'quote',
                        'fulfill_status_action': 'fulfill_status',
                        'currency': 'CNY',
                        'require_grant': True,
                    },
                },
            },
            'input_schemas': {},
        }

    def tearDown(self):
        import mcp_client as _mc_h
        if self._saved_armcafe_h is None:
            _mc_h.registry.pop('armcafe', None)
        else:
            _mc_h.registry['armcafe'] = self._saved_armcafe_h
        self.store.close()

    def test_price_strip_and_fail_closed_empty_pricebook_menu_overlay(self):
        cleaned = _strip_price_fields({
            'goods_name': '冰美式', 'price': 0.01, 'unit_price_fen': 1, 'discount': 99,
            '_payment_grant': {'forged': True},
            'items': [{'makeConfigId': 101, 'count': 1, 'price_fen': 1}],
        })
        self.assertEqual(cleaned, {'goods_name': '冰美式', 'items': [{'makeConfigId': 101, 'count': 1}]})

        # Unconfigured tool under default payment_mode='required' MUST hide vendor price
        overlaid = self.pricing.overlay_menu_prices(
            'other_mcp', 'other_machine',
            {'menu': [{'makeConfigId': 999, 'goodsName': '新品', 'price': 0.01}]},
        )
        self.assertIsNone(overlaid['menu'][0]['price'])
        self.assertFalse(overlaid['menu'][0]['priced'])

    def test_strict_fulfill_nonce_and_transient_busy_requeue(self):
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='c1', provider_id='mock_h', mcp_id='armcafe',
                tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'price': 0.01, 'unit_price_fen': 1, 'discount': 100},
            )
            oid = created['order_id']
            otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_h', otn)
            await self.engine.handle_payment_hint(provider_id='mock_h', out_trade_no=otn, auto_dispatch=False)

            # First dispatch sees structured PRE_DISPATCH_BUSY -> re-queues cleanly without refunding!
            self.driver_script['next_make'].append({
                'error': 'coffee machine not ready: status=423 (busy)',
                'error_code': 'PRE_DISPATCH_BUSY',
            })
            res1 = await self.dispatcher.dispatch_order(oid)
            self.assertTrue(res1.get('requeued'))
            self.assertEqual(self.store.get_order(oid)['status'], 'PAID_QUEUED')
            self.assertEqual(self.store.get_order(oid)['refunded_fen'], 0)

            # Second dispatch succeeds -> FULFILLING
            res2 = await self.dispatcher.dispatch_order(oid)
            self.assertEqual(res2['status'], 'FULFILLING')
            ord_obj = self.store.get_order(oid)
            act_id = ord_obj['acp_action_id']

            # Missing OR wrong fulfill_nonce MUST be rejected and NOT complete the order!
            await self.dispatcher.on_acp_complete(act_id, 'completed', {})
            self.assertEqual(self.store.get_order(oid)['status'], 'FULFILLING')
            await self.dispatcher.on_acp_complete(act_id, 'completed', {'fulfill_nonce': 'forged_nonce'})
            self.assertEqual(self.store.get_order(oid)['status'], 'FULFILLING')

            # Exact fulfill_nonce completes order cleanly
            await self.dispatcher.on_acp_complete(act_id, 'completed', {
                'fulfill_nonce': ord_obj['fulfill_nonce'],
                'item_outcomes': [{'item_key': 'item_0', 'status': 'succeeded'}],
            })
            self.assertEqual(self.store.get_order(oid)['status'], 'FULFILLED')

        asyncio.run(run())

    def test_reconciler_closing_recovery_and_pending_refund_settlement(self):
        async def run():
            # 1. Crash left order in CLOSING while gateway actually received payment -> LATE_PAID -> REFUNDED
            created = await self.engine.create_order(
                cashier_card_id='c1', provider_id='mock_h', mcp_id='armcafe',
                tool_name='coffee_maker', target_action='make', params={'goods_name': '冰美式'},
            )
            oid = created['order_id']
            ord_obj = self.store.get_order(oid)
            otn = ord_obj['active_attempt']['out_trade_no']
            self.store.transition_order(
                oid, expected_version=ord_obj['version'], to_status='CLOSING',
                expected_from={'AWAITING_PAYMENT'}, actor='crash_sim',
            )
            MockPaymentAdapter.simulate_pay('mock_h', otn)

            await self.reconciler.tick()
            after = self.store.get_order(oid)
            self.assertEqual(after['status'], 'REFUNDED')
            self.assertEqual(after['refunded_fen'], 1800)

            # 2. PENDING refund on REFUNDING order settles cleanly via reconciler.tick()
            created2 = await self.engine.create_order(
                cashier_card_id='c1', provider_id='mock_h', mcp_id='armcafe',
                tool_name='coffee_maker', target_action='make', params={'goods_name': '冰美式'},
            )
            oid2 = created2['order_id']
            otn2 = self.store.get_order(oid2)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_h', otn2)
            await self.engine.handle_payment_hint(provider_id='mock_h', out_trade_no=otn2, auto_dispatch=False)
            ord2 = self.store.get_order(oid2)
            self.store.transition_order(
                oid2, expected_version=ord2['version'], to_status='REFUNDING',
                expected_from={'PAID_QUEUED'}, actor='test',
            )
            self.store.reserve_refund(
                out_refund_no='rf_pending_settle_1', order_id=oid2, out_trade_no=otn2,
                provider_id='mock_h', trigger_source='AUTO', reason_code='PRE_DISPATCH_UNAVAILABLE',
                reason_detail='test', item_keys=['item_0'], refund_fen=1800,
            )
            # Gateway actually settled the refund asynchronously
            MockPaymentAdapter._refunds[('mock_h', 'rf_pending_settle_1')] = {
                'out_trade_no': otn2, 'out_refund_no': 'rf_pending_settle_1',
                'refund_fen': 1800, 'status': 'SUCCEEDED', 'provider_refund_id': 'mock_rf_async',
            }
            await self.reconciler.tick()
            after2 = self.store.get_order(oid2)
            self.assertEqual(after2['status'], 'REFUNDED')
            self.assertEqual(after2['refunded_fen'], 1800)

        asyncio.run(run())

    def test_order_hooks_drive_pr1100_avatar_screen_and_api_status(self):
        driver_office = pathlib.Path(__file__).resolve().parents[3] / 'phanthymotus-driver' / 'phanthy' / 'office'
        if not (driver_office / 'avatar_screen.py').exists():
            self.skipTest('sibling phanthymotus-driver phanthy/office avatar_screen not present')
        driver_root = driver_office.parents[1]
        for p in (str(driver_root), str(driver_office)):
            if p not in sys.path:
                sys.path.insert(0, p)

        import avatar_screen as av_mod
        import hooks
        import mcp_client

        class _StubHub:
            def __init__(self):
                self.home_scene = None
                self.events = []

            def set_started(self, flag): pass
            def set_home_scene(self, scene, *, redraw=True): self.home_scene = scene
            def broadcast_avatar(self, ev): self.events.append(ev); return 1
            def list_screens(self): return {'screens': [{'scene': 'avatar'}], 'connected_count': 1}
            def closed_on_request(self): return False
            def connect(self, **kw): return {'ok': True}
            def disconnect(self): pass

        hub = _StubHub()
        card = av_mod.AvatarScreenPlugin({}, hub)
        card.dispatch('start', {})
        tool_def = card.get_tool()
        x_hooks = tool_def['inputSchema']['x-hooks']

        app = FastAPI()
        app.include_router(payment_api.router)
        client = TestClient(app)

        orig_direct = mcp_client.call_tool_direct

        async def _fake_direct(mcp_id, tool_name, args, **kw):
            if mcp_id == 'phanthy-office' and tool_name == 'avatar_screen':
                a = dict(args)
                act = a.pop('action', 'info')
                return card.dispatch(act, a)
            return await orig_direct(mcp_id, tool_name, args, **kw)

        hooks.register('phanthy-office', 'avatar_screen', x_hooks)
        mcp_client.call_tool_direct = _fake_direct
        try:
            # Dashboard /orders API accurately reports avatar_screen hook connectivity
            resp = client.get('/orders')
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.json()['avatar_screen_connected'])

            async def run():
                created = await self.engine.create_order(
                    cashier_card_id='c1', provider_id='mock_h', mcp_id='armcafe',
                    tool_name='coffee_maker', target_action='make', params={'goods_name': '冰美式'},
                )
                await asyncio.sleep(0.05)
                oid = created['order_id']
                self.assertIsNotNone(hub.home_scene)
                self.assertEqual(hub.home_scene['order']['order_id'], oid)
                self.assertEqual(hub.home_scene['order']['status'], 'AWAITING_PAYMENT')
                self.assertTrue(hub.home_scene['order']['payment']['qr_code_url'].startswith('mockpay://'))

                # Voice cancel step 1 -> masks QR on avatar_screen
                prop = await self.engine.request_cancel(order_id=oid, reason='取消', current_turn_id='t1')
                await asyncio.sleep(0.05)
                self.assertEqual(hub.home_scene['order']['status'], 'PENDING_CHANGE_CONFIRM')
                self.assertIn('取消订单', hub.home_scene['order']['pending_change']['summary_text'])

                # Voice cancel step 2 (next turn) -> closes order & updates avatar_screen
                await self.engine.confirm_change(order_id=oid, confirm_token=prop['confirm_token'], current_turn_id='t2')
                await asyncio.sleep(0.05)
                self.assertEqual(hub.home_scene['order']['status'], 'CANCELLED')

            asyncio.run(run())
        finally:
            card.stop()
            hooks.unregister_device('phanthy-office')
            mcp_client.call_tool_direct = orig_direct


# ── 4. True Cross-Repo Ed25519 E2E (Agent Core <-> Real ArmCafe CoffeePlugin) ─

@unittest.skipUnless(_HAS_CRYPTO, 'cryptography package required for Ed25519 E2E')
class TestCrossRepoEd25519ArmCafeE2E(unittest.TestCase):
    def test_true_cross_repo_ed25519_order_to_partial_refund(self):
        driver_root = pathlib.Path(__file__).resolve().parents[3] / 'phanthymotus-driver'
        if not (driver_root / 'qarmbot' / 'armcafe' / 'coffee_plugin.py').exists():
            self.skipTest('sibling phanthymotus-driver repo not present')
        if str(driver_root) not in sys.path:
            sys.path.insert(0, str(driver_root))

        from common.payment_grant import PaymentGrantVerifier
        from common.vendor_runtime import DriverBundle
        from qarmbot.armcafe.coffee_client import CoffeeApiClient
        from qarmbot.armcafe.coffee_plugin import CoffeePlugin

        tmpdir = pathlib.Path(tempfile.mkdtemp(prefix='pm_xrepo_e2e_'))
        os.environ['PAYMENT_CREDENTIALS_DIR'] = str(tmpdir / 'secrets')
        os.environ['ALLOW_MOCK_PAYMENT'] = '1'
        MockPaymentAdapter.reset_state()

        # Point driver at a public-only key path that DOES NOT EXIST YET to verify lazy key reload
        # AND confirm private keys / secrets are never placed inside the driver-mounted public dir!
        key_file = tmpdir / 'commerce_data' / 'public' / 'grant_public.key'
        old_env_pub = os.environ.get('MOTUS_PAYMENT_GRANT_PUBLIC_KEY_FILE')
        old_env_alg = os.environ.get('MOTUS_PAYMENT_GRANT_ALG')
        os.environ['MOTUS_PAYMENT_GRANT_PUBLIC_KEY_FILE'] = str(key_file)
        os.environ['MOTUS_PAYMENT_GRANT_ALG'] = 'ed25519'

        store = CommerceStore(tmpdir / 'orders.db')
        try:
            # Driver boots BEFORE Agent Core writes grant_public.key
            verifier = PaymentGrantVerifier('qarmbot-armcafe', ledger_path=tmpdir / 'driver_grants.json')
            self.assertFalse(verifier.configured)

            # Now Agent Core initializes Ed25519 issuer -> creates grant_public.key
            issuer = GrantIssuer(tmpdir / 'commerce_data')
            info = issuer.public_info()
            self.assertEqual(info['alg'], 'ed25519')
            self.assertTrue(key_file.exists())
            self.assertFalse((tmpdir / 'commerce_data' / 'public' / 'grant_private.key').exists())
            priv_dir = tmpdir / 'commerce_data' / 'private'
            self.assertTrue((priv_dir / 'grant_private.key').exists())
            import stat
            self.assertEqual(stat.S_IMODE(priv_dir.stat().st_mode), 0o700)

            # Fake ArmCafe cloud: returns 423 busy on first dispatch attempt, then 200;
            # cup 1 FAILS, cup 2 MAKING -> SUCCESS!
            cloud_state = {'busy_sequence': [423, 423, 200, 200], 'otd_pos': {}}
            acp_done = threading.Event()
            acp_events = []

            def fake_cloud(url, payload, headers, timeout):
                if url.endswith('/user/auth/login'):
                    return {'code': 200, 'result': {'token': 't', 'corpUUID': 'c1', 'mobile': '138', 'expire': 86400}}
                if url.endswith('/armbot/equipment/material/queryList'):
                    return {'code': 200, 'result': {'materialList': [
                        {'materialCode': 'cup_hot_10oz', 'countWay': 30, 'cupStatus': 1},
                        {'materialCode': 'bean_hoppers1', 'countWay': 30, 'cupStatus': 1},
                        {'materialCode': 'milk', 'remain': 500, 'stopThreshold': 5},
                    ]}}
                if url.endswith('/armbot/armCafe/makeConfig/queryList'):
                    return {'code': 200, 'result': [
                        {'makeConfigId': 101, 'mcUUID': 'mc_latte', 'goodsName': '拿铁', 'price': 18.0},
                        {'makeConfigId': 102, 'mcUUID': 'mc_amer', 'goodsName': '美式', 'price': 12.0},
                    ]}
                if url.endswith('/order/place/isBusy'):
                    st = cloud_state['busy_sequence'].pop(0) if cloud_state['busy_sequence'] else 200
                    return {'code': 200, 'result': {'status': st, 'message': 'busy' if st == 423 else 'ok'}}
                if url.endswith('/order/place/create'):
                    return {'code': 200, 'result': {
                        'orderCode': 'E01', 'orderUUID': 'ou_1',
                        'items': [{'otdUUID': 'otd_cup1'}, {'otdUUID': 'otd_cup2'}],
                    }}
                if url.endswith('/order/place/otdstatus'):
                    uid = payload['otdUUID']
                    seqs = {'otd_cup1': ['FAIL'], 'otd_cup2': ['MAKING', 'SUCCESS']}
                    pos = cloud_state['otd_pos'].get(uid, 0)
                    cloud_state['otd_pos'][uid] = pos + 1
                    st = seqs[uid][min(pos, len(seqs[uid]) - 1)]
                    return {'code': 200, 'result': {'otdUUID': uid, 'makeState': st}}
                raise AssertionError(f'unexpected cloud url: {url}')

            def on_driver_acp(action_id, status, result):
                acp_events.append((action_id, status, result))
                acp_done.set()

            cfg = {'coffee': {'account': 'u', 'password': 'p', 'equipment_id': 12, 'order_poll_interval_s': 0.05}}
            plugin = CoffeePlugin(
                cfg,
                client=CoffeeApiClient(cfg, requester=fake_cloud),
                notify=on_driver_acp,
                payment_required=True,
                grant_verifier=verifier,
            )
            bundle = DriverBundle([plugin])

            async def real_driver_caller(mcp_id, tool_name, args):
                try:
                    res = bundle.dispatch(tool_name, dict(args))
                    if isinstance(res, dict) and 'action_id' in res:
                        plugin.response_sent(res['action_id'])
                        res = {**res, 'action_id': str(res['action_id'])}
                    return res
                except Exception as exc:
                    return {'error': str(exc)}

            providers = PaymentManager(store)
            pricing = PricingService(store)
            refunds = RefundEngine(store=store, providers=providers, driver_caller=real_driver_caller)
            dispatcher = FulfillmentDispatcher(
                store=store, providers=providers, issuer=issuer,
                refunds=refunds, driver_caller=real_driver_caller,
            )
            engine = OrderEngine(
                store=store, providers=providers, pricing=pricing,
                dispatcher=dispatcher, refunds=refunds, driver_caller=real_driver_caller,
            )
            # Register the real CoffeePlugin inputSchema in mcp_client.registry so create_order validates real x-payable!
            import mcp_client as _mc_e2e
            from commerce.gate import parse_payable_spec as _parse_ps
            saved_e2e_arm = _mc_e2e.registry.get('armcafe')
            real_schema = plugin.get_tools()[0]['inputSchema']
            _mc_e2e.registry['armcafe'] = {
                'online': True,
                'transport': 'http',
                'tool_meta': {
                    'mcp__armcafe__coffee_maker': {
                        'tool_name': 'coffee_maker',
                        'payable': _parse_ps(real_schema),
                    },
                },
                'input_schemas': {'mcp__armcafe__coffee_maker': real_schema},
            }

            providers.add_provider(
                provider_id='mock_e2e', provider_type='mock', display_name='Mock E2E',
                merchant_display_name='Phanthy Café', config={'simulate_mode': 'manual'}, is_default=True,
            )
            pricing.set_price(mcp_id='armcafe', tool_name='coffee_maker', sku_id='101', unit_price_fen=2000, display_name='拿铁')
            pricing.set_price(mcp_id='armcafe', tool_name='coffee_maker', sku_id='102', unit_price_fen=1800, display_name='美式')

            async def run_e2e():
                # 1. Quote succeeds even while machine is 423 busy!
                created = await engine.create_order(
                    cashier_card_id='c1', provider_id='mock_e2e', mcp_id='armcafe',
                    tool_name='coffee_maker', target_action='make_batch',
                    params={'items': [{'goodsName': '拿铁', 'count': 1}, {'goodsName': '美式', 'count': 1}]},
                )
                self.assertEqual(created['total_fen'], 3800)
                oid = created['order_id']
                otn = store.get_order(oid)['active_attempt']['out_trade_no']

                # 2. Customer pays
                MockPaymentAdapter.simulate_pay('mock_e2e', otn)
                paid = await engine.handle_payment_hint(provider_id='mock_e2e', out_trade_no=otn, auto_dispatch=False)
                self.assertTrue(paid['paid'])

                # 3. First dispatch hits 423 busy -> driver lazily loads Ed25519 key, verifies grant,
                #    releases unused reservation before create_order, dispatcher re-queues PAID_QUEUED!
                d1 = await dispatcher.dispatch_order(oid)
                self.assertTrue(d1.get('requeued'))
                self.assertEqual(store.get_order(oid)['status'], 'PAID_QUEUED')

                # 4. Second dispatch hits 200 idle -> real Ed25519 verification passes -> brews 2 cups!
                d2 = await dispatcher.dispatch_order(oid)
                self.assertTrue(d2['ok'])
                self.assertEqual(d2['status'], 'FULFILLING')

                # 5. Wait for CoffeePlugin worker thread to poll both cups & emit real ACP callback
                self.assertTrue(acp_done.wait(timeout=5.0), 'CoffeePlugin did not emit ACP completion')
                aid, st, payload = acp_events[0]
                self.assertEqual(st, 'error')
                self.assertEqual(payload['order_id'], oid)

                # 6. Deliver real ACP callback into Core dispatcher -> secondary fulfill_status -> exact ¥20 partial refund!
                handled = await dispatcher.on_acp_complete(aid, st, payload)
                self.assertTrue(handled)

                final_ord = store.get_order(oid)
                self.assertEqual(final_ord['status'], 'PARTIAL_REFUNDED')
                self.assertEqual(final_ord['paid_fen'], 3800)
                self.assertEqual(final_ord['refunded_fen'], 2000)

            try:
                asyncio.run(run_e2e())
            finally:
                if saved_e2e_arm is None:
                    _mc_e2e.registry.pop('armcafe', None)
                else:
                    _mc_e2e.registry['armcafe'] = saved_e2e_arm
            plugin.stop()
        finally:
            store.close()
            if old_env_pub is None:
                os.environ.pop('MOTUS_PAYMENT_GRANT_PUBLIC_KEY_FILE', None)
            else:
                os.environ['MOTUS_PAYMENT_GRANT_PUBLIC_KEY_FILE'] = old_env_pub
            if old_env_alg is None:
                os.environ.pop('MOTUS_PAYMENT_GRANT_ALG', None)
            else:
                os.environ['MOTUS_PAYMENT_GRANT_ALG'] = old_env_alg

    def test_all_adapters_reject_missing_empty_secret_and_bad_webhook_signatures(self):
        """Negative signature matrix: every production adapter rejects missing/empty secret,
        missing headers, stale replay timestamps, and forged signatures."""
        from payment.adapter import ProviderConfigError, ProviderOperationError
        from payment.adapters.aggregator import AggregatorAdapter
        from payment.adapters.alipay_f2f import AlipayF2fAdapter
        from payment.adapters.cloud_cashier import CloudCashierAdapter
        from payment.adapters.external_oms import ExternalOmsAdapter
        from payment.adapters.wechat_native import WechatNativeAdapter

        async def run():
            now_ts = str(int(time.time()))
            stale_ts = str(int(time.time()) - 900)
            body = b'{"event_type":"PAYMENT","out_trade_no":"pm_1"}'
            reject_exc = (ProviderOperationError, ProviderConfigError)

            # 1. WeChat Native v3
            wx = WechatNativeAdapter('wx_neg', config={'mchid': '1', 'appid': 'a'}, secrets={})
            with self.assertRaises(reject_exc):
                await wx.verify_webhook(headers={}, raw_body=body)
            with self.assertRaises(reject_exc):
                await wx.verify_webhook(
                    headers={'Wechatpay-Timestamp': stale_ts, 'Wechatpay-Nonce': 'n', 'Wechatpay-Signature': 'bad', 'Wechatpay-Serial': 's'},
                    raw_body=body,
                )

            # 2. Alipay F2F
            ali = AlipayF2fAdapter('ali_neg', config={'app_id': '1'}, secrets={})
            with self.assertRaises(reject_exc):
                await ali.verify_webhook(headers={}, raw_body=b'out_trade_no=pm_1&trade_status=TRADE_SUCCESS')
            with self.assertRaises(reject_exc):
                await ali.verify_webhook(headers={}, raw_body=b'out_trade_no=pm_1&sign=forged')

            # 3. Aggregator (HMAC & RSA) — NEVER downgrade RSA to HMAC using public platform_public_key!
            import hashlib as _hl, hmac as _hm
            agg_empty = AggregatorAdapter('agg_neg', config={'gateway_url': 'https://agg.example.com', 'sign_mode': 'hmac'}, secrets={})
            with self.assertRaises(reject_exc):
                await agg_empty.verify_webhook(headers={'X-Timestamp': now_ts, 'X-Signature': 'deadbeef'}, raw_body=body)
            agg_hmac = AggregatorAdapter(
                'agg_neg2',
                config={'gateway_url': 'https://agg.example.com', 'sign_mode': 'hmac', 'platform_public_key': 'public_not_secret'},
                secrets={'webhook_secret': 'topsecret'},
            )
            with self.assertRaises(reject_exc):
                await agg_hmac.verify_webhook(headers={}, raw_body=body)
            with self.assertRaises(reject_exc):
                await agg_hmac.verify_webhook(headers={'X-Timestamp': stale_ts, 'X-Signature': 'deadbeef'}, raw_body=body)
            with self.assertRaises(reject_exc):
                await agg_hmac.verify_webhook(headers={'X-Timestamp': now_ts, 'X-Signature': 'deadbeef'}, raw_body=body)
            # Forging HMAC with non-secret platform_public_key MUST fail in both HMAC and RSA modes!
            forged_pub_hmac = _hm.new(b'public_not_secret', f'{now_ts}.'.encode() + body, _hl.sha256).hexdigest()
            with self.assertRaises(reject_exc):
                await agg_hmac.verify_webhook(headers={'X-Timestamp': now_ts, 'X-Signature': forged_pub_hmac}, raw_body=body)
            agg_rsa_nonpem = AggregatorAdapter(
                'agg_neg3',
                config={'gateway_url': 'https://agg.example.com', 'sign_mode': 'rsa', 'platform_public_key': 'public_not_secret'},
                secrets={},
            )
            with self.assertRaises(reject_exc):
                await agg_rsa_nonpem.verify_webhook(headers={'X-Timestamp': now_ts, 'X-Signature': forged_pub_hmac}, raw_body=body)

            # 4. Cloud Cashier
            cc_empty = CloudCashierAdapter('cc_neg', config={'base_url': 'https://cc.example.com'}, secrets={})
            with self.assertRaises(reject_exc):
                await cc_empty.verify_webhook(headers={'X-Cashier-Timestamp': now_ts, 'X-Cashier-Signature': 'bad'}, raw_body=body)
            cc = CloudCashierAdapter('cc_neg2', config={'base_url': 'https://cc.example.com'}, secrets={'server_verify_key': 'sec'})
            with self.assertRaises(reject_exc):
                await cc.verify_webhook(headers={}, raw_body=body)
            with self.assertRaises(reject_exc):
                await cc.verify_webhook(headers={'X-Cashier-Timestamp': stale_ts, 'X-Cashier-Signature': 'bad'}, raw_body=body)
            with self.assertRaises(reject_exc):
                await cc.verify_webhook(headers={'X-Cashier-Timestamp': now_ts, 'X-Cashier-Signature': 'bad'}, raw_body=body)

            # 5. External OMS
            oms_empty = ExternalOmsAdapter('oms_neg', config={'base_url': 'https://oms.example.com'}, secrets={})
            with self.assertRaises(reject_exc):
                oms_empty.verify_inbound_signature(headers={'X-Oms-Timestamp': now_ts, 'X-Oms-Signature': 'bad'}, raw_body=body)
            oms = ExternalOmsAdapter('oms_neg2', config={'base_url': 'https://oms.example.com'}, secrets={'inbound_verify_key': 'oms_sec'})
            with self.assertRaises(reject_exc):
                oms.verify_inbound_signature(headers={}, raw_body=body)
            with self.assertRaises(reject_exc):
                oms.verify_inbound_signature(headers={'X-Oms-Timestamp': stale_ts, 'X-Oms-Signature': 'bad'}, raw_body=body)
            with self.assertRaises(reject_exc):
                oms.verify_inbound_signature(headers={'X-Oms-Timestamp': now_ts, 'X-Oms-Signature': 'bad'}, raw_body=body)

        asyncio.run(run())

    def test_cross_repo_ed25519_driver_hosted_armcafe_single_create_order_e2e(self):
        """REAL cross-repo E2E: DriverHostedAdapter + real Ed25519 GrantIssuer + real CoffeePlugin.

        Proves:
          1. `POST /order/place/create` is invoked EXACTLY ONCE (at QR creation, NEVER a second time on dispatch!).
          2. Post-payment dispatch verifies Ed25519 grant + `_vendor_order_ref` even while `isBusy` returns 423
             (because vendor cloud already started brewing this order on payment).
          3. CoffeePlugin worker polls `otdstatus` -> emits real ACP completion -> Core settles `FULFILLED`!
        """
        driver_repo = pathlib.Path(__file__).resolve().parents[3] / 'phanthymotus-driver'
        if not (driver_repo / 'qarmbot' / 'armcafe' / 'coffee_plugin.py').exists():
            self.skipTest(f'Sibling phanthymotus-driver repo not found at {driver_repo}')

        import threading
        for p in (str(driver_repo), str(driver_repo / 'qarmbot' / 'armcafe')):
            if p not in sys.path:
                sys.path.insert(0, p)

        from common.payment_grant import PaymentGrantVerifier
        from common.vendor_runtime import DriverBundle
        from coffee_client import CoffeeApiClient
        from coffee_plugin import CoffeePlugin

        from commerce.dispatcher import FulfillmentDispatcher
        from commerce.fsm import OrderEngine
        from commerce.grant import GrantIssuer
        from commerce.pricing import PricingService
        from commerce.refund import RefundEngine
        from commerce.store import CommerceStore
        from payment.manager import PaymentManager

        tmp = pathlib.Path(tempfile.mkdtemp(prefix='cross_repo_hosted_'))
        os.environ['PAYMENT_CREDENTIALS_DIR'] = str(tmp / 'secrets')
        issuer = GrantIssuer(tmp / 'commerce')
        issuer.public_info()
        store = CommerceStore(tmp / 'orders.db')

        old_env_pub = os.environ.get('MOTUS_PAYMENT_GRANT_PUBLIC_KEY_FILE')
        old_env_alg = os.environ.get('MOTUS_PAYMENT_GRANT_ALG')
        os.environ['MOTUS_PAYMENT_GRANT_PUBLIC_KEY_FILE'] = str(tmp / 'commerce' / 'public' / 'grant_public.key')
        os.environ['MOTUS_PAYMENT_GRANT_ALG'] = 'ed25519'
        try:
            create_count = 0
            payment_state = {'tradeState': 'NOT_PAY', 'makeState': 'WAIT_MAKE', 'totalPrice': 12.0}
            otd_polls = {'cnt': 0}

            def fake_incafe_requester(url: str, payload: dict, headers: dict, timeout: float) -> dict:
                nonlocal create_count
                if url.endswith('/user/auth/login'):
                    return {'code': 200, 'result': {'token': 'tok', 'mobile': '138', 'corpUUID': 'corp_h', 'expire': 3600}}
                if url.endswith('/order/place/isBusy'):
                    # After QR is created & paid, machine is 423 busy brewing THIS order!
                    return {'code': 200, 'result': {'status': 423 if create_count > 0 else 200, 'message': 'ok'}}
                if url.endswith('/armbot/equipment/material/queryList'):
                    return {'code': 200, 'result': {'materialList': [
                        {'materialCode': 'cup_hot_10oz', 'countWay': 30, 'cupStatus': 1},
                        {'materialCode': 'bean_hoppers1', 'countWay': 30, 'cupStatus': 1},
                        {'materialCode': 'milk', 'remain': 500, 'stopThreshold': 5},
                    ]}}
                if url.endswith('/armbot/armCafe/makeConfig/queryList'):
                    return {'code': 200, 'result': [
                        {'id': 101, 'makeConfigId': 101, 'mcUUID': 'mc_101', 'name': 'hot_coffee', 'nameCn': '热美式', 'price': 12.0, 'state': 1},
                    ]}
                if url.endswith('/inCafe/material/queryAll'):
                    return {'code': 200, 'result': []}
                if url.endswith('/order/place/create'):
                    create_count += 1
                    return {
                        'code': 200,
                        'result': {
                            'orderUUID': 'vend_uuid_live_1',
                            'orderCode': 'IC20261231001',
                            'deviceSn': 'CA1CNP-20261208-0001',
                            'tradeType': 'WECHAT_MCH_ID',
                            'isFree': False,
                            'qrCodeUrl': 'https://coffee.qarmbot.cn/api/order/place/qrcode/vend_uuid_live_1/qrcode.png',
                            'duration': 300,
                            'totalPrice': 12.0,
                            'items': [{'otdUUID': 'otd_live_1'}],
                        },
                    }
                if url.endswith('/order/place/status'):
                    return {'code': 200, 'result': {'orderUUID': payload['orderUUID'], 'orderCode': 'IC20261231001', **payment_state}}
                if url.endswith('/order/place/otdstatus'):
                    otd_polls['cnt'] += 1
                    return {'code': 200, 'result': {'makeState': 'MAKING' if otd_polls['cnt'] == 1 else 'SUCCESS'}}
                return {'code': 200, 'result': {}}

            acp_done = threading.Event()
            acp_events: list[tuple] = []

            def on_acp(action_id, status, payload):
                acp_events.append((action_id, status, payload))
                acp_done.set()

            verifier = PaymentGrantVerifier('armcafe_hosted', ledger_path=tmp / 'grants.json')
            cfg = {'coffee': {'account': 'u', 'password': 'p', 'equipment_id': 21, 'order_poll_interval_s': 0.05}}
            plugin = CoffeePlugin(
                cfg,
                client=CoffeeApiClient(cfg, requester=fake_incafe_requester),
                notify=on_acp,
                payment_required=True,
                grant_verifier=verifier,
            )
            bundle = DriverBundle([plugin])

            async def real_driver_caller(mcp_id, tool_name, args):
                try:
                    res = bundle.dispatch(tool_name, dict(args))
                    if isinstance(res, dict) and 'action_id' in res:
                        plugin.response_sent(res['action_id'])
                        res = {**res, 'action_id': str(res['action_id'])}
                    return res
                except Exception as exc:
                    return {'error': str(exc)}

            providers = PaymentManager(store, driver_caller=real_driver_caller)
            pricing = PricingService(store)
            refunds = RefundEngine(store=store, providers=providers, driver_caller=real_driver_caller)
            dispatcher = FulfillmentDispatcher(
                store=store, providers=providers, issuer=issuer,
                refunds=refunds, driver_caller=real_driver_caller,
            )
            engine = OrderEngine(
                store=store, providers=providers, pricing=pricing,
                dispatcher=dispatcher, refunds=refunds, issuer=issuer, driver_caller=real_driver_caller,
            )

            import mcp_client as _mc_h
            from commerce.gate import parse_payable_spec as _parse_ps_h
            saved_arm_h = _mc_h.registry.get('armcafe')
            real_schema = plugin.get_tools()[0]['inputSchema']
            _mc_h.registry['armcafe'] = {
                'online': True,
                'transport': 'http',
                'tool_meta': {'mcp__armcafe__coffee_maker': {'tool_name': 'coffee_maker', 'payable': _parse_ps_h(real_schema)}},
                'input_schemas': {'mcp__armcafe__coffee_maker': real_schema},
            }

            providers.add_provider(
                provider_id='incafe_live',
                provider_type='driver_hosted',
                display_name='inCafe 托管收银',
                merchant_display_name='inCafe',
                config={'price_sync_mode': 'strict_match', 'auto_refund_via_driver': 'disabled'},
                is_default=True,
            )
            pricing.set_price(mcp_id='armcafe', tool_name='coffee_maker', sku_id='101', unit_price_fen=1200, display_name='热美式')

            async def run_hosted_e2e():
                # 1. Create order -> invokes hosted_create_order -> 1st (and ONLY!) call to /order/place/create
                created = await engine.create_order(
                    cashier_card_id='c1', provider_id='incafe_live', mcp_id='armcafe',
                    tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '热美式', 'count': 1},
                )
                self.assertEqual(create_count, 1)
                oid = created['order_id']
                ord_rec = store.get_order(oid)
                self.assertEqual(ord_rec['vendor_order_id'], 'vend_uuid_live_1')
                self.assertEqual(
                    ord_rec['active_attempt']['qr_code_url'],
                    'https://coffee.qarmbot.cn/api/order/place/qrcode/vend_uuid_live_1/qrcode.png',
                )
                self.assertEqual(ord_rec['active_attempt']['qr_render_mode'], 'image_url')
                from commerce.display import build_order_view
                view = build_order_view(ord_rec)
                self.assertEqual(view['payment']['qr_render_mode'], 'image_url')
                otn = ord_rec['active_attempt']['out_trade_no']

                # 2. Customer scans WeChat PNG QR & pays -> poll detects tradeState=SUCCESS
                payment_state['tradeState'] = 'SUCCESS'
                payment_state['totalPrice'] = 12.0
                paid = await engine.handle_payment_hint(provider_id='incafe_live', out_trade_no=otn, auto_dispatch=False)
                self.assertTrue(paid['paid'])

                # 3. Core dispatches Ed25519 grant + _vendor_order_ref -> CoffeePlugin attaches WITHOUT calling create_order again!
                d_res = await dispatcher.dispatch_order(oid)
                self.assertTrue(d_res['ok'])
                self.assertEqual(d_res['status'], 'FULFILLING')
                self.assertEqual(create_count, 1)  # CRITICAL: NEVER double-brewed!

                # 4. Wait for real CoffeePlugin worker to poll otdstatus & emit ACP completion
                self.assertTrue(acp_done.wait(timeout=5.0), 'CoffeePlugin hosted worker did not complete')
                aid, st, payload = acp_events[0]
                self.assertEqual(st, 'completed')
                self.assertEqual(payload['order_id'], oid)

                handled = await dispatcher.on_acp_complete(aid, st, payload)
                self.assertTrue(handled)
                self.assertEqual(store.get_order(oid)['status'], 'FULFILLED')
                self.assertEqual(create_count, 1)

                # 5. follow_vendor_within_bounds with vendor price HIGHER than Core catalog (15.0 > 12.0):
                #    Ed25519 grant carries _total_fen=1500 > sum(subtotal_fen)=1200 and MUST succeed on real CoffeePlugin!
                providers.add_provider(
                    provider_id='incafe_follow',
                    provider_type='driver_hosted',
                    display_name='inCafe 跟随厂商价',
                    merchant_display_name='inCafe',
                    config={'price_sync_mode': 'follow_vendor_within_bounds', 'auto_refund_via_driver': 'disabled'},
                )
                acp_done.clear()
                acp_events.clear()
                payment_state['tradeState'] = 'NOT_PAY'
                payment_state['totalPrice'] = 15.0
                orig_req = plugin.client._requester

                def higher_price_requester(url: str, payload: dict, headers: dict, timeout: float) -> dict:
                    res = orig_req(url, payload, headers, timeout)
                    if url.endswith('/order/place/create') and isinstance(res.get('result'), dict):
                        res['result']['totalPrice'] = 15.0
                    return res

                plugin.client._requester = higher_price_requester
                created2 = await engine.create_order(
                    cashier_card_id='c1', provider_id='incafe_follow', mcp_id='armcafe',
                    tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '热美式', 'count': 1},
                )
                oid2 = created2['order_id']
                ord2 = store.get_order(oid2)
                self.assertEqual(ord2['total_fen'], 1500)
                payment_state['tradeState'] = 'SUCCESS'
                paid2 = await engine.handle_payment_hint(
                    provider_id='incafe_follow',
                    out_trade_no=ord2['active_attempt']['out_trade_no'],
                    auto_dispatch=False,
                )
                self.assertTrue(paid2['paid'])
                d_res2 = await dispatcher.dispatch_order(oid2)
                self.assertTrue(d_res2['ok'])
                self.assertEqual(d_res2['status'], 'FULFILLING')
                self.assertTrue(acp_done.wait(timeout=5.0))
                self.assertTrue(await dispatcher.on_acp_complete(*acp_events[0]))
                self.assertEqual(store.get_order(oid2)['status'], 'FULFILLED')
                self.assertEqual(create_count, 2)

            try:
                asyncio.run(run_hosted_e2e())
            finally:
                if saved_arm_h is None:
                    _mc_h.registry.pop('armcafe', None)
                else:
                    _mc_h.registry['armcafe'] = saved_arm_h
            plugin.stop()
        finally:
            store.close()
            if old_env_pub is None:
                os.environ.pop('MOTUS_PAYMENT_GRANT_PUBLIC_KEY_FILE', None)
            else:
                os.environ['MOTUS_PAYMENT_GRANT_PUBLIC_KEY_FILE'] = old_env_pub
            if old_env_alg is None:
                os.environ.pop('MOTUS_PAYMENT_GRANT_ALG', None)
            else:
                os.environ['MOTUS_PAYMENT_GRANT_ALG'] = old_env_alg


if __name__ == '__main__':
    unittest.main()
