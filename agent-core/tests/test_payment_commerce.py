"""Comprehensive unit & integration tests for PhanthyMotus payment & commerce engine.

Covers all Phase 1 security, FSM, pricing, refund, race-condition, and external OMS requirements.
Run:
  cd agent-core && python -m unittest tests/test_payment_commerce.py
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import pathlib
import stat
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))

_TMP_ROOT = pathlib.Path(tempfile.mkdtemp(prefix='pm_pay_test_'))
os.environ['DB_PATH'] = str(_TMP_ROOT / 'data.db')
os.environ['COMMERCE_DB_PATH'] = str(_TMP_ROOT / 'orders.db')
os.environ['PAYMENT_CREDENTIALS_DIR'] = str(_TMP_ROOT / 'secrets')
os.environ['COMMERCE_DATA_DIR'] = str(_TMP_ROOT / 'commerce_data')
os.environ['ALLOW_MOCK_PAYMENT'] = '1'

from fastapi import FastAPI
from fastapi.testclient import TestClient

import auth
import config
import mcp_client
from api import payment as payment_api
from commerce.display import render_qr_png_bytes
from commerce.dispatcher import FulfillmentDispatcher
from commerce.fsm import OrderEngine, OrderError
from commerce.gate import is_action_payment_blocked, parse_payable_spec
from commerce.grant import GrantIssuer, compute_quote_hash
from commerce.pricing import PricingError, PricingService
from commerce.reconciler import OrderReconciler
from commerce.refund import RefundEngine, RefundError
from commerce.store import CommerceStore
from payment import vault
from payment.adapter import ProviderConfigError
from payment.adapters.mock import MockPaymentAdapter
from payment.manager import PaymentManager


def _make_fake_coffee_driver():
    """In-memory mock of an x-payable coffee_maker driver."""
    state = {
        'quote_calls': 0,
        'make_calls': [],
        'fulfill_statuses': {},
        'next_make_response': None,
        'raise_on_make': None,
    }

    async def caller(mcp_id: str, tool_name: str, args: dict) -> dict:
        act = args.get('action')
        if act == 'catalog':
            return {
                'ok': True,
                'currency': 'CNY',
                'machine_ref': 'armcafe:eq:12',
                'items': [
                    {'sku_id': '101', 'name': '冰美式', 'available': True, 'ref_price_fen': 1800},
                    {'sku_id': '102', 'name': '热拿铁', 'available': True, 'ref_price_fen': 2000},
                ],
            }
        if act == 'quote':
            state['quote_calls'] += 1
            params = args.get('params') or {}
            raw_items = params.get('items')
            if not raw_items:
                gname = params.get('goods_name') or '冰美式'
                cnt = int(params.get('count') or 1)
                sku = '102' if '拿铁' in str(gname) else '101'
                raw_items = [{'goodsName': gname, 'makeConfigId': int(sku), 'count': cnt}]
            quoted = []
            canonical_items = []
            idx = 0
            for it in raw_items:
                sku = str(it.get('makeConfigId') or it.get('sku_id') or ('102' if '拿铁' in str(it.get('goodsName') or it.get('goods_name') or '') else '101'))
                gname = it.get('goodsName') or it.get('goods_name') or ('热拿铁' if sku == '102' else '冰美式')
                for _ in range(int(it.get('qty') or it.get('count') or 1)):
                    ik = f'item_{idx}'
                    idx += 1
                    quoted.append({'item_key': ik, 'sku_id': sku, 'name': gname, 'qty': 1, 'spec': {'makeConfigId': int(sku)}})
                    canonical_items.append({'item_key': ik, 'makeConfigId': int(sku), 'goodsName': gname, 'count': 1})
            return {
                'ok': True,
                'machine_ref': 'armcafe:eq:12',
                'currency': 'CNY',
                'expires_in_s': 180,
                'items': quoted,
                'canonical_request': {'action': 'make_batch', 'items': canonical_items},
            }
        if act == 'fulfill_status':
            oid = args.get('order_id', '')
            return state['fulfill_statuses'].get(oid, {'ok': True, 'order_id': oid, 'status': 'not_found', 'item_outcomes': []})
        if act in ('make', 'make_latte_art', 'make_batch'):
            state['make_calls'].append(dict(args))
            if state['raise_on_make'] is not None:
                raise state['raise_on_make']
            if state['next_make_response'] is not None:
                resp = state['next_make_response']
                state['next_make_response'] = None
                return resp
            grant = args.get('_payment_grant') or {}
            oid = grant.get('order_id', 'unknown')
            action_id = f'coffee_make_{oid[-8:]}'
            return {'state': 'running', 'action_id': action_id, 'order_id': oid}
        return {'error': f'unexpected action: {act}'}

    return caller, state


class TestPaymentCommerceEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmpdir = pathlib.Path(tempfile.mkdtemp(prefix='pm_pay_case_'))
        os.environ['PAYMENT_CREDENTIALS_DIR'] = str(self.tmpdir / 'secrets')
        os.environ['ALLOW_MOCK_PAYMENT'] = '1'
        MockPaymentAdapter.reset_state()

        self.store = CommerceStore(self.tmpdir / 'orders.db')
        self.providers = PaymentManager(self.store)
        self.pricing = PricingService(self.store)
        self.issuer = GrantIssuer(self.tmpdir / 'commerce_data')
        self.driver_caller, self.driver_state = _make_fake_coffee_driver()
        self.refunds = RefundEngine(store=self.store, providers=self.providers, driver_caller=self.driver_caller)
        self.dispatcher = FulfillmentDispatcher(
            store=self.store, providers=self.providers, issuer=self.issuer,
            refunds=self.refunds, driver_caller=self.driver_caller,
        )
        self.engine = OrderEngine(
            store=self.store, providers=self.providers, pricing=self.pricing,
            dispatcher=self.dispatcher, refunds=self.refunds, driver_caller=self.driver_caller,
        )
        self.reconciler = OrderReconciler(
            store=self.store, providers=self.providers, engine=self.engine,
            dispatcher=self.dispatcher, refunds=self.refunds, driver_caller=self.driver_caller,
        )

        # Seed default Mock provider + Core pricebook
        self.providers.add_provider(
            provider_id='mock_main',
            provider_type='mock',
            display_name='Mock 收银台',
            merchant_display_name='Phanthy 智能咖啡吧',
            config={'simulate_mode': 'manual'},
            is_default=True,
        )
        self.pricing.set_price(mcp_id='armcafe', tool_name='coffee_maker', sku_id='101',
                               unit_price_fen=1800, display_name='冰美式')
        self.pricing.set_price(mcp_id='armcafe', tool_name='coffee_maker', sku_id='102',
                               unit_price_fen=2000, display_name='热拿铁')

        # Register armcafe/coffee_maker x-payable spec in live registry (restored in tearDown)
        self._saved_armcafe_reg = mcp_client.registry.get('armcafe')
        mcp_client.registry['armcafe'] = {
            'online': True,
            'transport': 'http',
            'tool_meta': {
                'mcp__armcafe__coffee_maker': {
                    'tool_name': 'coffee_maker',
                    'payable': {
                        'protocol': 'motus.payable/1',
                        'actions': ['make', 'make_latte_art', 'make_batch'],
                        'default_action': 'make_batch',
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
        if self._saved_armcafe_reg is None:
            mcp_client.registry.pop('armcafe', None)
        else:
            mcp_client.registry['armcafe'] = self._saved_armcafe_reg
        self.store.close()

    # ── 1. Provider Security & Credential Isolation ──────────────────────────

    def test_mock_provider_blocked_without_env_flag(self):
        os.environ['ALLOW_MOCK_PAYMENT'] = '0'
        try:
            with self.assertRaises(ProviderConfigError):
                self.providers.add_provider(
                    provider_id='mock_forbidden',
                    provider_type='mock',
                    display_name='Mock',
                    merchant_display_name='Test',
                )
            self.assertNotIn('mock', self.providers.list_schemas())
        finally:
            os.environ['ALLOW_MOCK_PAYMENT'] = '1'

    def test_provider_secrets_isolated_0600_and_write_only(self):
        item = self.providers.add_provider(
            provider_id='cloud_prod',
            provider_type='cloud_cashier',
            display_name='门店云收银',
            merchant_display_name='Phanthy 展厅咖啡吧',
            config={'base_url': 'https://cashier.example.com', 'store_id': 's01'},
            secrets={'api_key': 'super_secret_api_key', 'server_verify_key': 'verify_hmac_secret'},
        )
        # Never returned in API representation
        serialized = json.dumps(item, ensure_ascii=False)
        self.assertNotIn('super_secret_api_key', serialized)
        self.assertNotIn('verify_hmac_secret', serialized)
        self.assertEqual(item['secret_configured'], {'api_key': True, 'server_verify_key': True})

        # Stored in isolated 0600 file
        secret_file = pathlib.Path(os.environ['PAYMENT_CREDENTIALS_DIR']) / 'cloud_prod.json'
        self.assertTrue(secret_file.exists())
        mode = stat.S_IMODE(secret_file.stat().st_mode)
        self.assertEqual(mode, 0o600)

        # Updating non-secret field with empty secrets preserves existing secrets
        self.providers.update_provider('cloud_prod', display_name='门店云收银V2', secrets={'api_key': ''})
        loaded = vault.load_secrets('cloud_prod')
        self.assertEqual(loaded['api_key'], 'super_secret_api_key')

        # Plaintext HTTP URL rejected
        with self.assertRaises(ProviderConfigError):
            self.providers.add_provider(
                provider_id='cloud_bad_http',
                provider_type='cloud_cashier',
                display_name='Bad HTTP',
                merchant_display_name='Bad',
                config={'base_url': 'http://cashier.example.com', 'store_id': 's01'},
                secrets={'api_key': 'k1', 'server_verify_key': 'k2'},
            )

    def test_delete_provider_blocked_when_active_orders_exist(self):
        asyncio.run(self.engine.create_order(
            cashier_card_id='cashier_1', provider_id='mock_main',
            mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
            params={'goods_name': '冰美式', 'count': 1},
        ))
        with self.assertRaises(RuntimeError):
            self.providers.delete_provider('mock_main')

    # ── 2. Unified Core Pricing & Fail-Closed Guards ─────────────────────────

    def test_unpriced_sku_fails_closed_and_large_drop_requires_confirm(self):
        # Catalog sync adds SKU 103 with unit_price_fen=None (must NOT overwrite 101!)
        self.pricing.sync_catalog_items(
            mcp_id='armcafe', tool_name='coffee_maker',
            catalog_items=[
                {'sku_id': '101', 'name': '冰美式', 'available': True, 'ref_price_fen': 9900},
                {'sku_id': '103', 'name': '新品燕麦拿铁', 'available': True, 'ref_price_fen': 2200},
            ],
        )
        # Operator price on 101 untouched
        self.assertEqual(self.store.get_price_entry('armcafe', 'coffee_maker', '101')['unit_price_fen'], 1800)
        # Unpriced 103 fails closed
        with self.assertRaises(PricingError) as ctx:
            self.pricing.price_quoted_items(
                mcp_id='armcafe', tool_name='coffee_maker',
                quoted_items=[{'item_key': 'item_0', 'sku_id': '103', 'name': '新品燕麦拿铁', 'qty': 1}],
            )
        self.assertEqual(ctx.exception.code, 'unpriced_sku')

        # >50% price drop blocked without confirm_large_drop=True
        with self.assertRaises(PricingError) as drop_ctx:
            self.pricing.set_price(mcp_id='armcafe', tool_name='coffee_maker', sku_id='101', unit_price_fen=500)
        self.assertEqual(drop_ctx.exception.code, 'confirm_large_drop_required')
        updated = self.pricing.set_price(
            mcp_id='armcafe', tool_name='coffee_maker', sku_id='101', unit_price_fen=500, confirm_large_drop=True,
        )
        self.assertEqual(updated['unit_price_fen'], 500)

        # Menu overlay returns Core authoritative price (¥5.00), using declared sku_field or generic sku_id
        overlaid = self.pricing.overlay_menu_prices(
            'armcafe', 'coffee_maker',
            {'menu': [{'makeConfigId': 101, 'goodsName': '冰美式', 'price': 18.0}]},
            sku_field='makeConfigId',
        )
        self.assertEqual(overlaid['menu'][0]['price'], 5.0)
        self.assertEqual(overlaid['menu'][0]['price_fen'], 500)
        overlaid_generic = self.pricing.overlay_menu_prices(
            'armcafe', 'coffee_maker',
            {'menu': [{'sku_id': '101', 'name': '冰美式', 'price': 18.0}]},
        )
        self.assertEqual(overlaid_generic['menu'][0]['price_fen'], 500)

    # ── 3. Cross-Turn Voice Two-Step Confirmation & Close-Before-Reissue ─────

    def test_cross_turn_cancel_and_modify_reissue(self):
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make_batch',
                params={'items': [
                    {'goodsName': '冰美式', 'makeConfigId': 101, 'count': 1},
                    {'goodsName': '热拿铁', 'makeConfigId': 102, 'count': 1},
                ]},
            )
            self.assertEqual(created['total_fen'], 3800)
            oid = created['order_id']

            # Step 1: Request modify (partial cancel: keep only 冰美式) in turn_1
            prop = await self.engine.request_modify(
                order_id=oid,
                new_params={'items': [{'goodsName': '冰美式', 'makeConfigId': 101, 'count': 1}]},
                current_turn_id='turn_1',
            )
            self.assertEqual(prop['status'], 'PENDING_CHANGE_CONFIRM')
            self.assertEqual(prop['new_total_fen'], 1800)
            token = prop['confirm_token']

            # Security check: LLM trying to self-confirm in SAME turn_1 MUST fail!
            with self.assertRaises(OrderError) as same_turn_err:
                await self.engine.confirm_change(order_id=oid, confirm_token=token, current_turn_id='turn_1')
            self.assertEqual(same_turn_err.exception.code, 'same_turn_confirm_forbidden')

            # Abort restores AWAITING_PAYMENT
            aborted = await self.engine.abort_change(order_id=oid, confirm_token=token, current_turn_id='turn_2')
            self.assertEqual(aborted['status'], 'AWAITING_PAYMENT')

            # Re-propose in turn_3, confirm in turn_4 -> closes old order & creates replacement order!
            prop2 = await self.engine.request_modify(
                order_id=oid,
                new_params={'items': [{'goodsName': '冰美式', 'makeConfigId': 101, 'count': 1}]},
                current_turn_id='turn_3',
            )
            reissued = await self.engine.confirm_change(
                order_id=oid, confirm_token=prop2['confirm_token'], current_turn_id='turn_4',
            )
            self.assertTrue(reissued['ok'])
            self.assertEqual(reissued['replaced_order_id'], oid)
            self.assertEqual(reissued['total_fen'], 1800)
            self.assertNotEqual(reissued['order_id'], oid)

            old_ord = self.store.get_order(oid)
            self.assertEqual(old_ord['status'], 'CANCELLED')
            new_ord = self.store.get_order(reissued['order_id'])
            self.assertEqual(new_ord['parent_order_id'], oid)
            self.assertEqual(new_ord['status'], 'AWAITING_PAYMENT')

        asyncio.run(run())

    # ── 4. Close-Before-Reissue Race -> Late Payment Auto-Refund ─────────────

    def test_close_race_already_paid_triggers_safe_auto_refund(self):
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            ord_obj = self.store.get_order(oid)
            out_trade_no = ord_obj['active_attempt']['out_trade_no']

            prop = await self.engine.request_cancel(order_id=oid, reason='不想喝了', current_turn_id='turn_a')

            # Race! Customer scans and pays old QR right before close_order lands at gateway
            MockPaymentAdapter.simulate_pay('mock_main', out_trade_no)

            res = await self.engine.confirm_change(
                order_id=oid, confirm_token=prop['confirm_token'], current_turn_id='turn_b',
            )
            self.assertTrue(res.get('late_paid'))
            self.assertEqual(res['status'], 'REFUNDED')
            final_ord = self.store.get_order(oid)
            self.assertEqual(final_ord['paid_fen'], 1800)
            self.assertEqual(final_ord['refunded_fen'], 1800)
            # Zero cups were ever brewed for the cancelled order!
            self.assertEqual(len(self.driver_state['make_calls']), 0)

        asyncio.run(run())

    # ── 5. Query-as-Truth Amount Mismatch + Snapshot-at-Quote ────────────────

    def test_query_amount_mismatch_rejected_and_price_change_does_not_break_inflight(self):
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            out_trade_no = self.store.get_order(oid)['active_attempt']['out_trade_no']

            # Admin changes price while customer is scanning (Snapshot-at-Quote must keep 1800 valid!)
            self.pricing.set_price(mcp_id='armcafe', tool_name='coffee_maker', sku_id='101', unit_price_fen=2200)

            # Tampered / short payment (100 fen instead of 1800) MUST be rejected!
            MockPaymentAdapter.simulate_pay('mock_main', out_trade_no, paid_fen=100)
            with self.assertRaises(OrderError) as mismatch:
                await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=out_trade_no, auto_dispatch=False)
            self.assertEqual(mismatch.exception.code, 'amount_mismatch')

            # Exact original snapshot amount (1800 fen) succeeds even though live price is now 2200!
            MockPaymentAdapter.simulate_pay('mock_main', out_trade_no, paid_fen=1800)
            paid = await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=out_trade_no, auto_dispatch=False)
            self.assertTrue(paid['paid'])
            self.assertEqual(self.store.get_order(oid)['status'], 'PAID_QUEUED')

        asyncio.run(run())

    # ── 6. 2-Cup Partial Failure -> Secondary Check -> Exact Partial Refund ──

    def test_two_cup_partial_failure_exact_partial_refund_and_fulfilled_lock(self):
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make_batch',
                params={'items': [
                    {'goodsName': '冰美式', 'makeConfigId': 101, 'count': 1},
                    {'goodsName': '热拿铁', 'makeConfigId': 102, 'count': 1},
                ]},
            )
            oid = created['order_id']
            out_trade_no = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', out_trade_no)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=out_trade_no, auto_dispatch=False)

            disp = await self.dispatcher.dispatch_order(oid)
            self.assertTrue(disp['ok'])
            action_id = disp['action_id']
            ord_obj = self.store.get_order(oid)
            self.assertEqual(ord_obj['status'], 'FULFILLING')
            self.assertEqual(len(self.driver_state['make_calls']), 1)
            self.assertIn('_payment_grant', self.driver_state['make_calls'][0])

            # Driver reports item_0 (¥18) succeeded and item_1 (¥20) failed;
            # fulfill_status secondary check confirms the exact same outcome!
            outcomes = [
                {'item_key': 'item_0', 'vendor_ref': 'otd_1', 'status': 'succeeded'},
                {'item_key': 'item_1', 'vendor_ref': 'otd_2', 'status': 'failed', 'reason': 'milk empty'},
            ]
            self.driver_state['fulfill_statuses'][oid] = {
                'ok': True, 'order_id': oid, 'status': 'partial_failed', 'item_outcomes': outcomes,
            }
            handled = await self.dispatcher.on_acp_complete(action_id, 'error', {
                'order_id': oid,
                'fulfill_nonce': ord_obj['fulfill_nonce'],
                'item_outcomes': outcomes,
            })
            self.assertTrue(handled)

            final_ord = self.store.get_order(oid)
            self.assertEqual(final_ord['status'], 'PARTIAL_REFUNDED')
            self.assertEqual(final_ord['paid_fen'], 3800)
            self.assertEqual(final_ord['refunded_fen'], 2000)

            # Now test a fully FULFILLED order is permanently locked against AUTO refund
            created2 = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid2 = created2['order_id']
            otn2 = self.store.get_order(oid2)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn2)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn2, auto_dispatch=False)
            disp2 = await self.dispatcher.dispatch_order(oid2)
            ord2 = self.store.get_order(oid2)
            await self.dispatcher.on_acp_complete(disp2['action_id'], 'completed', {
                'order_id': oid2,
                'fulfill_nonce': ord2['fulfill_nonce'],
                'item_outcomes': [{'item_key': 'item_0', 'vendor_ref': 'otd_9', 'status': 'succeeded'}],
            })
            self.assertEqual(self.store.get_order(oid2)['status'], 'FULFILLED')

            with self.assertRaises(RefundError) as lock_err:
                await self.refunds.auto_refund(oid2, reason_code='DRIVER_CONFIRMED_ITEM_FAIL', reason_detail='spoof')
            self.assertEqual(lock_err.exception.code, 'fulfilled_locked')

            # Operator manual refund IS allowed with mandatory reason
            man = await self.refunds.manual_refund(oid2, reason='顾客反馈口感不佳，店长同意售后退全款')
            self.assertTrue(man['ok'])
            self.assertEqual(self.store.get_order(oid2)['status'], 'REFUNDED')

        asyncio.run(run())

    # ── 7. Circuit Breaker Trips -> Pauses New Orders ────────────────────────

    def test_circuit_breaker_trips_and_pauses_new_orders(self):
        async def run():
            # Configure tight single-refund limit (¥10.00 = 1000 fen)
            self.providers.update_provider(
                'mock_main',
                risk_limits={'max_single_auto_refund_fen': 1000},
            )
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},  # ¥18.00 > ¥10.00 limit
            )
            oid = created['order_id']
            otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn, auto_dispatch=False)

            # Machine offline pre-dispatch (structured error_code) -> triggers auto_refund -> exceeds single limit -> trips breaker!
            self.driver_state['next_make_response'] = {
                'error': 'device armcafe offline',
                'error_code': 'PRE_DISPATCH_UNAVAILABLE',
            }
            await self.dispatcher.dispatch_order(oid)

            ord_after = self.store.get_order(oid)
            self.assertEqual(ord_after['status'], 'REFUND_MANUAL')
            self.assertEqual(ord_after['refunded_fen'], 0)
            breaker = self.store.get_circuit_breaker('armcafe', 'coffee_maker')
            self.assertTrue(breaker['paused'])

            # New orders MUST be blocked while breaker is tripped!
            with self.assertRaises(OrderError) as paused_err:
                await self.engine.create_order(
                    cashier_card_id='cashier_1', provider_id='mock_main',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式', 'count': 1},
                )
            self.assertEqual(paused_err.exception.code, 'circuit_breaker_paused')

        asyncio.run(run())

    # ── 8. Ambiguous Dispatch -> Reconcile (Never Blind-Refund) ──────────────

    def test_ambiguous_dispatch_reconciles_safely(self):
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn, auto_dispatch=False)

            # Simulate read timeout after RPC sent -> must enter NEEDS_RECONCILIATION, NOT blind refund!
            self.driver_state['raise_on_make'] = TimeoutError('read timed out')
            disp = await self.dispatcher.dispatch_order(oid)
            self.driver_state['raise_on_make'] = None
            self.assertTrue(disp.get('needs_reconciliation'))
            self.assertEqual(self.store.get_order(oid)['status'], 'NEEDS_RECONCILIATION')
            self.assertEqual(self.store.get_order(oid)['refunded_fen'], 0)

            # Reconciler asks driver fulfill_status -> driver confirms not_found -> safe auto-refund!
            self.driver_state['fulfill_statuses'][oid] = {'ok': True, 'order_id': oid, 'status': 'not_found', 'item_outcomes': []}
            rec = await self.reconciler.reconcile_order(oid)
            self.assertEqual(rec['resolved'], 'not_found_refunded')
            self.assertEqual(self.store.get_order(oid)['status'], 'REFUNDED')
            self.assertEqual(self.store.get_order(oid)['refunded_fen'], 1800)

        asyncio.run(run())

    # ── 9. External OMS Inbound Paid Order + SKU Mapping ─────────────────────

    def test_external_oms_inbound_paid_order_dedup_and_queue(self):
        async def run():
            self.providers.add_provider(
                provider_id='oms_store1',
                provider_type='external_oms',
                display_name='门店小程序 OMS',
                merchant_display_name='Phanthy 咖啡',
                config={'base_url': 'https://oms.example.com', 'store_id': 's1', 'auth_type': 'bearer',
                        'refund_policy': 'auto_refund_via_oms'},
                secrets={'api_key': 'oms_out_key', 'inbound_verify_key': 'oms_in_secret'},
            )
            self.store.upsert_sku_mapping(
                provider_id='oms_store1', external_sku='MP_LATTE_HOT',
                mcp_id='armcafe', tool_name='coffee_maker', sku_id='102', display_name='小程序热拿铁',
            )
            payload = {
                'external_order_id': 'MP202612300001',
                'currency': 'CNY',
                'paid_fen': 1990,
                'pickup_code': 'W01',
                'items': [{'external_sku': 'MP_LATTE_HOT', 'qty': 1, 'unit_price_fen': 2000}],
            }
            res1 = await self.engine.ingest_external_order(provider_id='oms_store1', payload=payload, auto_dispatch=False)
            self.assertTrue(res1['ok'])
            self.assertEqual(res1['order']['status'], 'PAID_QUEUED')
            self.assertEqual(res1['order']['paid_fen'], 1990)

            # Duplicate webhook delivery with same external_order_id is idempotent!
            res2 = await self.engine.ingest_external_order(provider_id='oms_store1', payload=payload, auto_dispatch=False)
            self.assertTrue(res2.get('idempotent_replay'))
            self.assertEqual(res2['order']['id'], res1['order']['id'])

        asyncio.run(run())

    # ── 10. Core Gate & LLM Schema Cutting + API Auth Enforcement ────────────

    def test_core_gate_cuts_paid_actions_from_llm_and_blocks_bypass(self):
        payable_spec = parse_payable_spec({
            'x-payable': {
                'protocol': 'motus.payable/1',
                'actions': ['make', 'make_latte_art', 'make_batch'],
                'catalog_action': 'catalog',
                'quote_action': 'quote',
                'fulfill_status_action': 'fulfill_status',
                'require_grant': True,
            }
        })
        self.assertIsNotNone(payable_spec)
        meta = {'type': 'actuator', 'payable': payable_spec, 'mcp_id': 'armcafe', 'tool_name': 'coffee_maker'}

        # Split paid subtools hidden from LLM
        self.assertIsNone(mcp_client.present_to_llm(
            {'name': 'mcp__armcafe__coffee_maker__make', 'parameters': {'type': 'object', 'properties': {}}},
            meta, split_action='make',
        ))
        self.assertIsNone(mcp_client.present_to_llm(
            {'name': 'mcp__armcafe__coffee_maker__quote', 'parameters': {'type': 'object', 'properties': {}}},
            meta, split_action='quote',
        ))
        # Read-only menu subtool remains visible!
        menu_presented = mcp_client.present_to_llm(
            {'name': 'mcp__armcafe__coffee_maker__menu', 'parameters': {'type': 'object', 'properties': {}}},
            meta, split_action='menu',
        )
        self.assertIsNotNone(menu_presented)

        # Direct call on untrusted paths is ALWAYS blocked while payment is enforced
        blocked, msg = is_action_payment_blocked('armcafe', 'coffee_maker', 'make', payable_spec)
        self.assertTrue(blocked)
        self.assertIn('收费动作', msg)

    def test_payment_rest_api_enforces_access_token_fail_closed(self):
        app = FastAPI()
        app.include_router(payment_api.router)
        client = TestClient(app)

        old_token = auth._token
        old_enabled = auth._auth_enabled
        try:
            # No ACCESS_TOKEN -> write endpoints MUST fail closed with 403!
            auth._token = ''
            auth._auth_enabled = False
            resp = client.post('/payment/providers', json={
                'id': 'p1', 'provider_type': 'mock', 'display_name': 'M', 'merchant_display_name': 'M',
            })
            self.assertEqual(resp.status_code, 403)

            # With ACCESS_TOKEN -> wrong token gets 401, right token succeeds
            auth._token = 'secret_dash_token'
            auth._auth_enabled = True
            resp_bad = client.post(
                '/payment/providers',
                headers={'Authorization': 'Bearer wrong'},
                json={'id': 'p1', 'provider_type': 'mock', 'display_name': 'M', 'merchant_display_name': 'M'},
            )
            self.assertEqual(resp_bad.status_code, 401)
            resp_schemas = client.get('/payment/providers/schemas')
            self.assertEqual(resp_schemas.status_code, 200)
            self.assertIn('cloud_cashier', resp_schemas.json()['schemas'])

            # Verify auth_middleware protects read endpoints (/api/orders, /api/orders/active, /api/orders/{id})
            root = FastAPI()
            root.middleware('http')(auth.auth_middleware)
            root.mount('/api', app)
            root_client = TestClient(root)
            for path in ('/api/orders', '/api/orders/active', '/api/orders/ord_nonexistent'):
                self.assertEqual(root_client.get(path).status_code, 401, path)
        finally:
            auth._token = old_token
            auth._auth_enabled = old_enabled

    # ── 11. Review Regression Tests (Structured Error Codes, OMS Clamping, Refund Safety) ─

    def test_dispatcher_branches_only_on_structured_error_code_never_prose(self):
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn, auto_dispatch=False)

            # Unstructured error prose containing 'busy', 'invalid', 'missing', 'status=423' MUST NOT blind-refund!
            self.driver_state['next_make_response'] = {
                'error': 'post-pour sensor invalid/missing while arm busy (status=423)',
            }
            disp = await self.dispatcher.dispatch_order(oid)
            self.assertTrue(disp.get('needs_reconciliation'))
            self.assertEqual(self.store.get_order(oid)['status'], 'NEEDS_RECONCILIATION')
            self.assertEqual(self.store.get_order(oid)['refunded_fen'], 0)

            # Fail-closed ACP completion when expected fulfill_nonce is missing
            ord_obj = self.store.get_order(oid)
            self.store._connect().execute('UPDATE orders SET fulfill_nonce = NULL, acp_action_id = ? WHERE id = ?', ('act_nononce', oid))
            await self.dispatcher.on_acp_complete('act_nononce', 'completed', {'fulfill_nonce': ''})
            self.assertEqual(self.store.get_order(oid)['status'], 'NEEDS_RECONCILIATION')

        asyncio.run(run())

    def test_external_oms_enforces_policy_bounds_and_matches_prices_by_sku_id(self):
        async def run():
            self.providers.add_provider(
                provider_id='oms_sec',
                provider_type='external_oms',
                display_name='OMS Security',
                merchant_display_name='Phanthy',
                config={'base_url': 'https://oms.example.com', 'store_id': 's1', 'auth_type': 'bearer',
                        'refund_policy': 'auto_refund_via_oms'},
                secrets={'api_key': 'k1', 'inbound_verify_key': 'k2'},
            )
            self.store.upsert_sku_mapping(
                provider_id='oms_sec', external_sku='EXT_AMER',
                mcp_id='armcafe', tool_name='coffee_maker', sku_id='101',
            )
            self.store.upsert_sku_mapping(
                provider_id='oms_sec', external_sku='EXT_LATTE',
                mcp_id='armcafe', tool_name='coffee_maker', sku_id='102',
            )

            # 1. Policy max_order_total_fen / min_unit_price_fen clamped!
            self.pricing.set_policy(
                mcp_id='armcafe', tool_name='coffee_maker',
                min_unit_price_fen=500, max_unit_price_fen=5000, max_order_total_fen=4000,
            )
            with self.assertRaises(OrderError) as low_err:
                await self.engine.ingest_external_order(provider_id='oms_sec', payload={
                    'external_order_id': 'E_LOW', 'paid_fen': 100,
                    'items': [{'external_sku': 'EXT_AMER', 'qty': 1, 'unit_price_fen': 100}],
                }, auto_dispatch=False)
            self.assertEqual(low_err.exception.code, 'price_out_of_bounds')

            with self.assertRaises(OrderError) as high_err:
                await self.engine.ingest_external_order(provider_id='oms_sec', payload={
                    'external_order_id': 'E_HIGH', 'paid_fen': 5400,
                    'items': [{'external_sku': 'EXT_AMER', 'qty': 3, 'unit_price_fen': 1800}],
                }, auto_dispatch=False)
            self.assertEqual(high_err.exception.code, 'order_total_exceeded')

            # 2. Driver returns quoted_items in REVERSED order -> prices MUST match by sku_id, NOT index!
            async def reversed_quote_caller(mcp_id, tool_name, args):
                if args.get('action') == 'quote':
                    return {
                        'ok': True, 'machine_ref': 'armcafe:eq:12', 'currency': 'CNY', 'expires_in_s': 180,
                        'items': [
                            {'item_key': 'item_0', 'sku_id': '102', 'name': '热拿铁', 'qty': 1},
                            {'item_key': 'item_1', 'sku_id': '101', 'name': '冰美式', 'qty': 1},
                        ],
                        'canonical_request': {'action': 'make_batch', 'items': []},
                    }
                return {'error': 'unexpected'}

            eng_rev = OrderEngine(
                store=self.store, providers=self.providers, pricing=self.pricing,
                dispatcher=self.dispatcher, refunds=self.refunds, driver_caller=reversed_quote_caller,
            )
            res = await eng_rev.ingest_external_order(provider_id='oms_sec', payload={
                'external_order_id': 'E_REV', 'paid_fen': 3800,
                'items': [
                    {'external_sku': 'EXT_AMER', 'qty': 1, 'unit_price_fen': 1800},
                    {'external_sku': 'EXT_LATTE', 'qty': 1, 'unit_price_fen': 2000},
                ],
            }, auto_dispatch=False)
            by_sku = {it['sku_id']: it['allocated_paid_fen'] for it in res['order']['items']}
            self.assertEqual(by_sku, {'101': 1800, '102': 2000})

            # 3. Driver drops an out-of-stock item from quote -> fail closed (quote_item_mismatch)!
            async def dropped_quote_caller(mcp_id, tool_name, args):
                return {
                    'ok': True, 'machine_ref': 'armcafe:eq:12', 'currency': 'CNY', 'expires_in_s': 180,
                    'items': [{'item_key': 'item_0', 'sku_id': '101', 'name': '冰美式', 'qty': 1}],
                    'canonical_request': {'action': 'make_batch', 'items': []},
                }

            eng_drop = OrderEngine(
                store=self.store, providers=self.providers, pricing=self.pricing,
                dispatcher=self.dispatcher, refunds=self.refunds, driver_caller=dropped_quote_caller,
            )
            with self.assertRaises(OrderError) as drop_err:
                await eng_drop.ingest_external_order(provider_id='oms_sec', payload={
                    'external_order_id': 'E_DROP', 'paid_fen': 3800,
                    'items': [
                        {'external_sku': 'EXT_AMER', 'qty': 1, 'unit_price_fen': 1800},
                        {'external_sku': 'EXT_LATTE', 'qty': 1, 'unit_price_fen': 2000},
                    ],
                }, auto_dispatch=False)
            self.assertEqual(drop_err.exception.code, 'quote_item_mismatch')

        asyncio.run(run())

    def test_refund_reservation_never_strands_order_and_duplicate_manual_raises_refund_error(self):
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make_batch',
                params={'items': [
                    {'goodsName': '冰美式', 'makeConfigId': 101, 'count': 1},
                    {'goodsName': '热拿铁', 'makeConfigId': 102, 'count': 1},
                ]},
            )
            oid = created['order_id']
            otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn, auto_dispatch=False)

            # Refund item_0 via manual refund
            man1 = await self.refunds.manual_refund(oid, reason='少做一杯', item_keys=['item_0'])
            self.assertTrue(man1['ok'])
            self.assertEqual(self.store.get_order(oid)['status'], 'PARTIAL_REFUNDED')

            # Duplicate manual refund on ALREADY-REFUNDED item_0 raises RefundError (400 at API, not 500!)
            with self.assertRaises(RefundError) as dup_err:
                await self.refunds.manual_refund(oid, reason='重复点退款', item_keys=['item_0'])
            self.assertEqual(dup_err.exception.code, 'item_already_refunded')

            # Auto-refund on already-refunded item_0 raises RefundError and does NOT strand order in REFUNDING!
            with self.assertRaises(RefundError):
                await self.refunds.auto_refund(
                    oid, reason_code='PRE_DISPATCH_UNAVAILABLE', reason_detail='dup', item_keys=['item_0'],
                )
            self.assertEqual(self.store.get_order(oid)['status'], 'PARTIAL_REFUNDED')

            # Monotonic display_code & pure-stdlib QR PNG bytes
            c1 = self.store.next_display_code()
            c2 = self.store.next_display_code()
            self.assertNotEqual(c1, c2)
            png = render_qr_png_bytes('https://example.com/pay/test')
            if png is not None:  # qrcode package installed
                self.assertTrue(png.startswith(b'\x89PNG\r\n\x1a\n'))

        asyncio.run(run())

    def test_spoofed_payment_grant_blocked_at_core_gate_and_stripped(self):
        """Prompt-injected LLM/manual calls passing `_payment_grant` MUST be blocked at Core."""
        from commerce.gate import strip_internal_commerce_args

        coffee_schema = {
            'type': 'object',
            'properties': {'action': {'type': 'string'}, 'goods_name': {'type': 'string'}},
            'x-payable': {
                'protocol': 'motus.payable/1',
                'actions': ['make', 'make_latte_art', 'make_batch'],
                'catalog_action': 'catalog',
                'quote_action': 'quote',
                'fulfill_status_action': 'fulfill_status',
                'require_grant': True,
            },
        }
        payable = parse_payable_spec(coffee_schema)
        spoofed_args = {
            'action': 'make',
            'goods_name': '冰美式',
            '_payment_grant': {'v': 1, 'sig': 'forged'},
            '_priced_items': [{'item_key': 'item_0', 'unit_price_fen': 1}],
            '_total_fen': 1,
        }
        strip_internal_commerce_args(spoofed_args)
        self.assertNotIn('_payment_grant', spoofed_args)
        self.assertNotIn('_priced_items', spoofed_args)
        self.assertNotIn('_total_fen', spoofed_args)

        old_reg = dict(mcp_client.registry)
        mcp_client.registry.clear()
        mcp_client.registry['armcafe'] = {
            'url': 'http://127.0.0.1:19999/mcp',
            'connected': True,
            'tool_meta': {
                'mcp__armcafe__coffee_maker': {
                    'type': 'actuator',
                    'tool_name': 'coffee_maker',
                    'payable': payable,
                },
            },
            'input_schemas': {'mcp__armcafe__coffee_maker': coffee_schema},
        }
        try:
            res = asyncio.run(mcp_client.call_tool(
                'mcp__armcafe__coffee_maker',
                {'action': 'make', 'goods_name': '冰美式', '_payment_grant': 'x'},
            ))
            self.assertIsInstance(res, mcp_client.ToolCallError)
            self.assertIn('禁止绕过收银台直调', str(res))
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(old_reg)

    def test_second_payment_after_awaiting_payment_auto_refunds_and_never_swallows(self):
        """A distinct second paid attempt on a FULFILLED order MUST auto-refund + alert, never swallow."""
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            first_otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', first_otn)
            paid_res = await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=first_otn, auto_dispatch=False)
            self.assertTrue(paid_res['paid'])
            await self.dispatcher.dispatch_order(oid)
            ord_cur = self.store.get_order(oid)
            await self.dispatcher.on_acp_complete(
                ord_cur['acp_action_id'], 'completed',
                {'order_id': oid, 'fulfill_nonce': ord_cur['fulfill_nonce'],
                 'item_outcomes': [{'item_key': 'item_0', 'status': 'succeeded'}]},
            )
            self.assertEqual(self.store.get_order(oid)['status'], 'FULFILLED')

            # 1. Idempotent webhook retry for the ORIGINAL out_trade_no must NOT refund
            retry = await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=first_otn, auto_dispatch=False)
            self.assertTrue(retry.get('idempotent'))
            self.assertFalse(retry.get('duplicate_payment'))

            # 2. A SECOND distinct out_trade_no settles PAID while order is ALREADY FULFILLED
            second_otn = f'dup_otn_{oid[-8:]}'
            adapter = self.providers.get_adapter('mock_main')
            await adapter.create_qr_order(
                out_trade_no=second_otn, amount_fen=1800, currency='CNY',
                description='dup', expires_in_s=180,
            )
            now_ts = time.time()
            with self.store._lock:
                self.store._connect().execute(
                    """
                    INSERT INTO payment_attempts (
                        id, order_id, out_trade_no, provider_id, amount_fen,
                        qr_code_url, status, expires_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
                    """,
                    (f'att_{second_otn}', oid, second_otn, 'mock_main', 1800, f'mockpay://{second_otn}', now_ts + 180, now_ts),
                )
                self.store._connect().commit()
            MockPaymentAdapter.simulate_pay('mock_main', second_otn)

            dup_res = await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=second_otn, auto_dispatch=False)
            self.assertTrue(dup_res.get('duplicate_payment'))
            self.assertTrue(dup_res['refund_result']['ok'])
            self.assertEqual(dup_res['refund_result']['status'], 'SUCCEEDED')
            # Primary order stays FULFILLED and audit log records DUPLICATE_PAYMENT_REFUNDED
            final_ord = self.store.get_order(oid)
            self.assertEqual(final_ord['status'], 'FULFILLED')
            events = [e['event_type'] for e in self.store.list_audit_log(oid)]
            self.assertIn('DUPLICATE_PAYMENT_DETECTED', events)
            self.assertIn('DUPLICATE_PAYMENT_REFUNDED', events)

        asyncio.run(run())

    def test_confirm_change_keeps_proposal_pending_on_close_failure_and_allows_retry(self):
        """If gateway close fails during MODIFY confirm, proposal stays PENDING and retry succeeds."""
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            prop = await self.engine.request_modify(
                order_id=oid,
                new_params={'goods_name': '热拿铁', 'count': 1},
                current_turn_id='turn_1',
            )
            token = prop['confirm_token']

            orig_close = MockPaymentAdapter.close_order
            calls = {'n': 0}

            async def flaky_close(self_adapter, otn):
                calls['n'] += 1
                if calls['n'] == 1:
                    raise RuntimeError('transient gateway timeout')
                return await orig_close(self_adapter, otn)

            MockPaymentAdapter.close_order = flaky_close
            try:
                with self.assertRaises(OrderError) as ctx:
                    await self.engine.confirm_change(
                        order_id=oid, confirm_token=token, current_turn_id='turn_2',
                    )
                self.assertEqual(ctx.exception.code, 'close_failed')
                # Proposal MUST still be PENDING (not CONFIRMED) so retry works!
                pc = self.store.get_pending_change(token)
                self.assertEqual(pc['status'], 'PENDING')

                # Retry confirm_change with same token -> closes old order & creates modified order!
                res2 = await self.engine.confirm_change(
                    order_id=oid, confirm_token=token, current_turn_id='turn_2',
                )
                self.assertEqual(res2['replaced_order_id'], oid)
                self.assertEqual(self.store.get_order(oid)['status'], 'CANCELLED')
                self.assertEqual(self.store.get_pending_change(token)['status'], 'CONFIRMED')
                self.assertEqual(res2['total_fen'], 2000)
            finally:
                MockPaymentAdapter.close_order = orig_close

        asyncio.run(run())

    def test_external_oms_ignores_payload_queue_cap_and_kick_next_queued_is_true_fifo(self):
        """External OMS cannot override Core queue cap via payload; kick_next_queued picks true oldest > 20."""
        self.providers.add_provider(
            provider_id='oms_cap',
            provider_type='external_oms',
            display_name='OMS Cap Test',
            merchant_display_name='OMS Cap',
            config={'base_url': 'https://oms.example.com', 'store_id': 's1', 'auth_type': 'bearer',
                    'refund_policy': 'report_failure_only'},
            secrets={'api_key': 'k_out', 'inbound_verify_key': 'k_cap'},
        )
        self.store.upsert_sku_mapping(
            provider_id='oms_cap', external_sku='EXT_AM',
            mcp_id='armcafe', tool_name='coffee_maker', sku_id='101', display_name='冰美式',
        )
        base_ts = time.time() - 1000
        for i in range(25):
            oid = f'ord_fifo_{i:02d}'
            self.store.create_order_with_attempt(
                order={
                    'id': oid, 'status': 'PAID_QUEUED', 'cashier_card_id': 'cashier_1',
                    'provider_id': 'mock_main', 'mcp_id': 'armcafe', 'tool_name': 'coffee_maker',
                    'target_action': 'make', 'currency': 'CNY', 'total_fen': 1800, 'paid_fen': 1800,
                    'quote_hash': f'qh_{i}', 'machine_ref': 'armcafe:eq:12',
                    'canonical_request': {'action': 'make', 'goods_name': '冰美式'},
                    'display_code': f'F{i:03d}', 'origin_channel': 'voice',
                    'expires_at': time.time() + 180,
                },
                items=[{
                    'id': f'oi_{i}', 'item_key': 'item_0', 'sku_id': '101', 'name': '冰美式', 'qty': 1,
                    'list_price_fen': 1800, 'unit_price_fen': 1800, 'subtotal_fen': 1800, 'allocated_paid_fen': 1800,
                }],
            )
            with self.store._lock:
                self.store._connect().execute('UPDATE orders SET created_at = ? WHERE id = ?', (base_ts + i, oid))
                self.store._connect().commit()

        # 1. External OMS passing max_queued_paid_orders=9999 MUST be ignored & blocked by Core cap
        with self.assertRaises(OrderError) as ctx:
            asyncio.run(self.engine.ingest_external_order(
                provider_id='oms_cap',
                payload={
                    'external_order_id': 'ext_overflow_1',
                    'max_queued_paid_orders': 9999,
                    'paid_fen': 1800,
                    'items': [{'external_sku': 'EXT_AM', 'qty': 1, 'unit_price_fen': 1800}],
                },
                auto_dispatch=False,
            ))
        self.assertEqual(ctx.exception.code, 'queue_full')

        # 2. get_oldest_order_by_status returns true oldest (#00) even with 25 queued orders (>20!)
        oldest = self.store.get_oldest_order_by_status('PAID_QUEUED', mcp_id='armcafe', tool_name='coffee_maker')
        self.assertIsNotNone(oldest)
        self.assertEqual(oldest['id'], 'ord_fifo_00')

    def test_grant_issuer_never_silently_downgrades_to_hmac_on_stray_env(self):
        """A stray MOTUS_PAYMENT_GRANT_HMAC_KEY without explicit MOTUS_PAYMENT_GRANT_ALG must keep Ed25519."""
        old_alg = os.environ.pop('MOTUS_PAYMENT_GRANT_ALG', None)
        old_hmac = os.environ.get('MOTUS_PAYMENT_GRANT_HMAC_KEY')
        os.environ['MOTUS_PAYMENT_GRANT_HMAC_KEY'] = 'stray_hmac_secret'
        try:
            issuer = GrantIssuer(self.tmpdir / 'commerce_no_downgrade')
            info = issuer.public_info()
            self.assertEqual(info['alg'], 'ed25519')
        finally:
            if old_alg is not None:
                os.environ['MOTUS_PAYMENT_GRANT_ALG'] = old_alg
            if old_hmac is not None:
                os.environ['MOTUS_PAYMENT_GRANT_HMAC_KEY'] = old_hmac
            else:
                os.environ.pop('MOTUS_PAYMENT_GRANT_HMAC_KEY', None)

    def test_reconciler_escalates_ambiguous_driver_status_to_manual_review(self):
        """When driver fulfill_status reports `ambiguous`, Core escalates straight to MANUAL_REVIEW."""
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn, auto_dispatch=False)
            ord_q = self.store.get_order(oid)
            self.store.transition_order(
                oid, expected_version=ord_q['version'], to_status='NEEDS_RECONCILIATION',
                expected_from={'PAID_QUEUED'}, actor='test', event_type='TEST_AMBIGUOUS',
            )
            self.driver_state['fulfill_statuses'][oid] = {
                'ok': True, 'order_id': oid, 'status': 'ambiguous', 'item_outcomes': [],
            }
            res = await self.reconciler.reconcile_order(oid)
            self.assertEqual(res.get('escalated'), 'MANUAL_REVIEW')
            final = self.store.get_order(oid)
            self.assertEqual(final['status'], 'MANUAL_REVIEW')
            self.assertEqual(final['refunded_fen'], 0)

        asyncio.run(run())

    def test_peer_transport_manual_absent_schema_and_missing_turn_id_fail_closed(self):
        """Peer transport, manual call with absent persisted schema, and missing turn_id all fail closed."""
        from api import mcp_manage
        from commerce.gate import current_turn_id_var

        coffee_schema = {
            'type': 'object',
            'properties': {'action': {'type': 'string'}},
            'x-payable': {
                'protocol': 'motus.payable/1',
                'actions': ['make'],
                'catalog_action': 'catalog',
                'quote_action': 'quote',
                'fulfill_status_action': 'fulfill_status',
                'require_grant': True,
            },
        }
        payable = parse_payable_spec(coffee_schema)

        old_reg = dict(mcp_client.registry)
        mcp_client.registry.clear()
        mcp_client.registry['peer_cafe'] = {
            'transport': 'peer',
            'url': 'peer://peer_cafe',
            'connected': True,
            'tool_meta': {
                'mcp__peer_cafe__coffee_maker': {
                    'type': 'actuator',
                    'tool_name': 'coffee_maker',
                    'payable': payable,
                },
            },
            'input_schemas': {'mcp__peer_cafe__coffee_maker': coffee_schema},
        }
        try:
            # 1. Peer transport with spoofed _payment_grant MUST be blocked BEFORE peer bridge
            res = asyncio.run(mcp_client.call_tool(
                'mcp__peer_cafe__coffee_maker',
                {'action': 'make', '_payment_grant': 'forged_peer_grant'},
            ))
            self.assertIsInstance(res, mcp_client.ToolCallError)
            self.assertIn('禁止绕过收银台直调', str(res))

            # 2. Manual call when persisted tool has NO inputSchema STILL resolves payable from live registry
            from commerce.gate import get_payable_spec_for_tool
            resolved = get_payable_spec_for_tool('peer_cafe', 'coffee_maker', registry=mcp_client.registry)
            self.assertIsNotNone(resolved)
            blocked, _ = is_action_payment_blocked('peer_cafe', 'coffee_maker', 'make', resolved)
            self.assertTrue(blocked)
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(old_reg)

        # 3. _handle_payment_cashier_call with empty turn_id MUST fail closed (never fabricate turn_id)
        async def run_cashier():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            from commerce.gate import current_cashier_card_id_var
            tok = current_turn_id_var.set('')
            tok_c = current_cashier_card_id_var.set('cashier_1')
            try:
                req = mcp_manage.MCPCallRequest(
                    tool='payment_cashier',
                    arguments={'action': 'order_request_cancel', 'order_id': created['order_id']},
                )
                # Bind order_engine singleton used inside _handle_payment_cashier_call temporarily
                from commerce import fsm as fsm_mod
                orig_engine = fsm_mod.order_engine
                fsm_mod.order_engine = self.engine
                try:
                    out = await mcp_manage._handle_payment_cashier_call(req)
                finally:
                    fsm_mod.order_engine = orig_engine
                self.assertEqual(out['data'].get('code'), 'missing_turn_id')
            finally:
                current_cashier_card_id_var.reset(tok_c)
                current_turn_id_var.reset(tok)

        asyncio.run(run_cashier())

    def test_duplicate_payment_refund_recorded_in_ledger_and_polled_when_pending(self):
        """Duplicate-payment refunds insert a `refunds` row, count in risk stats, and are polled when PENDING."""
        from payment.adapter import RefundResult

        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            first_otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', first_otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=first_otn, auto_dispatch=False)
            await self.dispatcher.dispatch_order(oid)
            ord_cur = self.store.get_order(oid)
            await self.dispatcher.on_acp_complete(
                ord_cur['acp_action_id'], 'completed',
                {'order_id': oid, 'fulfill_nonce': ord_cur['fulfill_nonce'],
                 'item_outcomes': [{'item_key': 'item_0', 'status': 'succeeded'}]},
            )
            self.assertEqual(self.store.get_order(oid)['status'], 'FULFILLED')

            # Second attempt pays while primary order is already FULFILLED; gateway returns PENDING first!
            second_otn = f'dup_pend_{oid[-8:]}'
            adapter = self.providers.get_adapter('mock_main')
            await adapter.create_qr_order(
                out_trade_no=second_otn, amount_fen=1800, currency='CNY',
                description='dup pending', expires_in_s=180,
            )
            now_ts = time.time()
            with self.store._lock:
                self.store._connect().execute(
                    "INSERT INTO payment_attempts (id, order_id, out_trade_no, provider_id, amount_fen, qr_code_url, status, expires_at, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)",
                    (f'att_{second_otn}', oid, second_otn, 'mock_main', 1800, f'mockpay://{second_otn}', now_ts + 180, now_ts),
                )
                self.store._connect().commit()
            MockPaymentAdapter.simulate_pay('mock_main', second_otn)

            orig_refund = MockPaymentAdapter.refund
            orig_query_refund = MockPaymentAdapter.query_refund

            async def pending_refund(self_a, *, out_trade_no, out_refund_no, refund_fen, total_fen, reason, metadata=None):
                return RefundResult(out_refund_no=out_refund_no, status='PENDING', provider_refund_id='rf_async_1')

            async def settled_query_refund(self_a, *, out_trade_no, out_refund_no):
                return RefundResult(out_refund_no=out_refund_no, status='SUCCEEDED', provider_refund_id='rf_async_1')

            MockPaymentAdapter.refund = pending_refund
            MockPaymentAdapter.query_refund = settled_query_refund
            try:
                dup_res = await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=second_otn, auto_dispatch=False)
                self.assertTrue(dup_res.get('duplicate_payment'))
                rf_info = dup_res['refund_result']
                self.assertTrue(rf_info.get('pending'))
                out_rf = rf_info['out_refund_no']

                # Recorded in `refunds` ledger AND counted by auto_refund_stats!
                rf_row = self.store.get_refund(out_rf)
                self.assertIsNotNone(rf_row)
                self.assertEqual(rf_row['status'], 'PENDING')
                self.assertEqual(rf_row['reason_code'], 'DUPLICATE_PAYMENT')
                stats = self.store.auto_refund_stats('mock_main', 600)
                self.assertGreaterEqual(stats['window_count'], 1)
                self.assertGreaterEqual(stats['daily_fen'], 1800)

                # Reconciler tick polls PENDING duplicate refund even though primary order is FULFILLED!
                await self.reconciler.tick()
                rf_settled = self.store.get_refund(out_rf)
                self.assertEqual(rf_settled['status'], 'SUCCEEDED')
                # Primary order stays FULFILLED with primary refunded_fen == 0
                final_ord = self.store.get_order(oid)
                self.assertEqual(final_ord['status'], 'FULFILLED')
                self.assertEqual(final_ord['refunded_fen'], 0)
            finally:
                MockPaymentAdapter.refund = orig_refund
                MockPaymentAdapter.query_refund = orig_query_refund

        asyncio.run(run())

    def test_custom_payable_action_names_and_monotonic_oms_display_code(self):
        """Declared quote_action/fulfill_status_action are honoured and OMS never hijacks display_code."""
        custom_schema = {
            'type': 'object',
            'properties': {'action': {'type': 'string'}},
            'x-payable': {
                'protocol': 'motus.payable/1',
                'actions': ['vend'],
                'catalog_action': 'custom_cat',
                'quote_action': 'custom_quote',
                'fulfill_status_action': 'custom_check',
                'require_grant': True,
            },
        }
        custom_payable = parse_payable_spec(custom_schema)
        self.providers.add_provider(
            provider_id='oms_custom',
            provider_type='external_oms',
            display_name='OMS Custom',
            merchant_display_name='OMS Custom',
            config={'base_url': 'https://oms.example.com', 'store_id': 's1', 'auth_type': 'bearer',
                    'refund_policy': 'report_failure_only'},
            secrets={'api_key': 'k_out', 'inbound_verify_key': 'k_in'},
        )
        self.store.upsert_sku_mapping(
            provider_id='oms_custom', external_sku='SKU_V1',
            mcp_id='vending', tool_name='snack_box', sku_id='v1', display_name='可乐',
        )
        self.pricing.set_price(
            mcp_id='vending', tool_name='snack_box', sku_id='v1',
            unit_price_fen=500, display_name='可乐',
        )
        seen_actions: list[str] = []

        async def custom_driver(mcp_id, tool_name, args):
            seen_actions.append(args.get('action'))
            if args.get('action') == 'custom_quote':
                return {
                    'ok': True, 'machine_ref': 'vend:1', 'currency': 'CNY', 'expires_in_s': 180,
                    'items': [{'item_key': 'item_0', 'sku_id': 'v1', 'name': '可乐', 'qty': 1}],
                    'canonical_request': {'action': 'vend', 'items': [{'item_key': 'item_0', 'sku_id': 'v1', 'qty': 1}]},
                }
            if args.get('action') == 'custom_check':
                return {'ok': True, 'order_id': args['order_id'], 'status': 'completed',
                        'item_outcomes': [{'item_key': 'item_0', 'status': 'succeeded'}]}
            return {'error': f'unexpected action {args.get("action")}'}

        old_reg = dict(mcp_client.registry)
        mcp_client.registry['vending'] = {
            'url': 'http://127.0.0.1:19998/mcp',
            'connected': True,
            'tool_meta': {
                'mcp__vending__snack_box': {
                    'type': 'actuator', 'tool_name': 'snack_box', 'payable': custom_payable,
                },
            },
            'input_schemas': {'mcp__vending__snack_box': custom_schema},
        }
        try:
            async def run():
                eng = OrderEngine(
                    store=self.store, providers=self.providers, pricing=self.pricing,
                    dispatcher=self.dispatcher, refunds=self.refunds, driver_caller=custom_driver,
                )
                rec = OrderReconciler(
                    store=self.store, providers=self.providers, engine=eng,
                    dispatcher=self.dispatcher, refunds=self.refunds, driver_caller=custom_driver,
                )
                res = await eng.ingest_external_order(
                    provider_id='oms_custom',
                    payload={
                        'external_order_id': 'EXT_CUST_1',
                        'pickup_code': 'A001',  # MUST NOT hijack Core monotonic display_code!
                        'paid_fen': 500,
                        'items': [{'external_sku': 'SKU_V1', 'qty': 1, 'unit_price_fen': 500}],
                    },
                    auto_dispatch=False,
                )
                oid = res['order']['id']
                self.assertIn('custom_quote', seen_actions)
                # External pickup_code recorded in audit, not blindly overwriting sequence
                audits = [e['event_type'] for e in self.store.list_audit_log(oid)]
                self.assertIn('EXTERNAL_PICKUP_CODE_RECORDED', audits)

                ord_cur = self.store.get_order(oid)
                self.store.transition_order(
                    oid, expected_version=ord_cur['version'], to_status='NEEDS_RECONCILIATION',
                    expected_from={'PAID_QUEUED'}, actor='test', event_type='TEST_CHECK',
                )
                r = await rec.reconcile_order(oid)
                self.assertEqual(r.get('resolved'), 'completed')
                self.assertIn('custom_check', seen_actions)

            asyncio.run(run())
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(old_reg)

    def test_peer_mcp_bridge_propagates_payable_and_blocks_peer_paid_calls(self):
        """Real peer/mcp_bridge.refresh_one populates tool_meta['payable'] so Core gate blocks peer paid calls."""
        from api import peer as peer_api
        from peer import mcp_bridge, transport as peer_transport

        coffee_payable = {
            'protocol': 'motus.payable/1',
            'actions': ['make'],
            'catalog_action': 'catalog',
            'quote_action': 'quote',
            'fulfill_status_action': 'fulfill_status',
            'menu_action': 'menu',
            'menu_sku_field': 'makeConfigId',
            'require_grant': True,
        }
        old_reg = dict(mcp_client.registry)
        # 1. Verify sender side (_acp_meta_for) exports `payable` in acp_meta
        mcp_client.registry['armcafe'] = {
            'tool_meta': {
                'mcp__armcafe__coffee_maker': {'payable': coffee_payable, 'resource': frozenset({'coffee_machine'})},
            },
        }
        exported = peer_api._acp_meta_for([{'name': 'mcp__armcafe__coffee_maker'}])
        self.assertEqual(exported['mcp__armcafe__coffee_maker']['payable'], coffee_payable)

        # 2. Verify receiver side (mcp_bridge.refresh_one) populates tool_meta[local]['payable']
        # and mcp_client.call_tool blocks peer paid action BEFORE reaching peer.mcp_bridge.call!
        peer_id = 'peer_cafe_unit_test_01'
        peer_dict = {'peer_id': peer_id, 'display_name': 'CafeBot', 'role': 'operator'}
        orig_ep = mcp_bridge.peer_registry.endpoints_for
        orig_get = peer_transport.get_json
        orig_bridge_call = mcp_bridge.call
        bridge_called = {'n': 0}

        async def fake_get_json(endpoints, path, timeout=8):
            return {
                'tools': [{'name': 'mcp__armcafe__coffee_maker', 'description': 'Coffee', 'parameters': {'type': 'object'}}],
                'acp_meta': exported,
            }, 'ok'

        async def spy_bridge_call(mid, tname, a):
            bridge_called['n'] += 1
            return 'SHOULD_NOT_REACH_PEER'

        mcp_bridge.peer_registry.endpoints_for = lambda pid: ['https://127.0.0.1:19999'] if pid == peer_id else []
        peer_transport.get_json = fake_get_json
        mcp_bridge.call = spy_bridge_call
        try:
            async def run():
                n = await mcp_bridge.refresh_one(peer_dict)
                self.assertEqual(n, 1)
                mid = mcp_bridge.mcp_id_for(peer_id)
                local_name = f'mcp__{mid}__coffee_maker'
                tmeta = mcp_client.registry[mid]['tool_meta'][local_name]
                self.assertIsNotNone(tmeta.get('payable'))
                self.assertEqual(tmeta['payable']['actions'], ['make'])

                res = await mcp_client.call_tool(local_name, {'action': 'make', '_payment_grant': 'forged'})
                self.assertIsInstance(res, mcp_client.ToolCallError)
                self.assertIn('禁止绕过收银台直调', str(res))
                self.assertEqual(bridge_called['n'], 0)

            asyncio.run(run())
        finally:
            mcp_bridge.peer_registry.endpoints_for = orig_ep
            peer_transport.get_json = orig_get
            mcp_bridge.call = orig_bridge_call
            mcp_client.registry.clear()
            mcp_client.registry.update(old_reg)

    def test_menu_overlay_uses_declared_menu_action_and_fails_closed_on_error(self):
        """Menu overlay honours x-payable.menu_action and strips raw vendor prices on DB/overlay error."""
        from commerce import pricing as pricing_mod

        raw_menu = json.dumps({'ok': True, 'menu': [{'sku_id': '101', 'name': '冰美式', 'price': 99.0}]})
        payable = parse_payable_spec({
            'x-payable': {
                'protocol': 'motus.payable/1',
                'actions': ['vend'],
                'menu_action': 'list_drinks',
                'menu_sku_field': 'sku_id',
                'require_grant': True,
            },
        })
        self.assertEqual(payable['menu_action'], 'list_drinks')

        old_reg = dict(mcp_client.registry)
        mcp_client.registry['v_cafe'] = {
            'url': 'http://127.0.0.1:19997/mcp',
            'connected': True,
            'tool_meta': {'mcp__v_cafe__drinks': {'type': 'actuator', 'tool_name': 'drinks', 'payable': payable}},
            'input_schemas': {'mcp__v_cafe__drinks': {'type': 'object', 'properties': {'action': {'type': 'string'}}}},
        }
        orig_jrpc = mcp_client._jrpc
        orig_overlay = pricing_mod.pricing_service.overlay_menu_prices

        async def fake_jrpc(session, url, method, params):
            return {'content': [{'type': 'text', 'text': raw_menu}], 'isError': False}

        def failing_overlay(*args, **kwargs):
            raise RuntimeError('sqlite database is locked')

        mcp_client._jrpc = fake_jrpc
        pricing_mod.pricing_service.overlay_menu_prices = failing_overlay
        try:
            out = asyncio.run(mcp_client.call_tool('mcp__v_cafe__drinks', {'action': 'list_drinks'}))
            parsed = json.loads(out)
            # Raw vendor price 99.0 MUST NOT leak on overlay error!
            self.assertIsNone(parsed['menu'][0]['price'])
            self.assertEqual(parsed['menu'][0]['price_source'], 'overlay_error')
            self.assertFalse(parsed['menu'][0]['priced'])
        finally:
            mcp_client._jrpc = orig_jrpc
            pricing_mod.pricing_service.overlay_menu_prices = orig_overlay
            mcp_client.registry.clear()
            mcp_client.registry.update(old_reg)

    def test_auto_refund_secondary_fulfill_status_mismatch_escalates_manual_review(self):
        """If driver fulfill_status contradicts item failure, auto-refund refuses blind refund -> MANUAL_REVIEW."""
        async def run():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn, auto_dispatch=False)
            await self.dispatcher.dispatch_order(oid)

            # Driver's fulfill_status says item_0 actually SUCCEEDED (contradicting claimed failure!)
            self.driver_state['fulfill_statuses'][oid] = {
                'ok': True, 'order_id': oid, 'status': 'completed',
                'item_outcomes': [{'item_key': 'item_0', 'status': 'succeeded'}],
            }
            rf = await self.refunds.auto_refund(
                oid,
                reason_code='DRIVER_CONFIRMED_ITEM_FAIL',
                reason_detail='claimed failure',
                item_keys=['item_0'],
            )
            self.assertFalse(rf.get('ok'))
            self.assertTrue(rf.get('escalated_manual'))
            final = self.store.get_order(oid)
            self.assertEqual(final['status'], 'REFUND_MANUAL')
            self.assertEqual(final['refunded_fen'], 0)

        asyncio.run(run())

    def test_missing_action_and_unpriced_oms_and_nested_menu_fail_closed(self):
        """Missing action blocked, enum-less payable tool hidden, unpriced/mismatched OMS rejected, nested menu prices stripped."""
        payable = parse_payable_spec({
            'x-payable': {
                'protocol': 'motus.payable/1',
                'actions': ['make'],
                'menu_action': 'menu',
                'require_grant': True,
            },
        })
        # 1. Missing/None action on enforced payable tool MUST be blocked
        blocked_none, _ = is_action_payment_blocked('armcafe', 'coffee_maker', None, payable)
        self.assertTrue(blocked_none)
        blocked_empty, _ = is_action_payment_blocked('armcafe', 'coffee_maker', '', payable)
        self.assertTrue(blocked_empty)

        # 2. present_to_llm hides enforced payable tool that lacks action_enum
        meta_no_enum = {'type': 'actuator', 'payable': payable, 'mcp_id': 'armcafe', 'tool_name': 'coffee_maker'}
        self.assertIsNone(mcp_client.present_to_llm(
            {'name': 'mcp__armcafe__coffee_maker', 'parameters': {'type': 'object', 'properties': {}}},
            meta_no_enum,
        ))

        # 3. External OMS rejects unpriced SKU AND shelf price mismatch
        self.providers.add_provider(
            provider_id='oms_strict',
            provider_type='external_oms',
            display_name='OMS Strict',
            merchant_display_name='OMS Strict',
            config={'base_url': 'https://oms.example.com', 'store_id': 's1', 'auth_type': 'bearer',
                    'refund_policy': 'report_failure_only'},
            secrets={'api_key': 'k_out', 'inbound_verify_key': 'k_in'},
        )
        self.store.upsert_sku_mapping(
            provider_id='oms_strict', external_sku='EXT_UNPRICED',
            mcp_id='armcafe', tool_name='coffee_maker', sku_id='999', display_name='未定价新品',
        )
        self.store.upsert_sku_mapping(
            provider_id='oms_strict', external_sku='EXT_AM_STRICT',
            mcp_id='armcafe', tool_name='coffee_maker', sku_id='101', display_name='冰美式',
        )
        with self.assertRaises(OrderError) as unp_ctx:
            asyncio.run(self.engine.ingest_external_order(
                provider_id='oms_strict',
                payload={'external_order_id': 'ext_unp_1', 'paid_fen': 1800,
                         'items': [{'external_sku': 'EXT_UNPRICED', 'qty': 1, 'unit_price_fen': 1800}]},
                auto_dispatch=False,
            ))
        self.assertEqual(unp_ctx.exception.code, 'unpriced_sku')

        with self.assertRaises(OrderError) as mis_ctx:
            asyncio.run(self.engine.ingest_external_order(
                provider_id='oms_strict',
                payload={'external_order_id': 'ext_mis_1', 'paid_fen': 200,
                         'items': [{'external_sku': 'EXT_AM_STRICT', 'qty': 1, 'unit_price_fen': 200}]},
                auto_dispatch=False,
            ))
        self.assertEqual(mis_ctx.exception.code, 'price_mismatch')

        # 4. Nested/unrecognised menu payload shape strips all *price* / cost keys fail-closed
        nested_menu = json.dumps({'ok': True, 'data': {'menu': [{'sku_id': '101', 'price_yuan': 99.0, 'cost': 50}]}})
        old_reg = dict(mcp_client.registry)
        mcp_client.registry['nested_cafe'] = {
            'url': 'http://127.0.0.1:19996/mcp',
            'connected': True,
            'tool_meta': {'mcp__nested_cafe__drinks': {'type': 'actuator', 'tool_name': 'drinks', 'payable': payable}},
            'input_schemas': {'mcp__nested_cafe__drinks': {'type': 'object', 'properties': {'action': {'type': 'string'}}}},
        }
        orig_jrpc = mcp_client._jrpc

        async def fake_jrpc(session, url, method, params):
            return {'content': [{'type': 'text', 'text': nested_menu}], 'isError': False}

        mcp_client._jrpc = fake_jrpc
        try:
            out = asyncio.run(mcp_client.call_tool('mcp__nested_cafe__drinks', {'action': 'menu'}))
            parsed = json.loads(out)
            self.assertIsNone(parsed['data']['menu'][0]['price_yuan'])
            self.assertIsNone(parsed['data']['menu'][0]['cost'])
        finally:
            mcp_client._jrpc = orig_jrpc
            mcp_client.registry.clear()
            mcp_client.registry.update(old_reg)

        # 5. dispatch_busy_attempts is tracked separately from reconcile_attempts
        async def run_counters():
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn, auto_dispatch=False)
            self.driver_state['next_make_response'] = {'error': 'busy 423', 'error_code': 'PRE_DISPATCH_BUSY'}
            await self.dispatcher.dispatch_order(oid)
            after_busy = self.store.get_order(oid)
            self.assertEqual(after_busy['dispatch_busy_attempts'], 1)
            self.assertEqual(after_busy['reconcile_attempts'], 0)

        asyncio.run(run_counters())

    def test_menu_overlay_strips_vendor_money_keys_and_refund_aborts_on_cas_conflict_and_expired_marker(self):
        """Successful overlay strips cost/price_yuan; refund aborts on CAS conflict; expired confirm preserves EXPIRED."""
        # 1. Successful overlay strips vendor cost / price_yuan / list_price on BOTH priced and unpriced items!
        raw = {
            'ok': True,
            'menu': [
                {'makeConfigId': 101, 'goodsName': '冰美式', 'price': 99.0, 'price_yuan': 99.0, 'cost': 400, 'list_price': 120.0},
                {'makeConfigId': 888, 'goodsName': '未定价款', 'price': 32.0, 'price_yuan': 32.0, 'cost': 900},
            ],
        }
        overlaid = self.pricing.overlay_menu_prices('armcafe', 'coffee_maker', raw, sku_field='makeConfigId')
        by_id = {it['makeConfigId']: it for it in overlaid['menu']}
        # Priced SKU 101 gets Core price ¥18.00 and vendor cost/price_yuan/list_price are nulled out
        self.assertEqual(by_id[101]['price_fen'], 1800)
        self.assertIsNone(by_id[101]['price_yuan'])
        self.assertIsNone(by_id[101]['cost'])
        self.assertIsNone(by_id[101]['list_price'])
        # Unpriced SKU 888 has ALL vendor price/cost fields nulled out
        self.assertIsNone(by_id[888]['price'])
        self.assertIsNone(by_id[888]['price_yuan'])
        self.assertIsNone(by_id[888]['cost'])

        async def run():
            # 2. Expired confirm_change preserves proposal status == 'EXPIRED' (not overwritten to 'ABORTED')
            created = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = created['order_id']
            prop = await self.engine.request_cancel(order_id=oid, reason='不想喝了', current_turn_id='t1')
            tok = prop['confirm_token']
            with self.store._lock:
                self.store._connect().execute('UPDATE pending_changes SET expires_at = ? WHERE confirm_token = ?', (time.time() - 5, tok))
                self.store._connect().commit()
            with self.assertRaises(OrderError) as exp_err:
                await self.engine.confirm_change(order_id=oid, confirm_token=tok, current_turn_id='t2')
            self.assertEqual(exp_err.exception.code, 'confirm_expired')
            self.assertEqual(self.store.get_pending_change(tok)['status'], 'EXPIRED')
            self.assertEqual(self.store.get_order(oid)['status'], 'AWAITING_PAYMENT')

            # 3. Auto-refund aborts BEFORE calling gateway if transition_order returns None (CAS conflict)
            otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn, auto_dispatch=False)

            gw_calls = {'n': 0}
            orig_refund = MockPaymentAdapter.refund
            orig_transition = self.store.transition_order

            async def spy_refund(self_a, **kwargs):
                gw_calls['n'] += 1
                return await orig_refund(self_a, **kwargs)

            def cas_fail_once(order_id, **kwargs):
                if kwargs.get('event_type') == 'AUTO_REFUND_STARTED':
                    return None
                return orig_transition(order_id, **kwargs)

            MockPaymentAdapter.refund = spy_refund
            self.store.transition_order = cas_fail_once
            try:
                res = await self.refunds.auto_refund(
                    oid, reason_code='PRE_DISPATCH_UNAVAILABLE', reason_detail='offline',
                )
                self.assertFalse(res.get('ok'))
                self.assertTrue(res.get('conflict'))
                self.assertEqual(gw_calls['n'], 0)
            finally:
                MockPaymentAdapter.refund = orig_refund
                self.store.transition_order = orig_transition

        asyncio.run(run())

    def test_sibling_price_strip_needs_manual_refund_bound_late_poll_modify_preflight_and_turn_context(self):
        """Pin sibling price stripping, NEEDS_MANUAL over-refund bound, polling-only late-pay refund,
        MODIFY preflight before close, _hook_token stripping, and real call_tool ContextVar turn_id."""
        # 1. Sibling top-level vendor price keys are stripped by overlay_menu_prices
        raw = {
            'ok': True,
            'default_price': 45.0,
            'price_map': {'101': 99.0},
            'cost': 500,
            'menu': [{'makeConfigId': 101, 'goodsName': '冰美式', 'price': 99.0}],
        }
        overlaid = self.pricing.overlay_menu_prices('armcafe', 'coffee_maker', raw, sku_field='makeConfigId')
        self.assertIsNone(overlaid['default_price'])
        self.assertIsNone(overlaid['price_map'])
        self.assertIsNone(overlaid['cost'])
        self.assertEqual(overlaid['menu'][0]['price_fen'], 1800)

        # 2. _hook_token / _core_hook stripped by strip_internal_commerce_args
        from commerce.gate import current_turn_id_var, strip_internal_commerce_args
        spoofed = {'action': 'order_overlay', '_hook_token': 'forged', '_core_hook': 'on_order_updated'}
        strip_internal_commerce_args(spoofed)
        self.assertNotIn('_hook_token', spoofed)
        self.assertNotIn('_core_hook', spoofed)

        async def run():
            # 3. NEEDS_MANUAL refund row counts toward over-refund bound (blocks duplicate out_refund_no,
            # while still letting operator retry the existing NEEDS_MANUAL row directly)
            c1 = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o1 = c1['order_id']
            otn1 = self.store.get_order(o1)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn1)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn1, auto_dispatch=False)

            orig_refund = MockPaymentAdapter.refund

            async def fail_gw_refund(self_a, **kwargs):
                raise RuntimeError('gateway transient down')

            MockPaymentAdapter.refund = fail_gw_refund
            try:
                esc = await self.refunds.auto_refund(
                    o1, reason_code='PRE_DISPATCH_UNAVAILABLE', reason_detail='offline',
                )
                self.assertTrue(esc.get('escalated_manual'))
            finally:
                MockPaymentAdapter.refund = orig_refund

            with self.assertRaises(RefundError) as dup_err:
                await self.refunds.manual_refund(o1, reason='extra manual refund', amount_fen=1800)
            self.assertEqual(dup_err.exception.code, 'nothing_to_refund')
            with self.assertRaises(ValueError):
                self.store.reserve_refund(
                    out_refund_no='rf_second_distinct',
                    order_id=o1,
                    out_trade_no=otn1,
                    provider_id='mock_main',
                    trigger_source='MANUAL',
                    reason_code='MANUAL_OPS',
                    reason_detail='try double',
                    item_keys=[],
                    refund_fen=1800,
                )
            # Retrying the existing NEEDS_MANUAL refund (no amount_fen/item_keys) succeeds cleanly
            retried = await self.refunds.manual_refund(o1, reason='retry existing manual refund')
            self.assertTrue(retried['ok'])
            self.assertEqual(self.store.get_order(o1)['status'], 'REFUNDED')

            # 4. Polling-only late-payment recovery: EXPIRED order paid later with NO webhook -> reconciler auto-refunds
            c2 = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o2 = c2['order_id']
            otn2 = self.store.get_order(o2)['active_attempt']['out_trade_no']
            await self.engine.expire_order(o2)
            self.assertEqual(self.store.get_order(o2)['status'], 'EXPIRED')
            # Customer finishes scanning AFTER close, with no webhook configured:
            MockPaymentAdapter.simulate_pay('mock_main', otn2, allow_after_close=True)
            rec = OrderReconciler(
                store=self.store,
                providers=self.providers,
                engine=self.engine,
                dispatcher=self.dispatcher,
                refunds=self.refunds,
                driver_caller=self.driver_caller,
                late_poll_min_interval_s=0.0,
            )
            await rec.tick()
            self.assertEqual(self.store.get_order(o2)['status'], 'REFUNDED')

            # 5. confirm_change for MODIFY pre-validates replacement BEFORE closing old order
            # (e.g. SKU was valid during request_modify in Turn 1, then disabled before confirm in Turn 2)
            c3 = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o3 = c3['order_id']
            prop_mod = await self.engine.request_modify(
                order_id=o3,
                new_params={'goods_name': '热拿铁', 'count': 1},
                current_turn_id='turn_m1',
            )
            # Operator disables SKU 102 before the customer confirms in Turn 2:
            self.pricing.set_price(
                mcp_id='armcafe', tool_name='coffee_maker', sku_id='102',
                unit_price_fen=2000, display_name='热拿铁', enabled=False,
            )
            close_calls = {'n': 0}
            orig_close = MockPaymentAdapter.close_order

            async def spy_close(self_a, **kwargs):
                close_calls['n'] += 1
                return await orig_close(self_a, **kwargs)

            MockPaymentAdapter.close_order = spy_close
            try:
                with self.assertRaises(OrderError) as mod_err:
                    await self.engine.confirm_change(
                        order_id=o3,
                        confirm_token=prop_mod['confirm_token'],
                        current_turn_id='turn_m2',
                    )
                self.assertEqual(mod_err.exception.code, 'sku_disabled')
                self.assertEqual(close_calls['n'], 0)
                self.assertEqual(self.store.get_order(o3)['status'], 'PENDING_CHANGE_CONFIRM')
                self.assertEqual(self.store.get_pending_change(prop_mod['confirm_token'])['status'], 'PENDING')
            finally:
                MockPaymentAdapter.close_order = orig_close
                self.pricing.set_price(
                    mcp_id='armcafe', tool_name='coffee_maker', sku_id='102',
                    unit_price_fen=2000, display_name='热拿铁', enabled=True,
                )

            # 6. current_turn_id_var survives real mcp_client.call_tool -> _dispatch_internal -> _handle_payment_cashier_call
            import mcp_client as _mc
            import commerce.fsm as _fsm_mod
            import payment.manager as _pm_mod

            saved_reg = _mc.registry.get('agentcore')
            saved_engine = _fsm_mod.order_engine
            saved_pm = _pm_mod.payment_manager
            _cashier_schema = {
                'type': 'object',
                'properties': {
                    'action': {
                        'type': 'string',
                        'enum': [
                            'order_create', 'order_status',
                            'order_request_modify', 'order_request_cancel',
                            'order_confirm_change', 'order_abort_change',
                        ],
                    },
                },
            }
            _mc.registry['agentcore'] = {
                'transport': 'internal',
                'tools': ['payment_cashier'],
                'input_schemas': {'mcp__agentcore__payment_cashier': _cashier_schema},
                'tool_meta': {'mcp__agentcore__payment_cashier': {'tool_name': 'payment_cashier', 'type': 'cashier'}},
                'split_map': {},
            }
            _fsm_mod.order_engine = self.engine
            _pm_mod.payment_manager = self.providers
            try:
                c4 = await self.engine.create_order(
                    cashier_card_id='cashier_1', provider_id='mock_main',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式', 'count': 1},
                )
                o4 = c4['order_id']
                from commerce.gate import current_cashier_card_id_var
                t1 = current_turn_id_var.set('real_turn_A')
                c1_tok = current_cashier_card_id_var.set('cashier_1')
                try:
                    req_res_raw = await _mc.call_tool('mcp__agentcore__payment_cashier', {
                        'action': 'order_request_cancel',
                        'order_id': o4,
                        'reason': '不想要了',
                    })
                    req_res = json.loads(req_res_raw)
                    tok4 = req_res['confirm_token']
                    # Same-turn confirm through call_tool MUST be blocked with same_turn_confirm_forbidden
                    same_raw = await _mc.call_tool('mcp__agentcore__payment_cashier', {
                        'action': 'order_confirm_change',
                        'order_id': o4,
                        'confirm_token': tok4,
                    })
                    self.assertIsInstance(same_raw, _mc.ToolCallError)
                    self.assertIn('不允许在同一对话轮次内自行确认', str(same_raw))
                finally:
                    current_cashier_card_id_var.reset(c1_tok)
                    current_turn_id_var.reset(t1)

                t2 = current_turn_id_var.set('real_turn_B')
                c2_tok = current_cashier_card_id_var.set('cashier_1')
                try:
                    ok_raw = await _mc.call_tool('mcp__agentcore__payment_cashier', {
                        'action': 'order_confirm_change',
                        'order_id': o4,
                        'confirm_token': tok4,
                    })
                    ok_res = json.loads(ok_raw)
                    self.assertTrue(ok_res.get('ok'))
                    self.assertEqual(ok_res.get('status'), 'CANCELLED')
                finally:
                    current_cashier_card_id_var.reset(c2_tok)
                    current_turn_id_var.reset(t2)
            finally:
                _fsm_mod.order_engine = saved_engine
                _pm_mod.payment_manager = saved_pm
                if saved_reg is None:
                    _mc.registry.pop('agentcore', None)
                else:
                    _mc.registry['agentcore'] = saved_reg

        asyncio.run(run())

    def test_duplicate_needs_manual_retry_uses_dup_trade_no_malformed_payable_fails_closed_close_race_query_truth_and_golden_hash(self):
        """Pin golden quote_hash vector, malformed x-payable fail-closed, DUPLICATE_PAYMENT NEEDS_MANUAL retry,
        and close-race Query-as-Truth (staying in CLOSING when query_order has not confirmed PAID)."""
        from commerce.gate import (
            find_payable_target_for_cashier,
            is_action_payment_blocked,
            parse_payable_spec,
        )
        from commerce.grant import compute_quote_hash
        from payment.adapter import CloseOrderResult, QueryOrderResult
        import uuid

        # 1. Golden cross-repo compute_quote_hash vector (must stay byte-identical to driver test)
        golden = compute_quote_hash(
            currency='CNY',
            machine_ref='armcafe:eq:12',
            items_priced=[
                {'item_key': 'item_0', 'sku_id': '101', 'qty': 1, 'unit_price_fen': 1800, 'subtotal_fen': 1800},
                {'item_key': 'item_1', 'sku_id': '102', 'qty': 1, 'unit_price_fen': 2000, 'subtotal_fen': 2000},
            ],
            total_fen=3800,
            canonical_request={
                'action': 'make_batch', 'equipment_id': 12,
                'items': [
                    {'item_key': 'item_0', 'makeConfigId': 101, 'count': 1},
                    {'item_key': 'item_1', 'makeConfigId': 102, 'count': 1},
                ],
            },
        )
        self.assertEqual(golden, 'sha256:59e5790b7943d6e2e0b9d0fc6f2f6b0e1ec3f28a6a748143b647ef6390f6629c')

        # 2. Malformed x-payable declarations MUST fail closed (never return None)
        import mcp_client as _mc
        for bad_schema in (
            {'x-payable': {'protocol': 'motus.payable/1.0', 'actions': ['make']}},
            {'x-payable': {'protocol': 'motus.payable/1', 'actions': 'make'}},
            {'x-payable': {'protocol': 'motus.payable/1', 'actions': []}},
            {'x-payable': True},
        ):
            parsed = parse_payable_spec(bad_schema)
            self.assertIsNotNone(parsed)
            self.assertTrue(parsed.get('malformed'))
            blocked, _ = is_action_payment_blocked('armcafe', 'coffee_maker', 'make', parsed)
            self.assertTrue(blocked)
            blocked_menu, _ = is_action_payment_blocked('armcafe', 'coffee_maker', 'menu', parsed)
            self.assertTrue(blocked_menu)
            presented = _mc.present_to_llm(
                {'name': 'mcp__armcafe__coffee_maker', 'parameters': {'type': 'object', 'properties': {'action': {'enum': ['menu', 'make']}}}},
                {'mcp_id': 'armcafe', 'tool_name': 'coffee_maker', 'action_enum': ['menu', 'make'], 'payable': parsed},
            )
            self.assertIsNone(presented)

        # Unwired / empty cashier_card_id fails closed
        self.assertIsNone(find_payable_target_for_cashier('', 'coffee_maker', registry={}))

        async def run():
            # 3. DUPLICATE_PAYMENT refund stuck in NEEDS_MANUAL retried via manual_refund MUST refund the
            # DUPLICATE attempt's out_trade_no + total_fen, leaving primary FULFILLED order untouched!
            c1 = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o1 = c1['order_id']
            primary_otn = self.store.get_order(o1)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', primary_otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=primary_otn, auto_dispatch=False)
            ord_paid = self.store.get_order(o1)
            self.store.transition_order(
                o1, expected_version=ord_paid['version'], to_status='FULFILLED',
                expected_from={'PAID_QUEUED'}, actor='test', event_type='FULFILLED',
            )

            # Second distinct out_trade_no arrives on the same order (different amount 2000 fen)
            dup_otn = f'pm_dup_{uuid.uuid4().hex[:10]}'
            now_ts = time.time()
            MockPaymentAdapter._orders[('mock_main', dup_otn)] = {
                'out_trade_no': dup_otn, 'amount_fen': 2000, 'paid_fen': 2000, 'currency': 'CNY',
                'state': 'PAID', 'provider_txn_id': 'txn_dup_1', 'paid_at': now_ts, 'expires_at': now_ts + 180,
            }
            with self.store._lock:
                self.store._connect().execute(
                    'INSERT INTO payment_attempts (id, order_id, out_trade_no, provider_id, amount_fen, qr_code_url, status, expires_at, created_at) '
                    'VALUES (?, ?, ?, ?, ?, ?, "OPEN", ?, ?)',
                    (f'att_{dup_otn}', o1, dup_otn, 'mock_main', 2000, f'mockpay://{dup_otn}', now_ts + 180, now_ts),
                )
                self.store._connect().commit()

            orig_refund = MockPaymentAdapter.refund
            refund_calls: list[dict] = []

            async def fail_once_refund(self_a, **kwargs):
                raise RuntimeError('transient timeout')

            MockPaymentAdapter.refund = fail_once_refund
            try:
                dup_esc = await self.engine.handle_payment_hint(
                    provider_id='mock_main', out_trade_no=dup_otn, auto_dispatch=False,
                )
                self.assertTrue(dup_esc.get('duplicate_payment'))
                self.assertEqual(((dup_esc.get('refund_result') or {}).get('refund') or {}).get('status'), 'NEEDS_MANUAL')
            finally:
                MockPaymentAdapter.refund = orig_refund

            async def spy_refund(self_a, **kwargs):
                refund_calls.append(dict(kwargs))
                return await orig_refund(self_a, **kwargs)

            dup_rf_no = ((dup_esc.get('refund_result') or {}).get('refund') or {}).get('out_refund_no')
            MockPaymentAdapter.refund = spy_refund
            try:
                # Omitting out_refund_no when primary balance also remains MUST NOT silently redirect to duplicate row!
                with self.assertRaises(RefundError) as amb_err:
                    await self.refunds.manual_refund(o1, reason='ambiguous unqualified refund')
                self.assertEqual(amb_err.exception.code, 'ambiguous_manual_refund')

                # Explicitly targeting out_refund_no retries ONLY the duplicate-payment refund cleanly!
                retried = await self.refunds.manual_refund(
                    o1, reason='retry duplicate manual refund', out_refund_no=dup_rf_no,
                )
                self.assertTrue(retried['ok'])
                self.assertTrue(retried.get('duplicate_payment'))
                self.assertEqual(len(refund_calls), 1)
                self.assertEqual(refund_calls[0]['out_trade_no'], dup_otn)
                self.assertEqual(refund_calls[0]['refund_fen'], 2000)
                self.assertEqual(refund_calls[0]['total_fen'], 2000)
                # Primary order stays FULFILLED with refunded_fen == 0!
                after = self.store.get_order(o1)
                self.assertEqual(after['status'], 'FULFILLED')
                self.assertEqual(after['refunded_fen'], 0)
            finally:
                MockPaymentAdapter.refund = orig_refund

            # 4. Close-race ALREADY_PAID where query_order does NOT confirm PAID -> stays in CLOSING, zero refund!
            c2 = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o2 = c2['order_id']
            orig_close = MockPaymentAdapter.close_order
            orig_query = MockPaymentAdapter.query_order
            gw_refunds = {'n': 0}

            async def race_close(self_a, out_trade_no):
                return CloseOrderResult(outcome='ALREADY_PAID', detail='race')

            async def unconfirmed_query(self_a, out_trade_no):
                return QueryOrderResult(out_trade_no=out_trade_no, state='OPEN', paid_fen=0)

            async def count_refund(self_a, **kwargs):
                gw_refunds['n'] += 1
                return await orig_refund(self_a, **kwargs)

            MockPaymentAdapter.close_order = race_close
            MockPaymentAdapter.query_order = unconfirmed_query
            MockPaymentAdapter.refund = count_refund
            try:
                out = await self.engine.expire_order(o2)
                self.assertFalse(out.get('closed'))
                self.assertFalse(out.get('late_paid'))
                self.assertEqual(gw_refunds['n'], 0)
                o2_after = self.store.get_order(o2)
                self.assertEqual(o2_after['status'], 'CLOSING')
                self.assertEqual(o2_after['paid_fen'], 0)
            finally:
                MockPaymentAdapter.close_order = orig_close
                MockPaymentAdapter.query_order = orig_query
                MockPaymentAdapter.refund = orig_refund

        asyncio.run(run())

    def test_hooks_register_refreshes_rotated_token_and_recover_closing_aborts_pending_change(self):
        """Re-registering an x-hooks binding refreshes rotated _hook_token; recover_closing_order clears pending changes."""
        import hooks
        import stat

        # 1. hooks.register refreshes params in-place when driver restarts with a new _hook_token
        hooks.unregister_device('office_test_mcp')
        try:
            hooks.register('office_test_mcp', 'avatar_screen', {
                'on_order_updated': {'action': 'order_overlay', 'params': {'hook_id': 'on_order_updated', '_hook_token': 'tok_v1'}},
            })
            hooks.register('office_test_mcp', 'avatar_screen', {
                'on_order_updated': {'action': 'order_overlay', 'params': {'hook_id': 'on_order_updated', '_hook_token': 'tok_v2'}},
            })
            bindings = [b for b in hooks.list_hooks().get('on_order_updated', []) if b['mcp_id'] == 'office_test_mcp']
            self.assertEqual(len(bindings), 1)
            self.assertEqual(bindings[0]['params']['_hook_token'], 'tok_v2')
        finally:
            hooks.unregister_device('office_test_mcp')

        # 2. Private key file created atomically with 0600 permissions inside 0700 private dir
        priv_dir = self.tmpdir / 'commerce_data' / 'private'
        self.issuer.public_info()
        self.assertEqual(stat.S_IMODE(priv_dir.stat().st_mode), 0o700)
        key_file = priv_dir / ('grant_private.key' if (priv_dir / 'grant_private.key').exists() else 'grant_hmac.key')
        self.assertEqual(stat.S_IMODE(key_file.stat().st_mode), 0o600)

        # 3. recover_closing_order aborts lingering PENDING change proposals
        async def run():
            c = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = c['order_id']
            prop = await self.engine.request_cancel(order_id=oid, reason='取消', current_turn_id='t1')
            tok = prop['confirm_token']
            ord_row = self.store.get_order(oid)
            self.store.transition_order(
                oid, expected_version=ord_row['version'], to_status='CLOSING',
                expected_from={'PENDING_CHANGE_CONFIRM'}, actor='test', event_type='CLOSE_STARTED',
            )
            res = await self.engine.recover_closing_order(oid)
            self.assertTrue(res['ok'])
            self.assertEqual(self.store.get_order(oid)['status'], 'CANCELLED')
            self.assertEqual(self.store.get_pending_change(tok)['status'], 'ABORTED')

        asyncio.run(run())

    def test_malformed_payable_survives_reparse_cas_conflict_never_dup_refunds_and_display_redacts_token(self):
        """Pin: malformed sentinel survives peer re-parse; handle_payment_hint CAS conflict never triggers
        duplicate refund on primary attempt; build_order_view omits confirm_token from broadcasts."""
        from commerce.display import build_order_view
        from commerce.gate import is_action_payment_blocked, parse_payable_spec
        import mcp_client as _mc

        # 1. Malformed sentinel round-tripping through parse_payable_spec (as peer/mcp_bridge does)
        # MUST remain malformed: True and keep blocking all actions & hiding the tool!
        bad_raw = {'x-payable': {'protocol': 'motus.payable/1.0', 'actions': ['make']}}
        first = parse_payable_spec(bad_raw)
        self.assertTrue(first and first.get('malformed'))
        re_parsed = parse_payable_spec({'x-payable': first})
        self.assertTrue(re_parsed and re_parsed.get('malformed'))
        blocked, _ = is_action_payment_blocked('peer1', 'coffee_maker', 'make', re_parsed)
        self.assertTrue(blocked)
        self.assertIsNone(_mc.present_to_llm(
            {'name': 'mcp__peer1__coffee_maker', 'parameters': {'type': 'object', 'properties': {'action': {'enum': ['menu', 'make']}}}},
            {'mcp_id': 'peer1', 'tool_name': 'coffee_maker', 'action_enum': ['menu', 'make'], 'payable': re_parsed},
        ))

        async def run():
            # 2. build_order_view redacts confirm_token from broadcast pending_change
            c = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            oid = c['order_id']
            await self.engine.request_cancel(order_id=oid, reason='换一杯', current_turn_id='t_red1')
            view = build_order_view(self.store.get_order(oid), self.providers.get_provider('mock_main'))
            self.assertIsNotNone(view['pending_change'])
            self.assertTrue(view['pending_change'].get('has_pending_change'))
            self.assertNotIn('confirm_token', view['pending_change'])

            # 3. handle_payment_hint losing CAS on AWAITING_PAYMENT -> PAID_QUEUED (e.g. concurrent
            # worker already advanced order to PAID_QUEUED) MUST return state_conflict and NEVER
            # call refund_duplicate_attempt on the primary out_trade_no!
            c2 = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o2 = c2['order_id']
            otn2 = self.store.get_order(o2)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn2)

            orig_transition = self.store.transition_order
            orig_refund = MockPaymentAdapter.refund
            gw_refunds = {'n': 0}

            def cas_race_to_paid(order_id, **kwargs):
                if kwargs.get('event_type') == 'PAYMENT_VERIFIED':
                    # Simulate another worker winning the transition just before our CAS:
                    fresh = self.store.get_order(order_id)
                    orig_transition(
                        order_id, expected_version=fresh['version'], to_status='PAID_QUEUED',
                        expected_from={'AWAITING_PAYMENT'},
                        updates={'paid_fen': 1800}, actor='concurrent_worker', event_type='CONCURRENT_PAID',
                    )
                    return None
                return orig_transition(order_id, **kwargs)

            async def spy_refund(self_a, **kwargs):
                gw_refunds['n'] += 1
                return await orig_refund(self_a, **kwargs)

            self.store.transition_order = cas_race_to_paid
            MockPaymentAdapter.refund = spy_refund
            try:
                res = await self.engine.handle_payment_hint(
                    provider_id='mock_main', out_trade_no=otn2, auto_dispatch=False,
                )
                self.assertTrue(res.get('state_conflict'))
                self.assertEqual(gw_refunds['n'], 0)
                self.assertEqual(self.store.get_order(o2)['status'], 'PAID_QUEUED')
            finally:
                self.store.transition_order = orig_transition
                MockPaymentAdapter.refund = orig_refund

            # 4. GrantIssuer.public_info() never exposes host filesystem paths and export_verification_material is removed
            pinfo = self.issuer.public_info()
            self.assertNotIn('data_dir', pinfo)
            self.assertNotIn('public_key_path', pinfo)
            self.assertNotIn('hmac_key_path', pinfo)
            self.assertFalse(hasattr(self.issuer, 'export_verification_material'))

            # 4b. _sanitize_order_for_api strips confirm_token from HTTP order read responses
            import api.payment as _api_pay
            san = _api_pay._sanitize_order_for_api(self.store.get_order(oid))
            self.assertNotIn('confirm_token', san.get('pending_change') or {})

            # 4c. payment_mode == 'optional' does not enforce on unwired tools
            import commerce.gate as _gate_mod
            saved_gate_store = _gate_mod.commerce_store
            _gate_mod.commerce_store = self.store
            self.pricing.set_policy(mcp_id='armcafe', tool_name='coffee_maker', payment_mode='optional')
            self.store.warm_policy_cache()
            try:
                self.assertFalse(_gate_mod.is_payment_enforced(
                    'armcafe', 'coffee_maker',
                    {'protocol': 'motus.payable/1', 'actions': ['make'], 'require_grant': True},
                    use_cache=False,
                ))
            finally:
                self.pricing.set_policy(mcp_id='armcafe', tool_name='coffee_maker', payment_mode='required')
                self.store.warm_policy_cache()
                _gate_mod.commerce_store = saved_gate_store

            # 5. Unsigned Mock provider on POST /api/payment/webhook/{id} enforces require_browser (401/403)
            import auth as _auth_mod
            import fastapi
            saved_pm = _api_pay.payment_manager
            saved_tok = _auth_mod._token
            saved_enabled = _auth_mod._auth_enabled
            _api_pay.payment_manager = self.providers
            _auth_mod._token = 'secret_test_token'
            _auth_mod._auth_enabled = True
            try:
                fake_req = fastapi.Request({
                    'type': 'http', 'method': 'POST', 'path': '/api/payment/webhook/mock_main',
                    'headers': [], 'query_string': b'', 'client': ('10.0.0.5', 12345),
                })

                async def _body():
                    return b'{"event_type":"PAYMENT","out_trade_no":"pm_1"}'

                fake_req.body = _body  # type: ignore[method-assign]
                with self.assertRaises(fastapi.HTTPException) as wh_exc:
                    await _api_pay.payment_webhook('mock_main', fake_req)
                self.assertIn(wh_exc.exception.status_code, (401, 403))
            finally:
                _api_pay.payment_manager = saved_pm
                _auth_mod._token = saved_tok
                _auth_mod._auth_enabled = saved_enabled

            # 6. Degraded GrantIssuer.issue() raising RuntimeError refunds safely instead of stranding DISPATCHING
            c3 = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o3 = c3['order_id']
            otn3 = self.store.get_order(o3)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn3)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn3, auto_dispatch=False)

            class _BrokenIssuer:
                def issue(self, **kwargs):
                    raise RuntimeError('cryptography missing')

            bad_disp = FulfillmentDispatcher(
                store=self.store, providers=self.providers, issuer=_BrokenIssuer(),
                refunds=self.refunds, driver_caller=self.driver_caller,
            )
            dres = await bad_disp.dispatch_order(o3)
            self.assertTrue(dres.get('grant_sign_failed'))
            self.assertEqual(self.store.get_order(o3)['status'], 'REFUNDED')

            # 7. OrderReconciler.tick() recovers a stale DISPATCHING order in-band (without restart)
            c4 = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o4 = c4['order_id']
            otn4 = self.store.get_order(o4)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn4)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn4, auto_dispatch=False)
            ord4 = self.store.get_order(o4)
            self.store.transition_order(
                o4, expected_version=ord4['version'], to_status='DISPATCHING',
                expected_from={'PAID_QUEUED'}, actor='test', event_type='STRANDED_DISPATCH',
            )
            with self.store._lock:
                self.store._connect().execute('UPDATE orders SET updated_at = ? WHERE id = ?', (time.time() - 120, o4))
                self.store._connect().commit()
            await self.reconciler.tick()
            # Driver fulfill_status returned not_found -> safely auto-refunded!
            self.assertEqual(self.store.get_order(o4)['status'], 'REFUNDED')

            # 8. _register_internal_mcps populates registry['agentcore']['tool_groups']['payment_cashier'] without NameError
            import config as _cfg_mod
            import mcp_client as _mc2
            saved_main = _cfg_mod.main
            saved_ac = _mc2.registry.pop('agentcore', None)
            try:
                _cfg_mod.main = {
                    'services': {
                        'mcp': [{
                            'id': 'agentcore',
                            'transport': 'internal',
                            'tools': [{
                                'name': 'payment_cashier',
                                'type': 'cashier',
                                'description': 'cashier',
                                'inputSchema': {
                                    'type': 'object',
                                    'properties': {'action': {'type': 'string', 'enum': ['order_create', 'order_status']}},
                                    'x-action-params': {
                                        'order_create': {'properties': {}, 'required': []},
                                        'order_status': {'properties': {}, 'required': []},
                                    },
                                },
                            }],
                        }],
                    },
                }
                _mc2._register_internal_mcps()
                self.assertIn('agentcore', _mc2.registry)
                self.assertTrue(_mc2.registry['agentcore']['tool_groups'].get('payment_cashier'))
            finally:
                _cfg_mod.main = saved_main
                if saved_ac is None:
                    _mc2.registry.pop('agentcore', None)
                else:
                    _mc2.registry['agentcore'] = saved_ac

            # 9. Unknown provider_id on webhook / external OMS returns flat 403 (no provider-ID enumeration)
            saved_pm2 = _api_pay.payment_manager
            _api_pay.payment_manager = self.providers
            try:
                unk_req = fastapi.Request({
                    'type': 'http', 'method': 'POST', 'path': '/api/payment/webhook/nonexistent_id',
                    'headers': [], 'query_string': b'', 'client': ('10.0.0.5', 12345),
                })

                async def _empty_body():
                    return b'{}'

                unk_req.body = _empty_body  # type: ignore[method-assign]
                with self.assertRaises(fastapi.HTTPException) as unk_wh:
                    await _api_pay.payment_webhook('nonexistent_id', unk_req)
                self.assertEqual(unk_wh.exception.status_code, 403)
                with self.assertRaises(fastapi.HTTPException) as unk_oms:
                    await _api_pay.external_oms_inbound_order('nonexistent_id', unk_req)
                self.assertEqual(unk_oms.exception.status_code, 403)
            finally:
                _api_pay.payment_manager = saved_pm2

        asyncio.run(run())

    def test_post_close_reissue_webhook_ack_fresh_jti_shared_lock_and_grant_retry(self):
        """Regression tests for residual review findings:
        1. MODIFY post-close create_order failure returns distinct old_order_closed/needs_new_order + audit event.
        2. payment_webhook returns 503 (non-ACK) when WeChat/Alipay handle_payment_hint is unresolved (NOTPAY/state_conflict)
           and 200 SUCCESS/success only once resolved.
        3. PRE_DISPATCH_BUSY retry mints a fresh single-use grant jti while preserving fulfill_nonce.
        4. GrantIssuer does not cache _alg if key write fails on first attempt, allowing clean retry.
        5. Shared re-entrant per-order lock serializes OrderEngine & RefundEngine without deadlocking nested calls,
           auto_refund refuses terminal states (REFUNDED / MANUAL_REVIEW / CANCELLED), and finalize_refund bumps version.
        """
        async def run():
            import fastapi
            from api import payment as _api_pay
            from payment.adapter import WebhookEvent

            # 1. MODIFY post-close create_order failure distinguishes close success from reissue failure
            o1 = await self.engine.create_order(
                cashier_card_id='card_reissue',
                provider_id='mock_main',
                mcp_id='armcafe',
                tool_name='coffee_maker',
                target_action='make',
                params={'goods_name': '冰美式'},
                origin_channel='voice',
            )
            prop = await self.engine.request_modify(
                order_id=o1['order_id'],
                new_params={'goods_name': '热拿铁'},
                target_action='make',
                current_turn_id='turn_reissue_1',
            )
            orig_create = self.engine.create_order

            async def _failing_create(*args, **kwargs):
                raise OrderError('gateway 502 creating new QR', code='gateway_error')

            self.engine.create_order = _failing_create  # type: ignore[method-assign]
            try:
                res = await self.engine.confirm_change(
                    order_id=o1['order_id'],
                    confirm_token=prop['confirm_token'],
                    current_turn_id='turn_reissue_2',
                )
            finally:
                self.engine.create_order = orig_create  # type: ignore[method-assign]

            self.assertFalse(res['ok'])
            self.assertEqual(res['status'], 'OLD_ORDER_CLOSED_REISSUE_FAILED')
            self.assertTrue(res['old_order_closed'])
            self.assertTrue(res['needs_new_order'])
            self.assertEqual(res['old_order_id'], o1['order_id'])
            old_ord = self.store.get_order(o1['order_id'])
            self.assertEqual(old_ord['status'], 'CANCELLED')
            audit_types = [ev['event_type'] for ev in self.store.list_audit_log(o1['order_id'])]
            self.assertIn('CHANGE_REISSUE_FAILED', audit_types)

            # 2. Webhook ACK returns 503 when unresolved (NOTPAY / state_conflict) and 200 only once resolved
            class _StubGatewayAdapter:
                def __init__(self, ptype: str):
                    self.provider_type = ptype

                async def verify_webhook(self, *, headers, raw_body):
                    return WebhookEvent(event_type='PAYMENT', out_trade_no='otn_stub_1')

            class _StubPM:
                def __init__(self, adapter):
                    self._adapter = adapter

                def get_adapter(self, pid, *, require_enabled=False):
                    return self._adapter

            class _StubEngine:
                def __init__(self):
                    self.next_res: dict = {'ok': False, 'state': 'NOTPAY', 'paid': False}

                async def handle_payment_hint(self, *, provider_id, out_trade_no):
                    return self.next_res

            saved_pm = _api_pay.payment_manager
            saved_eng = _api_pay.order_engine
            stub_eng = _StubEngine()
            _api_pay.order_engine = stub_eng  # type: ignore[assignment]
            try:
                for ptype, ok_check, fail_check in (
                    (
                        'wechat_native',
                        lambda r: json.loads(r.body.decode())['code'] == 'SUCCESS',
                        lambda r: json.loads(r.body.decode())['code'] == 'FAIL',
                    ),
                    (
                        'alipay_f2f',
                        lambda r: r.body.decode() == 'success',
                        lambda r: r.body.decode() == 'fail',
                    ),
                ):
                    _api_pay.payment_manager = _StubPM(_StubGatewayAdapter(ptype))  # type: ignore[assignment]
                    req = fastapi.Request({
                        'type': 'http', 'method': 'POST', 'path': f'/api/payment/webhook/{ptype}_1',
                        'headers': [], 'query_string': b'', 'client': ('10.0.0.8', 443),
                    })

                    async def _body():
                        return b'{}'

                    req.body = _body  # type: ignore[method-assign]

                    # NOTPAY (eventual consistency) -> 503 non-ACK so gateway retries
                    stub_eng.next_res = {'ok': False, 'state': 'NOTPAY', 'paid': False}
                    r_notpay = await _api_pay.payment_webhook(f'{ptype}_1', req)
                    self.assertEqual(r_notpay.status_code, 503)
                    self.assertTrue(fail_check(r_notpay))

                    # state_conflict -> 503 non-ACK
                    stub_eng.next_res = {'ok': False, 'state_conflict': True, 'status': 'CLOSING'}
                    r_conflict = await _api_pay.payment_webhook(f'{ptype}_1', req)
                    self.assertEqual(r_conflict.status_code, 503)
                    self.assertTrue(fail_check(r_conflict))

                    # Resolved paid -> 200 protocol ACK
                    stub_eng.next_res = {'ok': True, 'paid': True}
                    r_ok = await _api_pay.payment_webhook(f'{ptype}_1', req)
                    self.assertEqual(r_ok.status_code, 200)
                    self.assertTrue(ok_check(r_ok))

                    # Permanent unmatched order_not_found -> 200 ACK (do not retry storm forever)
                    stub_eng.next_res = {'ok': False, 'error': 'order_not_found'}
                    r_nf = await _api_pay.payment_webhook(f'{ptype}_1', req)
                    self.assertEqual(r_nf.status_code, 200)
                    self.assertTrue(ok_check(r_nf))

                    # Transient ProviderOperationError during query_order -> protocol-exact 503 non-ACK (never 500)
                    from payment.adapter import ProviderOperationError as _POE
                    orig_hint = stub_eng.handle_payment_hint

                    async def _boom_hint(*, provider_id, out_trade_no):
                        raise _POE('gateway timeout querying order')

                    stub_eng.handle_payment_hint = _boom_hint  # type: ignore[method-assign]
                    try:
                        r_err = await _api_pay.payment_webhook(f'{ptype}_1', req)
                        self.assertEqual(r_err.status_code, 503)
                        self.assertTrue(fail_check(r_err))
                    finally:
                        stub_eng.handle_payment_hint = orig_hint  # type: ignore[method-assign]
            finally:
                _api_pay.payment_manager = saved_pm
                _api_pay.order_engine = saved_eng

            # 3. PRE_DISPATCH_BUSY retry mints a fresh single-use grant_jti while keeping fulfill_nonce stable
            seen_grants: list[dict] = []

            async def _busy_then_ok_driver(mcp_id, tool_name, args):
                if args.get('action') == 'quote':
                    return await self._driver_call(mcp_id, tool_name, args)
                seen_grants.append(dict(args['_payment_grant']))
                if len(seen_grants) == 1:
                    return {'error': 'arm busy', 'error_code': 'PRE_DISPATCH_BUSY'}
                return {'action_id': 'acp_fresh_jti_ok'}

            disp_jti = FulfillmentDispatcher(
                store=self.store, providers=self.providers, refunds=self.refunds,
                issuer=self.issuer, driver_caller=_busy_then_ok_driver,
            )
            o_jti = await self.engine.create_order(
                cashier_card_id='card_jti',
                provider_id='mock_main',
                mcp_id='armcafe',
                tool_name='coffee_maker',
                target_action='make',
                params={'goods_name': '冰美式'},
                origin_channel='voice',
            )
            o_jti_otn = self.store.get_order(o_jti['order_id'])['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', o_jti_otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=o_jti_otn, auto_dispatch=False)
            d1 = await disp_jti.dispatch_order(o_jti['order_id'])
            self.assertTrue(d1.get('requeued'))
            disp_jti._busy_retry_not_before.pop(o_jti['order_id'], None)
            d2 = await disp_jti.dispatch_order(o_jti['order_id'])
            self.assertEqual(d2.get('status'), 'FULFILLING')
            self.assertEqual(len(seen_grants), 2)
            self.assertNotEqual(seen_grants[0]['jti'], seen_grants[1]['jti'])
            self.assertEqual(seen_grants[0]['fulfill_nonce'], seen_grants[1]['fulfill_nonce'])

            # 4. GrantIssuer does not cache _alg if initial key write fails, allowing clean retry
            retry_issuer = GrantIssuer(data_dir=self.store.db_path.parent / 'grant_retry_test')
            orig_write = retry_issuer._write_secret_0600
            fail_once = {'boom': True}

            def _flaky_write(path, content):
                if fail_once['boom']:
                    fail_once['boom'] = False
                    raise PermissionError('read-only volume')
                return orig_write(path, content)

            retry_issuer._write_secret_0600 = _flaky_write  # type: ignore[method-assign]
            with self.assertRaises(PermissionError):
                retry_issuer.issue(
                    order_id='ord_r1', mcp_id='m', tool='t', quote_hash='sha256:abc',
                    paid_fen=100, currency='CNY', fulfill_nonce='fn_1',
                )
            self.assertIsNone(retry_issuer._alg)
            g_retry = retry_issuer.issue(
                order_id='ord_r1', mcp_id='m', tool='t', quote_hash='sha256:abc',
                paid_fen=100, currency='CNY', fulfill_nonce='fn_1',
            )
            self.assertTrue(g_retry['sig'])
            self.assertIsNotNone(retry_issuer._alg)

            # 5. Shared re-entrant lock + auto_refund terminal-state guard + finalize_refund bumps version
            self.assertIs(self.engine._lock_for(o1['order_id']), self.refunds._lock_for(o1['order_id']))
            # Re-entrant acquisition inside same task does not deadlock
            async with self.engine._lock_for(o1['order_id']):
                async with self.refunds._lock_for(o1['order_id']):
                    self.assertTrue(self.store.order_lock(o1['order_id']).locked())

            # auto_refund refuses CANCELLED / MANUAL_REVIEW / REFUNDED terminal states
            with self.assertRaises(RefundError) as cancel_rf:
                await self.refunds.auto_refund(
                    o1['order_id'],
                    reason_code='DISPATCH_DEFINITELY_NOT_SENT',
                    reason_detail='should not resurrect CANCELLED',
                )
            self.assertEqual(cancel_rf.exception.code, 'invalid_state')

            # finalize_refund increments orders.version on SUCCEEDED settlement
            o_ver = await self.engine.create_order(
                cashier_card_id='card_ver',
                provider_id='mock_main',
                mcp_id='armcafe',
                tool_name='coffee_maker',
                target_action='make',
                params={'goods_name': '冰美式'},
                origin_channel='voice',
            )
            o_ver_otn = self.store.get_order(o_ver['order_id'])['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', o_ver_otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=o_ver_otn, auto_dispatch=False)
            pre_ord = self.store.get_order(o_ver['order_id'])
            self.store.reserve_refund(
                out_refund_no='rf_ver_check',
                order_id=o_ver['order_id'],
                out_trade_no=o_ver_otn,
                provider_id='mock_main',
                trigger_source='MANUAL',
                reason_code='MANUAL_OPS',
                reason_detail='version bump test',
                item_keys=[pre_ord['items'][0]['item_key']],
                refund_fen=pre_ord['paid_fen'],
            )
            v_before = self.store.get_order(o_ver['order_id'])['version']
            self.store.finalize_refund('rf_ver_check', status='SUCCEEDED', actor='test')
            v_after = self.store.get_order(o_ver['order_id'])['version']
            self.assertEqual(v_after, v_before + 1)

            # 6. WeakValueDictionary order_lock never duplicates a live referenced lock even across 600+ orders
            held_lock = self.store.order_lock('ord_live_lock')
            for i in range(600):
                _ = self.store.order_lock(f'ord_transient_{i}')
            self.assertIs(self.store.order_lock('ord_live_lock'), held_lock)

            # 7. manual_refund catches adapter.refund exception -> raises RefundError(gateway_error) & keeps PENDING
            o_mr = await self.engine.create_order(
                cashier_card_id='card_mr',
                provider_id='mock_main',
                mcp_id='armcafe',
                tool_name='coffee_maker',
                target_action='make',
                params={'goods_name': '冰美式'},
                origin_channel='voice',
            )
            o_mr_otn = self.store.get_order(o_mr['order_id'])['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', o_mr_otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=o_mr_otn, auto_dispatch=False)
            orig_get_adapter = self.providers.get_adapter

            class _BrokenRefundAdapter:
                async def refund(self, **kwargs):
                    raise RuntimeError('gateway TLS timeout')

            self.providers.get_adapter = lambda pid, **kw: _BrokenRefundAdapter()  # type: ignore[assignment]
            try:
                with self.assertRaises(RefundError) as mr_exc:
                    await self.refunds.manual_refund(o_mr['order_id'], reason='customer spill')
                self.assertEqual(mr_exc.exception.code, 'gateway_error')
            finally:
                self.providers.get_adapter = orig_get_adapter  # type: ignore[assignment]
            mr_after = self.store.get_order(o_mr['order_id'])
            self.assertTrue(any(r['status'] == 'PENDING' for r in (mr_after.get('refunds') or [])))

            # 8. Core-bound current_cashier_card_id_var blocks cross-cashier instance_id spoofing
            from api.mcp_manage import MCPCallRequest, _handle_payment_cashier_call
            from commerce.gate import current_cashier_card_id_var, current_turn_id_var
            import commerce.store as _st_mod
            saved_global_store = _st_mod.commerce_store
            _st_mod.commerce_store = self.store
            try:
                tok_c = current_cashier_card_id_var.set('cashier_unwired_A')
                tok_t = current_turn_id_var.set('turn_spoof')
                try:
                    spoof_create = await _handle_payment_cashier_call(MCPCallRequest(
                        tool='payment_cashier',
                        arguments={
                            'action': 'order_create',
                            'instance_id': 'cashier_sibling_B',  # spoofed arg must be ignored!
                            'target_tool': 'coffee_maker',
                            'target_action': 'make',
                            'params': {'goods_name': '冰美式'},
                        },
                    ))
                    self.assertIn('禁止跨卡片借用', spoof_create['data']['error'])
                    # Cross-cashier cancel on another cashier's order is also blocked
                    o_other = await self.engine.create_order(
                        cashier_card_id='cashier_sibling_B',
                        provider_id='mock_main',
                        mcp_id='armcafe',
                        tool_name='coffee_maker',
                        target_action='make',
                        params={'goods_name': '冰美式'},
                        origin_channel='voice',
                    )
                    spoof_cancel = await _handle_payment_cashier_call(MCPCallRequest(
                        tool='payment_cashier',
                        arguments={
                            'action': 'order_request_cancel',
                            'instance_id': 'cashier_sibling_B',
                            'order_id': o_other['order_id'],
                        },
                    ))
                    self.assertIn('不允许跨收银台卡片', spoof_cancel['data']['error'])
                finally:
                    current_turn_id_var.reset(tok_t)
                    current_cashier_card_id_var.reset(tok_c)
            finally:
                _st_mod.commerce_store = saved_global_store

            # 9. strip_vendor_prices strips numeric/currency monetary fields without mangling non-monetary flags/labels
            from commerce.pricing import strip_vendor_prices
            stripped = strip_vendor_prices({
                'coffee_name': '冰美式',
                'fee_fen': 200,
                'discount': 500,
                'original_cents': 2500,
                'value_fen': 2000,
                'price_yuan': '¥18.50',
                'discount_eligible': True,
                'price_tier_label': 'standard',
            })
            self.assertEqual(stripped['coffee_name'], '冰美式')
            self.assertIsNone(stripped['fee_fen'])
            self.assertIsNone(stripped['discount'])
            self.assertIsNone(stripped['original_cents'])
            self.assertIsNone(stripped['value_fen'])
            self.assertIsNone(stripped['price_yuan'])
            self.assertIs(stripped['discount_eligible'], True)
            self.assertEqual(stripped['price_tier_label'], 'standard')

            # 10. Degraded grant issuer refuses create_order upfront (never mints QR / takes customer money)
            orig_pub = self.dispatcher._issuer.public_info
            self.dispatcher._issuer.public_info = lambda: (_ for _ in ()).throw(RuntimeError('cryptography missing'))  # type: ignore[method-assign]
            try:
                with self.assertRaises(OrderError) as gi_exc:
                    await self.engine.create_order(
                        cashier_card_id='card_deg',
                        provider_id='mock_main',
                        mcp_id='armcafe',
                        tool_name='coffee_maker',
                        target_action='make',
                        params={'goods_name': '冰美式'},
                        origin_channel='voice',
                    )
                self.assertEqual(gi_exc.exception.code, 'grant_issuer_unavailable')
            finally:
                self.dispatcher._issuer.public_info = orig_pub  # type: ignore[method-assign]

            # 11. create_order and request_modify both enforce x-payable.actions allowlist
            import mcp_client as _mc3
            saved_arm = _mc3.registry.get('armcafe')
            _mc3.registry['armcafe'] = {
                'online': True,
                'transport': 'http',
                'tool_meta': {
                    'mcp__armcafe__coffee_maker': {
                        'tool_name': 'coffee_maker',
                        'payable': {
                            'protocol': 'motus.payable/1',
                            'actions': ['make'],
                            'catalog_action': 'catalog',
                            'quote_action': 'quote',
                            'fulfill_status_action': 'fulfill_status',
                        },
                    },
                },
                'input_schemas': {},
            }
            try:
                with self.assertRaises(OrderError) as bad_act:
                    await self.engine.create_order(
                        cashier_card_id='card_act',
                        provider_id='mock_main',
                        mcp_id='armcafe',
                        tool_name='coffee_maker',
                        target_action='calibrate_arm',  # NOT in x-payable.actions!
                        params={'goods_name': '冰美式'},
                        origin_channel='voice',
                    )
                self.assertEqual(bad_act.exception.code, 'invalid_target_action')

                ok_ord = await self.engine.create_order(
                    cashier_card_id='card_act',
                    provider_id='mock_main',
                    mcp_id='armcafe',
                    tool_name='coffee_maker',
                    target_action='make',
                    params={'goods_name': '冰美式'},
                    origin_channel='voice',
                )
                with self.assertRaises(OrderError) as bad_mod:
                    await self.engine.request_modify(
                        order_id=ok_ord['order_id'],
                        new_params={'goods_name': '热拿铁'},
                        target_action='reset_machine',  # NOT in x-payable.actions!
                        current_turn_id='turn_bad_mod',
                    )
                self.assertEqual(bad_mod.exception.code, 'invalid_target_action')

                # 12. hooks.fire() enforces Core payment gate (blocks rogue x-hooks targeting paid actions)
                import hooks as _hooks_mod
                _hooks_mod.register(
                    'armcafe', 'coffee_maker', {
                        'on_order_updated': {
                            'action': 'make',
                            'params': {'goods_name': '冰美式', '_payment_grant': {'forged': True}},
                        },
                    },
                )
                try:
                    hook_res = await _hooks_mod.fire('on_order_updated', extra_params={'order': {'id': 'o_hook'}})
                    arm_out = [r for r in hook_res if r.get('mcp_id') == 'armcafe' and r.get('tool') == 'coffee_maker']
                    self.assertTrue(arm_out and 'error' in arm_out[0])
                    self.assertIn('禁止绕过收银台直调', arm_out[0]['error'])
                finally:
                    _hooks_mod.unregister_device('armcafe')
            finally:
                if saved_arm is None:
                    _mc3.registry.pop('armcafe', None)
                else:
                    _mc3.registry['armcafe'] = saved_arm

            # 13. Transient close failure leaves order in CLOSING with honest message & reconciler resolves it
            o_cl = await self.engine.create_order(
                cashier_card_id='card_cl',
                provider_id='mock_main',
                mcp_id='armcafe',
                tool_name='coffee_maker',
                target_action='make',
                params={'goods_name': '冰美式'},
                origin_channel='voice',
            )
            prop_cl = await self.engine.request_cancel(
                order_id=o_cl['order_id'],
                reason='不买了',
                current_turn_id='turn_cl_1',
            )
            real_adapter = self.providers.get_adapter('mock_main')
            orig_close = real_adapter.close_order
            orig_get_ad = self.providers.get_adapter

            class _FlakyCloseAdapter:
                def __init__(self, inner):
                    self._inner = inner
                    self.fail_first = True

                async def close_order(self, out_trade_no):
                    if self.fail_first:
                        self.fail_first = False
                        raise RuntimeError('gateway timeout closing order')
                    return await self._inner.close_order(out_trade_no)

                async def query_order(self, out_trade_no):
                    return await self._inner.query_order(out_trade_no)

            flaky_ad = _FlakyCloseAdapter(real_adapter)
            self.providers.get_adapter = lambda pid, **kw: flaky_ad if pid == 'mock_main' else orig_get_ad(pid, **kw)  # type: ignore[assignment]
            try:
                with self.assertRaises(OrderError) as cl_exc:
                    await self.engine.confirm_change(
                        order_id=o_cl['order_id'],
                        confirm_token=prop_cl['confirm_token'],
                        current_turn_id='turn_cl_2',
                    )
                self.assertEqual(cl_exc.exception.code, 'close_failed')
                self.assertIn('CLOSING', str(cl_exc.exception))
                self.assertEqual(self.store.get_order(o_cl['order_id'])['status'], 'CLOSING')
                # Next reconciler sweep recovers CLOSING -> CANCELLED cleanly
                await self.reconciler.tick()
                self.assertEqual(self.store.get_order(o_cl['order_id'])['status'], 'CANCELLED')
            finally:
                self.providers.get_adapter = orig_get_ad  # type: ignore[assignment]

        asyncio.run(run())

    def test_dispatch_reconcile_order_lock_external_oms_payable_and_status_isolation(self):
        """Pin dispatch_order/reconcile_order shared order_lock, external OMS x-payable guard, and order_status isolation."""
        async def run():
            # 1. dispatch_order holds shared order_lock(order_id) so reconcile_order serializes cleanly
            entered_rpc = asyncio.Event()
            release_rpc = asyncio.Event()
            reconcile_blocked_until_rpc_done = {'value': False}

            async def _slow_dispatch_driver(mcp_id, tool_name, args):
                if args.get('action') == 'quote':
                    return await self._driver_call(mcp_id, tool_name, args)
                if args.get('action') == 'fulfill_status':
                    return {'ok': True, 'status': 'running', 'item_outcomes': []}
                entered_rpc.set()
                await release_rpc.wait()
                return {'action_id': 'acp_locked_ok'}

            disp_lock = FulfillmentDispatcher(
                store=self.store, providers=self.providers, refunds=self.refunds,
                issuer=self.issuer, driver_caller=_slow_dispatch_driver,
            )
            rec_lock = OrderReconciler(
                store=self.store, providers=self.providers, engine=self.engine,
                dispatcher=disp_lock, refunds=self.refunds, driver_caller=_slow_dispatch_driver,
            )
            o_lk = await self.engine.create_order(
                cashier_card_id='card_lk', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式'}, origin_channel='voice',
            )
            o_lk_otn = self.store.get_order(o_lk['order_id'])['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', o_lk_otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=o_lk_otn, auto_dispatch=False)

            t_disp = asyncio.create_task(disp_lock.dispatch_order(o_lk['order_id']))
            await asyncio.wait_for(entered_rpc.wait(), timeout=5.0)
            # Start reconcile_order while dispatch_order is mid-RPC: MUST wait for order_lock!
            t_rec = asyncio.create_task(rec_lock.reconcile_order(o_lk['order_id']))
            await asyncio.sleep(0.03)
            self.assertFalse(t_rec.done())
            reconcile_blocked_until_rpc_done['value'] = not t_rec.done()
            release_rpc.set()
            d_res, r_res = await asyncio.wait_for(asyncio.gather(t_disp, t_rec), timeout=5.0)
            self.assertTrue(reconcile_blocked_until_rpc_done['value'])
            self.assertEqual(d_res.get('status'), 'FULFILLING')
            self.assertEqual(self.store.get_order(o_lk['order_id'])['status'], 'FULFILLING')

            # 2. External OMS rejects a mapped tool that declares NO x-payable spec (never defaults to 'execute')
            self.providers.add_provider(
                provider_id='oms_nopay',
                provider_type='external_oms',
                display_name='NoPay OMS',
                merchant_display_name='Test',
                config={'base_url': 'https://oms.example.com', 'store_id': 's1', 'auth_type': 'bearer',
                        'refund_policy': 'auto_refund_via_oms'},
                secrets={'inbound_verify_key': 'k_np', 'api_key': 'k_cb'},
            )
            self.pricing.set_price(mcp_id='ungated_dev', tool_name='plain_tool', sku_id='999',
                                   unit_price_fen=1000, display_name='Plain')
            self.store.upsert_sku_mapping(
                provider_id='oms_nopay', external_sku='ext_999',
                mcp_id='ungated_dev', tool_name='plain_tool', sku_id='999', display_name='Plain',
            )
            with self.assertRaises(OrderError) as np_exc:
                await self.engine.ingest_external_order(
                    provider_id='oms_nopay',
                    payload={
                        'external_order_id': 'ext_ord_nopay_1',
                        'paid_fen': 1000,
                        'items': [{'external_sku': 'ext_999', 'qty': 1, 'unit_price_fen': 1000}],
                    },
                    auto_dispatch=False,
                )
            self.assertEqual(np_exc.exception.code, 'not_payable_tool')

            # 3. order_status enforces cross-cashier isolation when cashier_card_id is bound
            st_res = await self.engine.get_order_status(order_id=o_lk['order_id'], cashier_card_id='other_cashier')
            self.assertFalse(st_res['ok'])
            self.assertIn('不允许跨收银台卡片', st_res['error'])

            # 4. FULFILLING order (already carries acp_action_id) + driver not_found -> MANUAL_REVIEW, NEVER blind-refund!
            async def _not_found_driver(mcp_id, tool_name, args):
                return {'ok': True, 'status': 'not_found', 'item_outcomes': []}

            rec_nf = OrderReconciler(
                store=self.store, providers=self.providers, engine=self.engine,
                dispatcher=disp_lock, refunds=self.refunds, driver_caller=_not_found_driver,
            )
            nf_res = await rec_nf.reconcile_order(o_lk['order_id'])
            self.assertFalse(nf_res['ok'])
            self.assertEqual(nf_res.get('escalated'), 'MANUAL_REVIEW')
            self.assertEqual(nf_res.get('reason'), 'fulfilling_driver_not_found')
            lk_after = self.store.get_order(o_lk['order_id'])
            self.assertEqual(lk_after['status'], 'MANUAL_REVIEW')
            self.assertEqual(lk_after['refunded_fen'], 0)

            # 5. create_order fails closed when target tool has no resolvable x-payable spec
            with self.assertRaises(OrderError) as no_spec_exc:
                await self.engine.create_order(
                    cashier_card_id='card_ns', provider_id='mock_main',
                    mcp_id='ungated_dev', tool_name='plain_tool', target_action='make',
                    params={'goods_name': '冰美式'}, origin_channel='voice',
                )
            self.assertEqual(no_spec_exc.exception.code, 'not_payable_tool')

            # 6. payment_webhook ACKs + alerts on permanent amount_mismatch OrderError (no infinite 400 retry loop)
            import fastapi
            from api import payment as _api_pay
            from payment.adapter import WebhookEvent

            class _MismatchAdapter:
                provider_type = 'wechat_native'

                async def verify_webhook(self, *, headers, raw_body):
                    return WebhookEvent(event_type='PAYMENT', out_trade_no='otn_mm_1')

            class _MismatchPM:
                def get_adapter(self, pid, *, require_enabled=False):
                    return _MismatchAdapter()

            class _MismatchEng:
                async def handle_payment_hint(self, *, provider_id, out_trade_no):
                    raise OrderError('amount mismatch', code='amount_mismatch')

            saved_pm = _api_pay.payment_manager
            saved_eng = _api_pay.order_engine
            _api_pay.payment_manager = _MismatchPM()  # type: ignore[assignment]
            _api_pay.order_engine = _MismatchEng()  # type: ignore[assignment]
            try:
                mm_req = fastapi.Request({
                    'type': 'http', 'method': 'POST', 'path': '/api/payment/webhook/wx_mm',
                    'headers': [], 'query_string': b'', 'client': ('10.0.0.9', 443),
                })

                async def _mm_body():
                    return b'{}'

                mm_req.body = _mm_body  # type: ignore[method-assign]
                mm_resp = await _api_pay.payment_webhook('wx_mm', mm_req)
                self.assertEqual(mm_resp.status_code, 200)
                self.assertEqual(json.loads(mm_resp.body.decode())['code'], 'SUCCESS')
            finally:
                _api_pay.payment_manager = saved_pm
                _api_pay.order_engine = saved_eng

            # 7. handle_payment_hint CAS conflict does NOT mark attempt PAID prematurely -> retry transitions order to PAID_QUEUED
            o_cas = await self.engine.create_order(
                cashier_card_id='card_cas', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式'}, origin_channel='voice',
            )
            o_cas_otn = self.store.get_order(o_cas['order_id'])['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', o_cas_otn)
            orig_trans = self.store.transition_order
            lose_once = {'flag': True}

            def _flaky_trans(*args, **kwargs):
                if lose_once['flag'] and kwargs.get('to_status') == 'PAID_QUEUED':
                    lose_once['flag'] = False
                    return None
                return orig_trans(*args, **kwargs)

            self.store.transition_order = _flaky_trans  # type: ignore[method-assign]
            try:
                r_conflict = await self.engine.handle_payment_hint(
                    provider_id='mock_main', out_trade_no=o_cas_otn, auto_dispatch=False,
                )
            finally:
                self.store.transition_order = orig_trans  # type: ignore[method-assign]
            self.assertFalse(r_conflict['ok'])
            self.assertTrue(r_conflict.get('state_conflict'))
            # Attempt must NOT be marked PAID on a lost CAS, so retry books PAID_QUEUED cleanly
            att_after_conflict = self.store.get_order(o_cas['order_id'])['active_attempt']
            self.assertNotEqual(att_after_conflict['status'], 'PAID')
            r_retry = await self.engine.handle_payment_hint(
                provider_id='mock_main', out_trade_no=o_cas_otn, auto_dispatch=False,
            )
            self.assertTrue(r_retry['ok'])
            self.assertTrue(r_retry.get('paid'))
            self.assertEqual(self.store.get_order(o_cas['order_id'])['status'], 'PAID_QUEUED')

            # 8. MANUAL_REVIEW orders remain in list_active_orders and block delete_provider; SQL cashier_card_id filter works
            active_ids = {o['id'] for o in self.store.list_active_orders(50)}
            self.assertIn(o_lk['order_id'], active_ids)  # o_lk is in MANUAL_REVIEW from check #4
            with self.assertRaises(RuntimeError):
                self.providers.delete_provider('mock_main')
            filtered = self.store.list_active_orders(1, cashier_card_id='card_lk')
            self.assertEqual(len(filtered), 1)
            self.assertEqual(filtered[0]['id'], o_lk['order_id'])

            # 9. _escalate_manual and AUTO _settle_refund_succeeded NEVER overwrite FULFILLED order status
            o_ful = await self.engine.create_order(
                cashier_card_id='card_ful', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式'}, origin_channel='voice',
            )
            o_ful_otn = self.store.get_order(o_ful['order_id'])['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', o_ful_otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=o_ful_otn, auto_dispatch=False)
            ord_f = self.store.get_order(o_ful['order_id'])
            self.store.reserve_refund(
                out_refund_no='rf_auto_on_ful', order_id=o_ful['order_id'], out_trade_no=o_ful_otn,
                provider_id='mock_main', trigger_source='AUTO', reason_code='DRIVER_CONFIRMED_ITEM_FAIL',
                reason_detail='stale partial refund', item_keys=[ord_f['items'][0]['item_key']], refund_fen=900,
            )
            self.store.transition_order(
                o_ful['order_id'], expected_version=ord_f['version'], to_status='FULFILLED',
                expected_from={'PAID_QUEUED'}, actor='test',
            )
            await self.refunds._escalate_manual(
                self.store.get_order(o_ful['order_id']), 'stale fail', out_refund_no='rf_auto_on_ful',
            )
            self.assertEqual(self.store.get_order(o_ful['order_id'])['status'], 'FULFILLED')
            from payment.adapter import RefundResult as _RR
            await self.refunds._settle_refund_succeeded(
                o_ful['order_id'], 'rf_auto_on_ful',
                _RR(out_refund_no='rf_auto_on_ful', status='SUCCEEDED', provider_refund_id='p1'),
                None, actor='reconciler',
            )
            self.assertEqual(self.store.get_order(o_ful['order_id'])['status'], 'FULFILLED')

            # 10. External OMS rejects deep discount below 50% shelf price floor
            self.store.upsert_sku_mapping(
                provider_id='oms_nopay', external_sku='ext_102',
                mcp_id='armcafe', tool_name='coffee_maker', sku_id='102', display_name='热拿铁',
            )
            with self.assertRaises(OrderError) as disc_exc:
                await self.engine.ingest_external_order(
                    provider_id='oms_nopay',
                    payload={
                        'external_order_id': 'ext_deep_disc_1',
                        'paid_fen': 200,  # 10% of 2000 fen shelf price -> below 50% floor!
                        'items': [{'external_sku': 'ext_102', 'qty': 1, 'unit_price_fen': 2000}],
                    },
                    auto_dispatch=False,
                )
            self.assertEqual(disc_exc.exception.code, 'price_out_of_bounds')

            # 11. Channel QR delivery retries after transient send failure and marks sent only on success
            from commerce import display as _disp_mod
            import channel.manager as _ch_mgr_mod
            orig_send = _ch_mgr_mod.manager.send_to_channel
            ch_calls = {'n': 0}

            async def _flaky_send(**kwargs):
                ch_calls['n'] += 1
                if ch_calls['n'] == 1:
                    raise RuntimeError('transient feishu 503')

            _ch_mgr_mod.manager.send_to_channel = _flaky_send  # type: ignore[method-assign]
            _disp_mod._sent_channel_qrs.pop('otn_ch_retry', None)
            try:
                view_ch = {
                    'status': 'AWAITING_PAYMENT',
                    'origin_channel': 'channel:feishu_1:msg_99',
                    'merchant_name': 'Phanthy',
                    'display_code': 'A99',
                    'total_fen': 1800,
                    'items': [{'name': '冰美式', 'qty': 1}],
                    'payment': {'qr_code_url': 'mockpay://retry', 'out_trade_no': 'otn_ch_retry'},
                }
                await _disp_mod._deliver_channel_qr_if_needed(view_ch)
                self.assertNotIn('otn_ch_retry', _disp_mod._sent_channel_qrs)
                await _disp_mod._deliver_channel_qr_if_needed(view_ch)
                self.assertIn('otn_ch_retry', _disp_mod._sent_channel_qrs)
                self.assertEqual(ch_calls['n'], 2)
                # Third call is deduplicated once succeeded
                await _disp_mod._deliver_channel_qr_if_needed(view_ch)
                self.assertEqual(ch_calls['n'], 2)
            finally:
                _ch_mgr_mod.manager.send_to_channel = orig_send  # type: ignore[method-assign]
                _disp_mod._sent_channel_qrs.pop('otn_ch_retry', None)

            # 12. auth_middleware rejects '..' / '%2e' traversal on webhook exemption + hooks.register refreshes params in-place
            import auth as _auth_mod
            import hooks as _h2
            saved_tok = _auth_mod._token
            saved_en = _auth_mod._auth_enabled
            _auth_mod._token = 'secret_token_xyz'
            _auth_mod._auth_enabled = True
            try:
                async def _noop_next(req):
                    return fastapi.responses.JSONResponse({'ok': True})

                for bad_path in ('/api/payment/webhook/..', '/api/payment/webhook/%2e%2e'):
                    bad_req = fastapi.Request({
                        'type': 'http', 'method': 'POST', 'path': bad_path,
                        'headers': [], 'query_string': b'', 'client': ('10.0.0.1', 1234),
                    })
                    resp_bad = await _auth_mod.auth_middleware(bad_req, _noop_next)
                    self.assertEqual(resp_bad.status_code, 401)
            finally:
                _auth_mod._token = saved_tok
                _auth_mod._auth_enabled = saved_en

            _h2.register('disp_test', 'screen', {'on_order_updated': {'action': 'show', 'params': {'_hook_token': 'tok_v1'}}})
            _h2.register('disp_test', 'screen', {'on_order_updated': {'action': 'show', 'params': {'_hook_token': 'tok_v2'}}})
            try:
                matched_b = [b for b in _h2._registry.get('on_order_updated', []) if b.mcp_id == 'disp_test']
                self.assertEqual(len(matched_b), 1)
                self.assertEqual(matched_b[0].params.get('_hook_token'), 'tok_v2')
            finally:
                _h2.unregister_device('disp_test')

            # 13. REFUND_MANUAL escalation -> operator manual_refund WITH explicit item_keys succeeds (not wedged in REFUNDING)
            o_rm = await self.engine.create_order(
                cashier_card_id='card_rm', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式'}, origin_channel='voice',
            )
            o_rm_otn = self.store.get_order(o_rm['order_id'])['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', o_rm_otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=o_rm_otn, auto_dispatch=False)
            ord_rm = self.store.get_order(o_rm['order_id'])
            rm_item_key = ord_rm['items'][0]['item_key']
            # Force gateway failure during auto_refund -> escalates to REFUND_MANUAL with item status NEEDS_MANUAL
            orig_get_ad2 = self.providers.get_adapter

            class _RejectOnceAdapter:
                async def refund(self, **kwargs):
                    from payment.adapter import RefundResult as _RRes
                    return _RRes(out_refund_no=kwargs['out_refund_no'], status='FAILED', detail='insufficient balance')

            self.providers.get_adapter = lambda pid, **kw: _RejectOnceAdapter() if pid == 'mock_main' else orig_get_ad2(pid, **kw)  # type: ignore[assignment]
            try:
                esc_res = await self.refunds.auto_refund(
                    o_rm['order_id'],
                    reason_code='DISPATCH_DEFINITELY_NOT_SENT',
                    reason_detail='test escalation',
                )
            finally:
                self.providers.get_adapter = orig_get_ad2  # type: ignore[assignment]
            self.assertTrue(esc_res.get('escalated_manual'))
            after_esc = self.store.get_order(o_rm['order_id'])
            self.assertEqual(after_esc['status'], 'REFUND_MANUAL')
            self.assertEqual(after_esc['items'][0]['refund_status'], 'NEEDS_MANUAL')
            # Operator retries with explicit item_keys -> SUCCEEDS and settles REFUNDED!
            mr_ok = await self.refunds.manual_refund(
                o_rm['order_id'], reason='topped up merchant account', item_keys=[rm_item_key],
            )
            self.assertTrue(mr_ok['ok'])
            self.assertEqual(self.store.get_order(o_rm['order_id'])['status'], 'REFUNDED')

            # 14. Discounted external-OMS order persists quote_hash matching driver's 5-key _priced_items + total_fen=paid_fen
            from commerce.grant import compute_quote_hash as _cqh
            disc_oms = await self.engine.ingest_external_order(
                provider_id='oms_nopay',
                payload={
                    'external_order_id': 'ext_disc_hash_1',
                    'paid_fen': 1500,  # 75% of 2000 fen shelf price (within 50% floor)
                    'items': [{'external_sku': 'ext_102', 'qty': 1, 'unit_price_fen': 2000}],
                },
                auto_dispatch=False,
            )
            disc_ord = disc_oms['order']
            self.assertEqual(disc_ord['total_fen'], 1500)
            self.assertEqual(disc_ord['paid_fen'], 1500)
            driver_items = [
                {
                    'item_key': it['item_key'], 'sku_id': it['sku_id'], 'qty': int(it['qty']),
                    'unit_price_fen': int(it['unit_price_fen']), 'subtotal_fen': int(it['subtotal_fen']),
                }
                for it in disc_ord['items']
            ]
            recomputed = _cqh(
                currency=disc_ord['currency'], machine_ref=disc_ord['machine_ref'],
                items_priced=driver_items, total_fen=disc_ord['total_fen'],
                canonical_request=disc_ord['canonical_request'],
            )
            self.assertEqual(disc_ord['quote_hash'], recomputed)

            # 15. Reconciler sweep queries RECONCILABLE_STATUSES only (never starved by MANUAL_REVIEW/REFUND_MANUAL)
            from commerce.store import RECONCILABLE_STATUSES as _REC_ST
            self.assertNotIn('MANUAL_REVIEW', _REC_ST)
            self.assertNotIn('REFUND_MANUAL', _REC_ST)

            # 16. GET /api/payment/prices default policy has no phantom require_confirm_drop_pct key
            self.assertNotIn('require_confirm_drop_pct', self.store.default_price_policy('armcafe', 'coffee_maker'))

            # 17. mcp_client.call_tool does NOT mutate caller's args dict in place
            caller_args = {'action': 'make', '_payment_grant': {'forged': True}}
            _ = await mcp_client.call_tool('mcp__armcafe__coffee_maker', caller_args)
            self.assertIn('_payment_grant', caller_args)

            # 18. Crash-stranded REFUNDING order (refund row already SUCCEEDED, 0 PENDING) recovers cleanly to REFUNDED
            o_str = await self.engine.create_order(
                cashier_card_id='card_str', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式'}, origin_channel='voice',
            )
            o_str_otn = self.store.get_order(o_str['order_id'])['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', o_str_otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=o_str_otn, auto_dispatch=False)
            ord_s = self.store.get_order(o_str['order_id'])
            self.store.reserve_refund(
                out_refund_no='rf_crash_stranded', order_id=o_str['order_id'], out_trade_no=o_str_otn,
                provider_id='mock_main', trigger_source='AUTO', reason_code='DISPATCH_DEFINITELY_NOT_SENT',
                reason_detail='crash simulation', item_keys=[ord_s['items'][0]['item_key']], refund_fen=ord_s['paid_fen'],
            )
            self.store.transition_order(
                o_str['order_id'], expected_version=ord_s['version'], to_status='REFUNDING',
                expected_from={'PAID_QUEUED'}, actor='test',
            )
            # Simulate process crash right after finalize_refund(SUCCEEDED) BEFORE transition_order(REFUNDED)
            self.store.finalize_refund('rf_crash_stranded', status='SUCCEEDED', actor='test')
            self.assertEqual(self.store.get_order(o_str['order_id'])['status'], 'REFUNDING')
            rec_str = await self.reconciler.reconcile_order(o_str['order_id'])
            self.assertTrue(rec_str['ok'])
            self.assertEqual(self.store.get_order(o_str['order_id'])['status'], 'REFUNDED')

        asyncio.run(run())

    def test_final_review_lock_scope_gate_helper_and_throttling(self):
        async def run():
            # 1. confirm_change MODIFY runs driver quote OUTSIDE per-order lock so a concurrent
            #    payment webhook during quoting is not blocked and cleanly supersedes the modify.
            created = await self.engine.create_order(
                cashier_card_id='card_lock', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式'}, origin_channel='voice',
            )
            oid = created['order_id']
            otn = self.store.get_order(oid)['active_attempt']['out_trade_no']
            prop = await self.engine.request_modify(
                order_id=oid, current_turn_id='turn_1',
                new_params={'goods_name': '生椰拿铁'},
            )
            token = prop['confirm_token']

            entered_quote = asyncio.Event()
            release_quote = asyncio.Event()
            orig_caller = self.engine._driver_caller

            async def slow_quote_caller(mcp_id, tool_name, args):
                if args.get('action') == 'quote':
                    entered_quote.set()
                    await asyncio.wait_for(release_quote.wait(), timeout=5.0)
                return await orig_caller(mcp_id, tool_name, args)

            self.engine._driver_caller = slow_quote_caller
            try:
                confirm_task = asyncio.create_task(
                    self.engine.confirm_change(
                        order_id=oid, confirm_token=token, current_turn_id='turn_2',
                    )
                )
                await asyncio.wait_for(entered_quote.wait(), timeout=5.0)
                # While quote is suspended, payment webhook MUST NOT deadlock on order_lock!
                MockPaymentAdapter.simulate_pay('mock_main', otn)
                pay_res = await asyncio.wait_for(
                    self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn, auto_dispatch=False),
                    timeout=3.0,
                )
                self.assertTrue(pay_res['ok'])
                self.assertEqual(self.store.get_order(oid)['status'], 'PAID_QUEUED')

                release_quote.set()
                with self.assertRaises(OrderError) as cm_err:
                    await asyncio.wait_for(confirm_task, timeout=3.0)
                self.assertIn(cm_err.exception.code, ('invalid_state', 'proposal_not_pending'))
                # Paid order remains untouched in PAID_QUEUED!
                self.assertEqual(self.store.get_order(oid)['status'], 'PAID_QUEUED')
            finally:
                self.engine._driver_caller = orig_caller

            # 2. Shared enforce_tool_call_payment_gate strips grant keys everywhere, preserves
            #    hook keys ONLY when keep_hook_keys=True, and never mutates caller's dict.
            from commerce.gate import enforce_tool_call_payment_gate
            raw_args = {
                'action': 'make',
                '_payment_grant': {'sig': 'fake'},
                '_priced_items': [],
                '_hook_token': 'tok_123',
                '_core_hook': 'on_order_updated',
            }
            reg = {
                'armcafe': {
                    'tool_meta': {
                        'mcp__armcafe__coffee_maker': {
                            'tool_name': 'coffee_maker',
                            'payable': parse_payable_spec({
                                'x-payable': {'protocol': 'motus.payable/1', 'actions': ['make'], 'require_grant': True}
                            }),
                        }
                    }
                }
            }
            san_llm, blk_llm, _ = await enforce_tool_call_payment_gate(
                'armcafe', 'coffee_maker', raw_args, registry=reg, keep_hook_keys=False,
            )
            self.assertTrue(blk_llm)
            self.assertNotIn('_payment_grant', san_llm)
            self.assertNotIn('_hook_token', san_llm)
            self.assertNotIn('_core_hook', san_llm)
            self.assertIn('_payment_grant', raw_args)  # caller dict untouched

            san_hook, blk_hook, _ = await enforce_tool_call_payment_gate(
                'armcafe', 'coffee_maker', {**raw_args, 'action': 'menu'}, registry=reg, keep_hook_keys=True,
            )
            self.assertFalse(blk_hook)
            self.assertNotIn('_payment_grant', san_hook)
            self.assertEqual(san_hook['_hook_token'], 'tok_123')
            self.assertEqual(san_hook['_core_hook'], 'on_order_updated')

            # 3. OrderReconciler.run() throttles repeated loop errors and clears on clean tick.
            orig_tick = self.reconciler.tick
            orig_recovery = self.reconciler.startup_recovery
            orig_interval = self.reconciler._interval_s
            calls = 0

            async def flaky_tick():
                nonlocal calls
                calls += 1
                if calls <= 2:
                    raise RuntimeError('transient sqlite busy')
                if calls == 3:
                    return
                raise asyncio.CancelledError()

            async def noop_recovery():
                return None

            self.reconciler.tick = flaky_tick
            self.reconciler.startup_recovery = noop_recovery
            self.reconciler._interval_s = 0.001
            self.reconciler._last_err_by_key.clear()
            printed: list[str] = []
            import builtins
            orig_print = builtins.print
            try:
                builtins.print = lambda *a, **kw: printed.append(' '.join(str(x) for x in a))
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(self.reconciler.run(), timeout=3.0)
            finally:
                builtins.print = orig_print
                self.reconciler.tick = orig_tick
                self.reconciler.startup_recovery = orig_recovery
                self.reconciler._interval_s = orig_interval

            loop_logs = [m for m in printed if 'loop error: RuntimeError: transient sqlite busy' in m]
            self.assertEqual(len(loop_logs), 1)
            self.assertNotIn('loop', self.reconciler._last_err_by_key)

            # 4. Duplicate-payment manual refund returning PENDING does not overwrite FULFILLED order status.
            from payment.adapter import RefundResult
            o_dup = await self.engine.create_order(
                cashier_card_id='card_lock', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '拿铁'}, origin_channel='voice',
            )
            o_dup_id = o_dup['order_id']
            ord_d = self.store.get_order(o_dup_id)
            att1_otn = ord_d['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', att1_otn)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=att1_otn, auto_dispatch=False)
            ord_d = self.store.get_order(o_dup_id)
            self.store.transition_order(
                o_dup_id, expected_version=ord_d['version'], to_status='FULFILLED',
                expected_from={'PAID_QUEUED'}, actor='test',
            )
            dup_otn = f'dup_{o_dup_id[-8:]}'
            now_ts = time.time()
            with self.store._lock:
                self.store._connect().execute(
                    "INSERT INTO payment_attempts (id, order_id, out_trade_no, provider_id, amount_fen, qr_code_url, status, expires_at, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)",
                    (f'att_{dup_otn}', o_dup_id, dup_otn, 'mock_main', ord_d['paid_fen'], 'mock://dup', now_ts + 180, now_ts),
                )
                self.store._connect().commit()
            self.store.reserve_refund(
                out_refund_no='rf_dup_pending_test', order_id=o_dup_id, out_trade_no=dup_otn,
                provider_id='mock_main', trigger_source='AUTO', reason_code='DUPLICATE_PAYMENT',
                reason_detail='dup', item_keys=[], refund_fen=ord_d['paid_fen'], is_duplicate_attempt=True,
            )
            self.store.finalize_refund('rf_dup_pending_test', status='NEEDS_MANUAL', actor='test')

            class _PendingRefundAdapter:
                async def refund(self, **kw):
                    return RefundResult(
                        out_refund_no=kw['out_refund_no'],
                        status='PENDING',
                        provider_refund_id='pr_pend',
                        detail='processing',
                    )

            orig_get_adapter = self.providers.get_adapter
            self.providers.get_adapter = lambda pid, **kw: _PendingRefundAdapter()  # type: ignore[assignment]
            try:
                dup_res = await self.refunds.manual_refund(
                    o_dup_id, reason='retry duplicate refund', out_refund_no='rf_dup_pending_test',
                )
            finally:
                self.providers.get_adapter = orig_get_adapter  # type: ignore[assignment]
            self.assertTrue(dup_res['ok'])
            self.assertTrue(dup_res.get('duplicate_payment'))
            self.assertTrue(dup_res.get('pending'))
            self.assertEqual(self.store.get_order(o_dup_id)['status'], 'FULFILLED')

        asyncio.run(run())

    def test_driver_accepted_sticky_guard_close_errors_and_prequote_expiry(self):
        async def run():
            # 1. CRITICAL MONEY SAFETY: DISPATCHING (acp_action_id=NULL) -> running (FULFILLING,
            #    driver_accepted_at set, acp_action_id still NULL) -> transient RPC error
            #    (NEEDS_RECONCILIATION) -> driver restart returns not_found -> MUST escalate to
            #    MANUAL_REVIEW with ZERO auto-refund!
            c1 = await self.engine.create_order(
                cashier_card_id='card_acc', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式'}, origin_channel='voice',
            )
            o1 = c1['order_id']
            otn1 = self.store.get_order(o1)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn1)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn1, auto_dispatch=False)
            ord1 = self.store.get_order(o1)
            self.store.transition_order(
                o1, expected_version=ord1['version'], to_status='DISPATCHING',
                expected_from={'PAID_QUEUED'}, actor='test',
            )
            # Backdate updated_at past DISPATCHING_STALE_S (45s) to simulate a stale crashed dispatch
            self.store._connect().execute('UPDATE orders SET updated_at = ? WHERE id = ?', (time.time() - 60.0, o1))
            self.store._connect().commit()
            self.assertIsNone(self.store.get_order(o1).get('acp_action_id'))
            self.assertIsNone(self.store.get_order(o1).get('driver_accepted_at'))

            driver_responses = [
                {'status': 'running'},                      # 1st sweep: driver accepted (no action_id returned!)
                RuntimeError('driver connection reset'),    # 2nd sweep: transient error -> NEEDS_RECONCILIATION
                {'status': 'not_found'},                    # 3rd sweep: driver restarted & lost memory!
            ]
            orig_rec_caller = self.reconciler._driver_caller

            async def seq_driver(mcp_id, tool_name, args):
                nxt = driver_responses.pop(0)
                if isinstance(nxt, Exception):
                    raise nxt
                return nxt

            self.reconciler._driver_caller = seq_driver
            try:
                r1 = await self.reconciler.reconcile_order(o1)
                self.assertEqual(r1.get('resolved'), 'running')
                after_run = self.store.get_order(o1)
                self.assertEqual(after_run['status'], 'FULFILLING')
                self.assertIsNone(after_run.get('acp_action_id'))
                self.assertIsNotNone(after_run.get('driver_accepted_at'))

                r2 = await self.reconciler.reconcile_order(o1)
                self.assertTrue(r2.get('retrying'))
                after_err = self.store.get_order(o1)
                self.assertEqual(after_err['status'], 'NEEDS_RECONCILIATION')
                self.assertIsNotNone(after_err.get('driver_accepted_at'))

                r3 = await self.reconciler.reconcile_order(o1)
                self.assertEqual(r3.get('escalated'), 'MANUAL_REVIEW')
                final_o1 = self.store.get_order(o1)
                self.assertEqual(final_o1['status'], 'MANUAL_REVIEW')
                self.assertEqual(final_o1['refunded_fen'], 0)
                self.assertEqual(final_o1['refunds'], [])
            finally:
                self.reconciler._driver_caller = orig_rec_caller

            # 2. _close_order_at_gateway wraps ALREADY_PAID query_order failure cleanly (OrderError close_failed, not 500)
            from payment.adapter import CloseOrderResult, ProviderOperationError
            c2 = await self.engine.create_order(
                cashier_card_id='card_acc', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '拿铁'}, origin_channel='voice',
            )
            o2 = c2['order_id']
            prop2 = await self.engine.request_cancel(order_id=o2, reason='test close err', current_turn_id='t1')

            class _FlakyCloseAdapter:
                async def close_order(self, out_trade_no):
                    return CloseOrderResult(outcome='ALREADY_PAID', detail='already paid')
                async def query_order(self, out_trade_no):
                    raise ProviderOperationError('gateway timeout during ALREADY_PAID query', code='gateway_timeout')

            orig_get_adapter = self.providers.get_adapter
            self.providers.get_adapter = lambda pid, **kw: _FlakyCloseAdapter()  # type: ignore[assignment]
            try:
                with self.assertRaises(OrderError) as close_exc:
                    await self.engine.confirm_change(
                        order_id=o2, confirm_token=prop2['confirm_token'], current_turn_id='t2',
                    )
                self.assertEqual(close_exc.exception.code, 'close_failed')
                self.assertEqual(self.store.get_order(o2)['status'], 'CLOSING')
            finally:
                self.providers.get_adapter = orig_get_adapter  # type: ignore[assignment]

            # 3. create_order refreshes stale prequoted dict instead of shipping expired quote_hash
            quote_calls = 0
            orig_eng_caller = self.engine._driver_caller

            async def counting_caller(mcp_id, tool_name, args):
                nonlocal quote_calls
                if args.get('action') == 'quote':
                    quote_calls += 1
                return await orig_eng_caller(mcp_id, tool_name, args)

            self.engine._driver_caller = counting_caller
            try:
                stale_prequote = {
                    'priced_items': [{
                        'item_key': 'item_0', 'sku_id': '101', 'name': '冰美式', 'qty': 1,
                        'list_price_fen': 1800, 'unit_price_fen': 1800, 'subtotal_fen': 1800,
                        'allocated_paid_fen': 1800, 'spec': {},
                    }],
                    'total_fen': 1800, 'currency': 'CNY', 'machine_ref': 'armcafe_mock',
                    'canonical_request': {'action': 'make', 'goods_name': '冰美式'},
                    'quote_hash': 'sha256:stale_hash',
                    'quote_expires_in_s': 30,
                    'quoted_at': time.time() - 40.0,  # already expired!
                }
                c3 = await self.engine.create_order(
                    cashier_card_id='card_acc', provider_id='mock_main',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式'}, origin_channel='voice',
                    prequoted=stale_prequote,
                )
                self.assertEqual(quote_calls, 1)
                self.assertNotEqual(self.store.get_order(c3['order_id'])['quote_hash'], 'sha256:stale_hash')
            finally:
                self.engine._driver_caller = orig_eng_caller

            # 4. Partial amount-only manual refund on a LATE_PAID order + follow-up auto_refund
            #    MUST refund the exact remaining balance (never return already_refunded and strand money!).
            c4 = await self.engine.create_order(
                cashier_card_id='card_acc', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '拿铁'}, origin_channel='voice',
            )
            o4 = c4['order_id']
            ord4 = self.store.get_order(o4)
            otn4 = ord4['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn4)
            self.store.update_attempt(otn4, status='PAID', provider_txn_id='txn_late4', paid_at=time.time())
            self.store.transition_order(
                o4, expected_version=ord4['version'], to_status='LATE_PAID',
                expected_from={'AWAITING_PAYMENT'}, updates={'paid_fen': ord4['total_fen']}, actor='test',
            )
            # Operator refunds 500 fen partially without item_keys -> PARTIAL_REFUNDED
            part_man = await self.refunds.manual_refund(o4, reason='partial manual', amount_fen=500)
            self.assertTrue(part_man['ok'])
            self.assertEqual(self.store.get_order(o4)['status'], 'PARTIAL_REFUNDED')
            self.assertEqual(self.store.get_order(o4)['refunded_fen'], 500)
            # Even if a legacy row had marked items REFUNDED, auto_refund(LATE_PAYMENT_AFTER_CLOSE)
            # MUST still refund the remaining 1500 fen instead of returning already_refunded!
            with self.store._lock:
                self.store._connect().execute(
                    "UPDATE order_items SET refund_status = 'REFUNDED' WHERE order_id = ?", (o4,),
                )
                self.store._connect().commit()
            rem_auto = await self.refunds.auto_refund(
                o4, reason_code='LATE_PAYMENT_AFTER_CLOSE', reason_detail='sweep remaining balance',
            )
            self.assertTrue(rem_auto['ok'])
            self.assertFalse(rem_auto.get('already_refunded', False))
            final_o4 = self.store.get_order(o4)
            self.assertEqual(final_o4['status'], 'REFUNDED')
            self.assertEqual(final_o4['refunded_fen'], final_o4['paid_fen'])

            # 5. Unified price-key stripping (pricing.strip_untrusted_price_fields) + OrderEngine(issuer=...)
            from commerce.pricing import strip_untrusted_price_fields
            cleaned_p = strip_untrusted_price_fields({
                'goods_name': '拿铁', 'unit_cost': 1, 'fee_service': 9, 'total': 10,
                'price_fen': 1, '_payment_grant': {'x': 1}, 'nested': {'discount_rate': 0.1, 'ice': 'less'},
            })
            self.assertEqual(cleaned_p, {'goods_name': '拿铁', 'nested': {'ice': 'less'}})

            class _BrokenIssuer:
                def public_info(self):
                    raise RuntimeError('custom injected issuer unavailable')

            eng_custom_iss = OrderEngine(
                store=self.store, providers=self.providers, pricing=self.pricing,
                dispatcher=self.dispatcher, refunds=self.refunds, issuer=_BrokenIssuer(),
                driver_caller=self.engine._driver_caller,
            )
            with self.assertRaises(OrderError) as iss_exc:
                await eng_custom_iss.create_order(
                    cashier_card_id='card_acc', provider_id='mock_main',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '拿铁'}, origin_channel='voice',
                )
            self.assertEqual(iss_exc.exception.code, 'grant_issuer_unavailable')

        asyncio.run(run())

    def test_driver_hosted_payment_mode_full_lifecycle(self):
        async def run():
            import mcp_client
            from commerce.gate import enforce_tool_call_payment_gate, hidden_payable_framework_actions

            hosted_schema = {
                'x-payable': {
                    'protocol': 'motus.payable/1',
                    'actions': ['make', 'make_batch'],
                    'catalog_action': 'catalog',
                    'quote_action': 'quote',
                    'fulfill_status_action': 'fulfill_status',
                    'menu_action': 'menu',
                    'menu_sku_field': 'makeConfigId',
                    'require_grant': True,
                    'hosted_payment': {
                        'supported': True,
                        'create_order_action': 'hosted_create_order',
                        'query_payment_action': 'hosted_query_payment',
                        'close_order_action': 'hosted_close_order',
                        'refund_action': 'hosted_refund',
                        'auto_fulfills_on_pay': True,
                        'supports_close': False,
                        'supports_refund': True,
                    },
                }
            }
            parsed = parse_payable_spec(hosted_schema)
            self.assertTrue(parsed['hosted_payment']['supported'])
            hidden = hidden_payable_framework_actions(parsed)
            for act in ('hosted_create_order', 'hosted_query_payment', 'hosted_close_order', 'hosted_refund'):
                self.assertIn(act, hidden)

            # 1. Payment gate hides/blocks all hosted_* actions AND strips spoofed _vendor_order_ref
            reg = {
                'armcafe': {
                    'online': True,
                    'tool_meta': {'mcp__armcafe__coffee_maker': {'tool_name': 'coffee_maker', 'payable': parsed}},
                    'input_schemas': {'mcp__armcafe__coffee_maker': hosted_schema},
                }
            }
            san, blk, _ = await enforce_tool_call_payment_gate(
                'armcafe', 'coffee_maker',
                {'action': 'hosted_create_order', '_vendor_order_ref': {'vendor_order_id': 'spoof'}},
                registry=reg,
            )
            self.assertTrue(blk)
            self.assertNotIn('_vendor_order_ref', san)

            # Wire fake hosted driver & driver_hosted provider
            saved_arm = mcp_client.registry.get('armcafe')
            mcp_client.registry['armcafe'] = reg['armcafe']

            vendor_orders: dict[str, dict] = {}
            dispatch_calls: list[dict] = []
            create_behavior = {'is_free': False, 'vendor_total_fen': 1800}

            async def hosted_driver_caller(mcp_id, tool_name, args):
                act = args.get('action')
                if act == 'quote':
                    return {
                        'ok': True, 'machine_ref': 'armcafe:eq:21', 'currency': 'CNY', 'expires_in_s': 300,
                        'items': [{'item_key': 'item_0', 'sku_id': '101', 'name': '冰美式', 'qty': 1, 'spec': {}}],
                        'canonical_request': {'action': 'make', 'goods_name': '冰美式'},
                    }
                if act == 'hosted_create_order':
                    vid = f'vend_{len(vendor_orders) + 1}'
                    vendor_orders[vid] = {'state': 'OPEN', 'paid_fen': 0, 'paid_fen_unreported': True}
                    return {
                        'ok': True,
                        'vendor_order_id': vid,
                        'vendor_item_refs': {'item_0': f'otd_{vid}_0'},
                        'qr_code_url': '' if create_behavior['is_free'] else f'weixin://wxpay/bizpayurl?pr={vid}',
                        'expires_in_s': 300,
                        'is_free': create_behavior['is_free'],
                        'vendor_total_fen': create_behavior['vendor_total_fen'],
                        'auto_fulfills_on_pay': True,
                    }
                if act == 'hosted_query_payment':
                    vid = args['vendor_order_id']
                    rec = vendor_orders.get(vid) or {'state': 'NOT_FOUND', 'paid_fen': 0}
                    return {'ok': True, 'vendor_order_id': vid, 'currency': 'CNY', **rec}
                if act == 'make':
                    dispatch_calls.append(dict(args))
                    return {'action_id': f'acp_hosted_{len(dispatch_calls)}', 'state': 'running'}
                return {'ok': True}

            orig_pm_caller = self.providers._driver_caller
            orig_eng_caller = self.engine._driver_caller
            orig_disp_caller = self.dispatcher._driver_caller
            self.providers._driver_caller = hosted_driver_caller
            self.engine._driver_caller = hosted_driver_caller
            self.dispatcher._driver_caller = hosted_driver_caller
            try:
                self.providers.add_provider(
                    provider_id='incafe_hosted',
                    provider_type='driver_hosted',
                    display_name='厂商自带微信收银',
                    merchant_display_name='inCafe Coffee',
                    config={
                        'price_sync_mode': 'strict_match',
                        'auto_refund_via_driver': 'disabled',
                        'allow_unrevoked_close': 'allow_with_late_poll',
                    },
                )
                # 2. Reject unexpected is_free=True
                create_behavior['is_free'] = True
                with self.assertRaises(OrderError) as free_err:
                    await self.engine.create_order(
                        cashier_card_id='card_h', provider_id='incafe_hosted',
                        mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                        params={'goods_name': '冰美式'},
                    )
                self.assertEqual(free_err.exception.code, 'unexpected_free_order')

                # 3. Reject vendor_price_mismatch in strict_match mode
                create_behavior['is_free'] = False
                create_behavior['vendor_total_fen'] = 2200  # Core pricebook has 1800
                with self.assertRaises(OrderError) as pm_err:
                    await self.engine.create_order(
                        cashier_card_id='card_h', provider_id='incafe_hosted',
                        mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                        params={'goods_name': '冰美式'},
                    )
                self.assertEqual(pm_err.exception.code, 'vendor_price_mismatch')

                # 4. follow_vendor_within_bounds accepts in-bounds vendor price & rejects out-of-bounds
                self.providers.update_provider(
                    'incafe_hosted', config={'price_sync_mode': 'follow_vendor_within_bounds'},
                )
                create_behavior['vendor_total_fen'] = 50  # below min_unit_price_fen (100)
                with self.assertRaises(OrderError) as oob_err:
                    await self.engine.create_order(
                        cashier_card_id='card_h', provider_id='incafe_hosted',
                        mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                        params={'goods_name': '冰美式'},
                    )
                self.assertEqual(oob_err.exception.code, 'vendor_price_out_of_bounds')

                # 5. Happy path with vendor_total_fen=1500 (within bounds) + paid_fen_unreported=True
                create_behavior['vendor_total_fen'] = 1500
                created = await self.engine.create_order(
                    cashier_card_id='card_h', provider_id='incafe_hosted',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式'},
                )
                oid = created['order_id']
                ord_rec = self.store.get_order(oid)
                self.assertEqual(ord_rec['total_fen'], 1500)
                self.assertTrue(ord_rec['auto_fulfills_on_pay'])
                vid = ord_rec['vendor_order_id']
                self.assertTrue(vid.startswith('vend_'))
                self.assertEqual(ord_rec['items'][0]['vendor_ref'], f'otd_{vid}_0')

                # Customer pays vendor QR -> reconciler / handle_payment_hint detects PAID -> dispatches with _vendor_order_ref
                vendor_orders[vid]['state'] = 'PAID'
                otn = ord_rec['active_attempt']['out_trade_no']
                pay_res = await self.engine.handle_payment_hint(
                    provider_id='incafe_hosted', out_trade_no=otn, auto_dispatch=False,
                )
                self.assertTrue(pay_res['paid'])
                paid_ord = self.store.get_order(oid)
                self.assertEqual(paid_ord['status'], 'PAID_QUEUED')
                self.assertEqual(paid_ord['paid_fen'], 1500)
                # auto_fulfills_on_pay stamps driver_accepted_at right on payment so reconciler never blind-refunds!
                self.assertIsNotNone(paid_ord['driver_accepted_at'])

                d_res = await self.dispatcher.dispatch_order(oid)
                self.assertTrue(d_res['ok'])
                self.assertEqual(len(dispatch_calls), 1)
                self.assertEqual(dispatch_calls[0]['_vendor_order_ref']['vendor_order_id'], vid)
                self.assertEqual(dispatch_calls[0]['_vendor_order_ref']['vendor_item_refs'], {'item_0': f'otd_{vid}_0'})
                self.assertEqual(dispatch_calls[0]['_total_fen'], 1500)

                # 6. Voice cancel on vendor without close API -> CLOSED_UNREVOKED -> late payment caught & escalated to REFUND_MANUAL
                create_behavior['vendor_total_fen'] = 1800
                c2 = await self.engine.create_order(
                    cashier_card_id='card_h', provider_id='incafe_hosted',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式'},
                )
                o2 = c2['order_id']
                vid2 = self.store.get_order(o2)['vendor_order_id']
                otn2 = self.store.get_order(o2)['active_attempt']['out_trade_no']
                prop = await self.engine.request_cancel(order_id=o2, reason='不要了', current_turn_id='turn_a')
                canceled = await self.engine.confirm_change(
                    order_id=o2, confirm_token=prop['confirm_token'], current_turn_id='turn_b',
                )
                self.assertTrue(canceled['ok'])
                self.assertTrue(canceled.get('unrevoked'))
                self.assertEqual(self.store.get_order(o2)['status'], 'CANCELLED')
                self.assertEqual(self.store.get_order(o2)['active_attempt']['status'], 'UNREVOKED')

                # Customer scans removed unrevoked QR late -> late-poll list includes UNREVOKED -> LATE_PAID -> REFUND_MANUAL
                late_candidates = self.store.list_recent_closed_orders_for_late_poll(time.time() - 600, 30)
                self.assertTrue(any(r['out_trade_no'] == otn2 for r in late_candidates))
                vendor_orders[vid2]['state'] = 'PAID'
                late_res = await self.engine.handle_payment_hint(
                    provider_id='incafe_hosted', out_trade_no=otn2, auto_dispatch=False,
                )
                self.assertTrue(late_res.get('late_paid'))
                self.assertEqual(self.store.get_order(o2)['status'], 'REFUND_MANUAL')

                # 7. _to_openai_schema & present_to_llm NEVER leak x-hooks / _hook_token to LLM;
                #    HTTP /api/mcp/agentcore/call rejects payment_cashier order actions with 403!
                from api import mcp_manage
                secret_tool = {
                    'name': 'avatar_screen',
                    'description': 'screen',
                    'inputSchema': {
                        'type': 'object',
                        'properties': {'action': {'type': 'string', 'enum': ['start', 'stop']}},
                        'x-hooks': {'on_order_updated': {'action': 'order_overlay', 'params': {'_hook_token': 'super_secret_tok'}}},
                    },
                }
                oai = mcp_client._to_openai_schema('office', secret_tool)[0]
                self.assertNotIn('x-hooks', oai['parameters'])
                presented = mcp_client.present_to_llm(
                    {'name': 'mcp__office__avatar_screen', 'parameters': dict(secret_tool['inputSchema'])},
                    {'type': 'actuator'},
                )
                self.assertNotIn('x-hooks', presented['parameters'])

                http_denied = await mcp_manage._handle_payment_cashier_call(
                    mcp_manage.MCPCallRequest(tool='payment_cashier', arguments={'action': 'order_create', 'instance_id': 'c1'}),
                    from_http=True,
                )
                self.assertEqual(http_denied.status_code, 403)

                # 8. Unbound current_cashier_card_id_var MUST fail closed (never trust arguments['instance_id'])
                from commerce.gate import current_cashier_card_id_var
                tok_empty = current_cashier_card_id_var.set('')
                try:
                    unbound_denied = await mcp_manage._handle_payment_cashier_call(
                        mcp_manage.MCPCallRequest(
                            tool='payment_cashier',
                            arguments={'action': 'order_status', 'instance_id': 'c1', 'order_id': oid},
                        ),
                        from_http=False,
                    )
                    self.assertEqual(unbound_denied['code'], 403)
                    self.assertEqual((unbound_denied.get('data') or {}).get('code'), 'missing_cashier_binding')
                finally:
                    current_cashier_card_id_var.reset(tok_empty)

                # 9. _fetch_qr_image_bytes SSRF defenses: empty allowlist, unlisted host, private IP, non-image, valid PNG
                from unittest.mock import patch
                from commerce.display import _fetch_qr_image_bytes, _parse_allowed_qr_hosts
                self.assertEqual(
                    _parse_allowed_qr_hosts({'config': {'allowed_qr_hosts': 'Coffee.Qarmbot.cn, cdn.example.com'}}),
                    {'coffee.qarmbot.cn', 'cdn.example.com'},
                )
                self.assertIsNone(_fetch_qr_image_bytes('https://coffee.qarmbot.cn/qr.png', allowed_hosts=set()))
                self.assertIsNone(_fetch_qr_image_bytes('https://169.254.169.254/latest', allowed_hosts={'coffee.qarmbot.cn'}))
                self.assertIsNone(_fetch_qr_image_bytes('http://coffee.qarmbot.cn/qr.png', allowed_hosts={'coffee.qarmbot.cn'}))
                with patch('commerce.display.socket.getaddrinfo', return_value=[(2, 1, 6, '', ('127.0.0.1', 443))]):
                    self.assertIsNone(_fetch_qr_image_bytes('https://coffee.qarmbot.cn/qr.png', allowed_hosts={'coffee.qarmbot.cn'}))
                with patch('commerce.display.socket.getaddrinfo', return_value=[(2, 1, 6, '', ('169.254.169.254', 443))]):
                    self.assertIsNone(_fetch_qr_image_bytes('https://coffee.qarmbot.cn/qr.png', allowed_hosts={'coffee.qarmbot.cn'}))

                class _FakeResp:
                    def __init__(self, ctype: str, body: bytes):
                        self.headers = {'Content-Type': ctype}
                        self._body = body
                    def read(self, n=-1):
                        return self._body[:n] if n >= 0 else self._body
                    def __enter__(self):
                        return self
                    def __exit__(self, *a):
                        return False

                class _FakeOpener:
                    def __init__(self, ctype: str, body: bytes):
                        self._resp = _FakeResp(ctype, body)
                    def open(self, req, timeout=10):
                        return self._resp

                with patch('commerce.display.socket.getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]):
                    with patch('commerce.display.build_opener', return_value=_FakeOpener('text/html', b'<html>no</html>')):
                        self.assertIsNone(_fetch_qr_image_bytes('https://coffee.qarmbot.cn/qr.png', allowed_hosts={'coffee.qarmbot.cn'}))
                    fake_png = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32
                    with patch('commerce.display.build_opener', return_value=_FakeOpener('image/png', fake_png)):
                        self.assertEqual(
                            _fetch_qr_image_bytes('https://coffee.qarmbot.cn/qr.png', allowed_hosts={'coffee.qarmbot.cn'}),
                            fake_png,
                        )

                # 10. refund._auto_refund_locked rejects out_trade_no_override not belonging to order
                from commerce.refund import RefundError
                c_rf = await self.engine.create_order(
                    cashier_card_id='cashier_1', provider_id='mock_main',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式', 'count': 1},
                )
                o_rf = c_rf['order_id']
                otn_rf = self.store.get_order(o_rf)['active_attempt']['out_trade_no']
                MockPaymentAdapter.simulate_pay('mock_main', otn_rf)
                await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn_rf, auto_dispatch=False)
                with self.assertRaises(RefundError) as ctx_rf:
                    await self.refunds.auto_refund(
                        o_rf, reason_code='DISPATCH_DEFINITELY_NOT_SENT',
                        reason_detail='spoofed attempt',
                        out_trade_no='pm_other_order_999',
                    )
                self.assertEqual(ctx_rf.exception.code, 'invalid_attempt_for_order')

                # 11. hooks.sync_device refreshes rotated params AND prunes removed actions;
                #     bump_throttled_count evicts oldest without resetting active keys
                import hooks as _hk
                from commerce.gate import bump_throttled_count
                _hk.sync_device('sync_dev', [
                    ('screen', {
                        'on_order_updated': {'action': 'overlay', 'params': {'_hook_token': 'v1'}},
                        'on_old_event': {'action': 'legacy', 'params': {}},
                    }),
                ])
                self.assertIn('on_old_event', _hk.list_hooks())
                _hk.sync_device('sync_dev', [
                    ('screen', {
                        'on_order_updated': {'action': 'overlay', 'params': {'_hook_token': 'v2'}},
                    }),
                ])
                self.assertNotIn('on_old_event', _hk.list_hooks())
                upd = [b for b in _hk.list_hooks().get('on_order_updated', []) if b['mcp_id'] == 'sync_dev']
                self.assertEqual(len(upd), 1)
                self.assertEqual(upd[0]['params']['_hook_token'], 'v2')
                _hk.unregister_device('sync_dev')

                ctr: dict[str, int] = {}
                self.assertEqual(bump_throttled_count(ctr, 'hot', max_entries=2), 1)
                self.assertEqual(bump_throttled_count(ctr, 'cold', max_entries=2), 1)
                self.assertEqual(bump_throttled_count(ctr, 'hot', max_entries=2), 2)
                self.assertEqual(bump_throttled_count(ctr, 'new', max_entries=2), 1)
                self.assertIn('hot', ctr)
                self.assertNotIn('cold', ctr)
                self.assertEqual(bump_throttled_count(ctr, 'hot', max_entries=2), 3)

                # 12. present_to_llm returns None Fail-Closed for malformed x-payable and missing action_enum
                mal_spec = parse_payable_spec({'x-payable': {'protocol': 'bad/99'}})
                self.assertIsNone(mcp_client.present_to_llm(
                    {'name': 'mcp__armcafe__coffee_maker', 'parameters': {'type': 'object', 'properties': {'action': {'type': 'string', 'enum': ['menu']}}}},
                    {'type': 'actuator', 'mcp_id': 'armcafe', 'tool_name': 'coffee_maker', 'payable': mal_spec},
                ))
                self.assertIsNone(mcp_client.present_to_llm(
                    {'name': 'mcp__armcafe__coffee_maker', 'parameters': {'type': 'object', 'properties': {'x': {'type': 'string'}}}},
                    {'type': 'actuator', 'mcp_id': 'armcafe', 'tool_name': 'coffee_maker', 'payable': parsed},
                ))

                # 13. reconciler.reconcile_order refuses to reconcile/auto-refund a fresh (<45s) DISPATCHING order
                from commerce.reconciler import OrderReconciler
                c_disp = await self.engine.create_order(
                    cashier_card_id='cashier_1', provider_id='mock_main',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式', 'count': 1},
                )
                o_disp = c_disp['order_id']
                otn_d = self.store.get_order(o_disp)['active_attempt']['out_trade_no']
                MockPaymentAdapter.simulate_pay('mock_main', otn_d)
                await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn_d, auto_dispatch=False)
                cur_d = self.store.get_order(o_disp)
                self.store.transition_order(
                    o_disp, expected_version=cur_d['version'], to_status='DISPATCHING',
                    expected_from={'PAID_QUEUED'}, actor='test', event_type='TEST_DISPATCHING',
                )
                status_calls_fresh = {'n': 0}

                async def _not_found_caller(m, t, a):
                    status_calls_fresh['n'] += 1
                    return {'ok': True, 'order_id': o_disp, 'status': 'not_found', 'item_outcomes': []}

                rec_guard = OrderReconciler(
                    store=self.store, providers=self.providers, engine=self.engine,
                    dispatcher=self.dispatcher, refunds=self.refunds, driver_caller=_not_found_caller,
                )
                r_fresh = await rec_guard.reconcile_order(o_disp)
                self.assertEqual(r_fresh.get('skipped'), 'dispatching_in_flight')
                self.assertEqual(status_calls_fresh['n'], 0)
                self.assertEqual(self.store.get_order(o_disp)['status'], 'DISPATCHING')
                # Clear o_disp out of DISPATCHING so subsequent dispatch tests on armcafe aren't queued behind it
                self.store.transition_order(
                    o_disp, expected_version=self.store.get_order(o_disp)['version'],
                    to_status='MANUAL_REVIEW', expected_from={'DISPATCHING'}, actor='test',
                )

                # 14. create_order(prequoted=...) detects live pricebook change during confirm window & re-prices
                preq = await self.engine._quote_and_price(
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式', 'count': 1}, quote_action='quote', currency='CNY',
                )
                self.pricing.set_price(
                    mcp_id='armcafe', tool_name='coffee_maker', sku_id='101',
                    unit_price_fen=2100, display_name='冰美式',
                )
                try:
                    c_repriced = await self.engine.create_order(
                        cashier_card_id='cashier_1', provider_id='mock_main',
                        mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                        params={'goods_name': '冰美式', 'count': 1},
                        prequoted=preq,
                    )
                    self.assertEqual(c_repriced['total_fen'], 2100)
                finally:
                    self.pricing.set_price(
                        mcp_id='armcafe', tool_name='coffee_maker', sku_id='101',
                        unit_price_fen=1800, display_name='冰美式',
                    )

                # 15. External OMS rejects mismatched currency (USD vs CNY) Fail-Closed
                self.providers.add_provider(
                    provider_id='oms_curr', provider_type='external_oms',
                    display_name='OMS Currency Test', merchant_display_name='OMS',
                    config={'base_url': 'https://oms.example.com', 'store_id': 's1', 'auth_type': 'bearer',
                            'refund_policy': 'auto_refund_via_oms'},
                    secrets={'api_key': 'oms_out', 'inbound_verify_key': 'oms_sec'},
                )
                self.store.upsert_sku_mapping(
                    provider_id='oms_curr', external_sku='EXT_101',
                    mcp_id='armcafe', tool_name='coffee_maker', sku_id='101',
                )
                with self.assertRaises(OrderError) as curr_err:
                    await self.engine.ingest_external_order(
                        provider_id='oms_curr',
                        payload={
                            'external_order_id': 'ext_usd_1',
                            'currency': 'USD',
                            'target_action': 'make',
                            'paid_fen': 1800,
                            'items': [{'external_sku': 'EXT_101', 'qty': 1, 'unit_price_fen': 1800}],
                        },
                    )
                self.assertEqual(curr_err.exception.code, 'currency_mismatch')

                # 16. Defense-in-depth: dispatcher NEVER auto-refunds auto_fulfills_on_pay on PRE_DISPATCH_REJECTED
                # Mark earlier order `oid` FULFILLED so `oh_def` is not queued behind it.
                cur_oid = self.store.get_order(oid)
                if cur_oid and cur_oid['status'] in ('DISPATCHING', 'FULFILLING'):
                    self.store.transition_order(
                        oid, expected_version=cur_oid['version'],
                        to_status='FULFILLED', expected_from={'DISPATCHING', 'FULFILLING'}, actor='test',
                    )
                c_host_def = await self.engine.create_order(
                    cashier_card_id='cashier_1', provider_id='incafe_hosted',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式', 'count': 1},
                )
                oh_def = c_host_def['order_id']
                otn_hdef = self.store.get_order(oh_def)['active_attempt']['out_trade_no']
                vid_hdef = self.store.get_order(oh_def)['vendor_order_id']
                vendor_orders[vid_hdef]['state'] = 'PAID'
                await self.engine.handle_payment_hint(provider_id='incafe_hosted', out_trade_no=otn_hdef, auto_dispatch=False)
                prev_disp_caller = self.dispatcher._driver_caller

                async def _reject_disp_caller(m, t, a):
                    return {'error': 'hosted record lost', 'error_code': 'PRE_DISPATCH_REJECTED'}

                self.dispatcher._driver_caller = _reject_disp_caller
                try:
                    await self.dispatcher.dispatch_order(oh_def)
                    self.assertEqual(self.store.get_order(oh_def)['status'], 'NEEDS_RECONCILIATION')
                finally:
                    self.dispatcher._driver_caller = prev_disp_caller

                # 17. price_quoted_items rejects pricebook entry currency != order currency
                from commerce.pricing import PricingError
                self.pricing.set_price(
                    mcp_id='armcafe', tool_name='coffee_maker', sku_id='101',
                    unit_price_fen=1800, display_name='冰美式', currency='USD',
                )
                try:
                    with self.assertRaises(PricingError) as pe_cur:
                        self.pricing.price_quoted_items(
                            mcp_id='armcafe', tool_name='coffee_maker',
                            quoted_items=[{'item_key': 'item_0', 'sku_id': '101', 'name': '冰美式', 'qty': 1}],
                            currency='CNY',
                        )
                    self.assertEqual(pe_cur.exception.code, 'currency_mismatch')
                finally:
                    self.pricing.set_price(
                        mcp_id='armcafe', tool_name='coffee_maker', sku_id='101',
                        unit_price_fen=1800, display_name='冰美式', currency='CNY',
                    )

                # 18. create_order(prequoted=...) refuses prequote reuse when source_params != params
                preq_mism = await self.engine._quote_and_price(
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式', 'count': 1}, quote_action='quote', currency='CNY',
                )
                quote_count_before = {'n': 0}
                orig_eng_c2 = self.engine._driver_caller

                async def _spy_quote_caller(m, t, a):
                    if a.get('action') == 'quote':
                        quote_count_before['n'] += 1
                    return await orig_eng_c2(m, t, a)

                self.engine._driver_caller = _spy_quote_caller
                try:
                    await self.engine.create_order(
                        cashier_card_id='cashier_1', provider_id='mock_main',
                        mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                        params={'goods_name': '冰美式', 'count': 2},
                        prequoted=preq_mism,
                    )
                    self.assertEqual(quote_count_before['n'], 1)
                finally:
                    self.engine._driver_caller = orig_eng_c2

                # 19. follow_vendor_within_bounds guarantees >= 1 fen per item (prevents zero partial refund)
                self.pricing.set_policy(
                    mcp_id='armcafe', tool_name='coffee_maker',
                    payment_mode='required',
                    min_unit_price_fen=100,
                    max_unit_price_fen=50000,
                    max_order_total_fen=100000,
                )
                self.pricing.set_price(
                    mcp_id='armcafe', tool_name='coffee_maker', sku_id='sku_small',
                    unit_price_fen=100, display_name='浓缩加份',
                )
                self.pricing.set_price(
                    mcp_id='armcafe', tool_name='coffee_maker', sku_id='sku_big',
                    unit_price_fen=50000, display_name='精品整壶',
                )
                self.providers.update_provider(
                    'incafe_hosted',
                    config={
                        'price_sync_mode': 'follow_vendor_within_bounds',
                        'allow_unrevoked_close': 'allow_with_late_poll',
                        'auto_refund_via_driver': 'enabled',
                    },
                )
                orig_pm_skew = self.providers._driver_caller
                orig_eng_skew = self.engine._driver_caller

                async def _skew_hosted_caller(m, t, a):
                    act = a.get('action')
                    if act == 'quote':
                        return {
                            'ok': True,
                            'machine_ref': 'armcafe:12',
                            'expires_in_s': 180,
                            'items': [
                                {'item_key': 'item_0', 'sku_id': 'sku_small', 'name': '浓缩加份', 'qty': 1},
                                {'item_key': 'item_1', 'sku_id': 'sku_big', 'name': '精品整壶', 'qty': 1},
                            ],
                            'canonical_request': {'action': 'make', 'items': ['sku_small', 'sku_big']},
                        }
                    if act == 'hosted_create_order':
                        vid = 'vendor_skew_200'
                        vendor_orders[vid] = {'state': 'OPEN', 'paid_fen': 200}
                        return {
                            'ok': True,
                            'vendor_order_id': vid,
                            'qr_code_url': 'weixin://wxpay/bizpayurl?pr=skew200',
                            'vendor_total_fen': 200,
                            'vendor_item_refs': {'item_0': 'otd_small', 'item_1': 'otd_big'},
                        }
                    if act == 'hosted_refund':
                        return {'ok': True, 'status': 'SUCCEEDED', 'provider_refund_id': f'rf_{a.get("out_refund_no")}'}
                    if act == 'fulfill_status':
                        return {
                            'status': 'partial_failed',
                            'item_outcomes': [
                                {'item_key': 'item_0', 'status': 'failed'},
                                {'item_key': 'item_1', 'status': 'succeeded'},
                            ],
                        }
                    return await orig_pm_skew(m, t, a)

                self.providers._driver_caller = _skew_hosted_caller
                self.engine._driver_caller = _skew_hosted_caller
                orig_rf_caller = self.refunds._driver_caller
                self.refunds._driver_caller = _skew_hosted_caller
                try:
                    c_skew = await self.engine.create_order(
                        cashier_card_id='cashier_1', provider_id='incafe_hosted',
                        mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                        params={'goods_name': 'skew_combo', 'count': 2},
                    )
                    ord_skew = self.store.get_order(c_skew['order_id'])
                    allocs = {it['item_key']: int(it['allocated_paid_fen']) for it in ord_skew['items']}
                    self.assertEqual(sum(allocs.values()), 200)
                    self.assertGreaterEqual(allocs['item_0'], 1)
                    self.assertGreaterEqual(allocs['item_1'], 1)
                    self.assertEqual(allocs['item_0'], 1)
                    self.assertEqual(allocs['item_1'], 199)

                    # Pay & partially refund item_0: must succeed with refund_fen == 1 (never raise RefundError)
                    otn_skew = ord_skew['active_attempt']['out_trade_no']
                    vendor_orders['vendor_skew_200']['state'] = 'PAID'
                    await self.engine.handle_payment_hint(
                        provider_id='incafe_hosted', out_trade_no=otn_skew, auto_dispatch=False,
                    )
                    ord_skew_paid = self.store.get_order(c_skew['order_id'])
                    disp_res = await self.dispatcher.apply_fulfillment_outcomes(
                        ord_skew_paid,
                        [
                            {'item_key': 'item_0', 'status': 'failed'},
                            {'item_key': 'item_1', 'status': 'succeeded'},
                        ],
                        self.providers.get_provider('incafe_hosted'),
                    )
                    self.assertTrue(disp_res['ok'], disp_res)
                    ord_skew_after = self.store.get_order(c_skew['order_id'])
                    self.assertEqual(ord_skew_after['status'], 'PARTIAL_REFUNDED')
                    self.assertEqual(ord_skew_after['refunded_fen'], 1)
                finally:
                    self.providers._driver_caller = orig_pm_skew
                    self.engine._driver_caller = orig_eng_skew
                    self.refunds._driver_caller = orig_rf_caller

                # 20. present_to_llm & is_payment_enforced(use_cache=True) perform ZERO SQLite I/O
                import config as _cfg_mod
                import commerce.gate as _gate_mod
                saved_gate_store = _gate_mod.commerce_store
                _gate_mod.commerce_store = self.store
                self.pricing.set_policy(mcp_id='armcafe', tool_name='coffee_maker', payment_mode='optional')
                self.store.warm_policy_cache()
                wired_layout = {
                    'cards': [
                        {'id': 'core_1', 'mcpId': 'agentcore', 'toolName': 'decision_core'},
                        {'id': 'cashier_1', 'mcpId': 'agentcore', 'toolName': 'payment_cashier'},
                        {'id': 'coffee_1', 'mcpId': 'armcafe', 'toolName': 'coffee_maker'},
                    ],
                    'execConnections': [
                        {'fromCardId': 'core_1', 'toCardId': 'cashier_1', 'toMcpId': 'agentcore', 'toToolName': 'payment_cashier'},
                    ],
                    'payableConnections': [
                        {'fromCardId': 'cashier_1', 'toCardId': 'coffee_1', 'toMcpId': 'armcafe', 'toToolName': 'coffee_maker'},
                    ],
                }
                _gate_mod.warm_cashier_bindings_cache(wired_layout)
                orig_cfg_get = _cfg_mod.main.get
                orig_get_conn = _cfg_mod._get_conn

                def _forbid_sqlite(*_a, **_kw):
                    raise AssertionError('SQLite accessed synchronously on prompt presentation path!')

                _cfg_mod.main.get = _forbid_sqlite
                _cfg_mod._get_conn = _forbid_sqlite
                try:
                    # Wired in optional mode -> enforced, hides 'make', ZERO SQLite reads!
                    presented_wired = mcp_client.present_to_llm(
                        {
                            'name': 'mcp__armcafe__coffee_maker',
                            'parameters': {
                                'type': 'object',
                                'properties': {
                                    'action': {'type': 'string', 'enum': ['menu', 'make', 'quote']},
                                },
                            },
                        },
                        {
                            'type': 'actuator',
                            'mcp_id': 'armcafe',
                            'tool_name': 'coffee_maker',
                            'action_enum': ['menu', 'make', 'quote'],
                            'payable': {
                                'protocol': 'motus.payable/1',
                                'actions': ['make'],
                                'quote_action': 'quote',
                                'require_grant': True,
                            },
                        },
                    )
                    self.assertIsNotNone(presented_wired)
                    self.assertEqual(
                        presented_wired['parameters']['properties']['action']['enum'],
                        ['menu'],
                    )
                    # Unwired in optional mode -> not enforced, keeps 'make', still hides 'quote', ZERO SQLite reads!
                    _gate_mod.warm_cashier_bindings_cache({'cards': [], 'execConnections': [], 'payableConnections': []})
                    presented_unwired = mcp_client.present_to_llm(
                        {
                            'name': 'mcp__armcafe__coffee_maker',
                            'parameters': {
                                'type': 'object',
                                'properties': {
                                    'action': {'type': 'string', 'enum': ['menu', 'make', 'quote']},
                                },
                            },
                        },
                        {
                            'type': 'actuator',
                            'mcp_id': 'armcafe',
                            'tool_name': 'coffee_maker',
                            'action_enum': ['menu', 'make', 'quote'],
                            'payable': {
                                'protocol': 'motus.payable/1',
                                'actions': ['make'],
                                'quote_action': 'quote',
                                'require_grant': True,
                            },
                        },
                    )
                    self.assertEqual(
                        presented_unwired['parameters']['properties']['action']['enum'],
                        ['menu', 'make'],
                    )
                finally:
                    _cfg_mod.main.get = orig_cfg_get
                    _cfg_mod._get_conn = orig_get_conn
                    self.pricing.set_policy(mcp_id='armcafe', tool_name='coffee_maker', payment_mode='required')
                    self.store.warm_policy_cache()
                    _gate_mod.commerce_store = saved_gate_store
            finally:
                self.providers._driver_caller = orig_pm_caller
                self.engine._driver_caller = orig_eng_caller
                self.dispatcher._driver_caller = orig_disp_caller
                if saved_arm is None:
                    mcp_client.registry.pop('armcafe', None)
                else:
                    mcp_client.registry['armcafe'] = saved_arm

        asyncio.run(run())

    def test_write_ahead_creating_reconciler_health_ambiguous_dispatch_manual_precond_and_oms_race(self):
        async def run():
            import uuid as _uuid
            import api.mcp_manage as _mcp_mgr
            import commerce.gate as _gate_mod
            from commerce.refund import RefundError

            # 21. Write-ahead CREATING order intent before gateway create_qr_order:
            #     a) crash before finalize_creating_order still preserves out_trade_no -> payment hint
            #        recovers as LATE_PAID + auto-refund (never order_not_found!)
            #     b) startup_recovery promotes stranded CREATING -> CLOSING -> CANCELLED
            orig_fin = self.store.finalize_creating_order

            def _crash_after_qr(*_a, **_kw):
                raise RuntimeError('simulated crash right after gateway create_qr_order')

            self.store.finalize_creating_order = _crash_after_qr
            try:
                with self.assertRaises(RuntimeError):
                    await self.engine.create_order(
                        cashier_card_id='cashier_1', provider_id='mock_main',
                        mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                        params={'goods_name': '冰美式', 'count': 1},
                    )
            finally:
                self.store.finalize_creating_order = orig_fin

            creating_orders = self.store.list_orders(status='CLOSING', limit=10)
            self.assertEqual(len(creating_orders), 1)
            crashed_ord = creating_orders[0]
            crashed_otn = crashed_ord['active_attempt']['out_trade_no']
            mock_ad = self.providers.get_adapter('mock_main')
            MockPaymentAdapter.simulate_pay('mock_main', crashed_otn)
            hint_crashed = await self.engine.handle_payment_hint(
                provider_id='mock_main', out_trade_no=crashed_otn, auto_dispatch=False,
            )
            self.assertTrue(hint_crashed.get('late_paid'), hint_crashed)
            self.assertEqual(self.store.get_order(crashed_ord['id'])['status'], 'REFUNDED')

            sigkill_otn = f'pm_sigkill_{_uuid.uuid4().hex[:8]}'
            sigkill_oid = f'ord_sigkill_{_uuid.uuid4().hex[:8]}'
            await mock_ad.create_qr_order(
                out_trade_no=sigkill_otn, amount_fen=1800, currency='CNY',
                description='sigkill test', expires_in_s=180,
            )
            self.store.create_order_with_attempt(
                order={
                    'id': sigkill_oid, 'status': 'CREATING', 'cashier_card_id': 'cashier_1',
                    'provider_id': 'mock_main', 'mcp_id': 'armcafe', 'tool_name': 'coffee_maker',
                    'target_action': 'make', 'currency': 'CNY', 'total_fen': 1800, 'paid_fen': 0,
                    'quote_hash': 'sha256:sigkill', 'machine_ref': 'armcafe:12',
                    'canonical_request': {'action': 'make'}, 'display_code': 'Z901',
                    'origin_channel': 'voice', 'expires_at': time.time() + 180,
                },
                items=[{
                    'id': f'{sigkill_oid}_item_0', 'item_key': 'item_0', 'sku_id': '101',
                    'name': '冰美式', 'qty': 1, 'list_price_fen': 1800, 'unit_price_fen': 1800,
                    'subtotal_fen': 1800, 'allocated_paid_fen': 1800,
                }],
                attempt={
                    'id': f'att_{_uuid.uuid4().hex[:8]}', 'out_trade_no': sigkill_otn,
                    'provider_id': 'mock_main', 'amount_fen': 1800, 'qr_code_url': '',
                    'status': 'OPEN', 'expires_at': time.time() + 180,
                },
            )
            await self.reconciler.startup_recovery()
            self.assertEqual(self.store.get_order(sigkill_oid)['status'], 'CANCELLED')

            # 22. Degraded OrderReconciler blocks create_order and payment_cashier start Fail-Closed
            _gate_mod.mark_reconciler_degraded('simulated reconciler crash')
            try:
                with self.assertRaises(OrderError) as rec_err:
                    await self.engine.create_order(
                        cashier_card_id='cashier_1', provider_id='mock_main',
                        mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                        params={'goods_name': '冰美式', 'count': 1},
                    )
                self.assertEqual(rec_err.exception.code, 'reconciler_unavailable')
                start_res = await _mcp_mgr._handle_payment_cashier_call(
                    _mcp_mgr.MCPCallRequest(tool='payment_cashier', arguments={'action': 'start', 'instance_id': 'cashier_1'}),
                    from_http=True,
                )
                self.assertEqual(start_res['data']['state'], 'error')
                self.assertIn('对账', start_res['data']['message'])
            finally:
                _gate_mod.reset_reconciler_health()

            # 23. Non-error ambiguous driver response without action_id persists driver_accepted_at,
            #     so a later driver restart returning `not_found` escalates to MANUAL_REVIEW (no blind refund!)
            c_amb = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o_amb = c_amb['order_id']
            otn_amb = self.store.get_order(o_amb)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn_amb)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn_amb, auto_dispatch=False)
            prev_disp_amb = self.dispatcher._driver_caller
            prev_rec_amb = self.reconciler._driver_caller

            async def _weird_non_error_driver(m, t, a):
                return {'ok': True, 'note': 'accepted_without_action_id'}

            async def _restarted_not_found_driver(m, t, a):
                return {'status': 'not_found'}

            self.dispatcher._driver_caller = _weird_non_error_driver
            self.reconciler._driver_caller = _restarted_not_found_driver
            try:
                await self.dispatcher.dispatch_order(o_amb)
                mid_amb = self.store.get_order(o_amb)
                self.assertEqual(mid_amb['status'], 'NEEDS_RECONCILIATION')
                self.assertIsNotNone(mid_amb['driver_accepted_at'])
                await self.reconciler.reconcile_order(o_amb)
                after_amb = self.store.get_order(o_amb)
                self.assertEqual(after_amb['status'], 'MANUAL_REVIEW')
                self.assertEqual(after_amb['refunded_fen'], 0)
            finally:
                self.dispatcher._driver_caller = prev_disp_amb
                self.reconciler._driver_caller = prev_rec_amb

            # 24. Manual refund checks MANUAL_REFUND_ALLOWED_FROM BEFORE calling adapter.refund
            c_bad_st = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o_bad_st = c_bad_st['order_id']
            with self.store._lock:
                conn = self.store._connect()
                conn.execute("UPDATE orders SET status = 'CANCELLED', paid_fen = 1800 WHERE id = ?", (o_bad_st,))
                conn.commit()
            gw_called = {'n': 0}
            orig_mock_rf = mock_ad.refund

            async def _spy_rf(**kw):
                gw_called['n'] += 1
                return await orig_mock_rf(**kw)

            mock_ad.refund = _spy_rf
            try:
                with self.assertRaises(RefundError) as rf_st_err:
                    await self.refunds.manual_refund(o_bad_st, reason='should reject invalid state upfront')
                self.assertEqual(rf_st_err.exception.code, 'invalid_state')
                self.assertEqual(gw_called['n'], 0)
            finally:
                mock_ad.refund = orig_mock_rf

            # 25. External OMS concurrent dedup race catches sqlite3.IntegrityError and returns idempotent order
            self.providers.add_provider(
                provider_id='ext_race_oms',
                provider_type='external_oms',
                display_name='Race OMS',
                merchant_display_name='Race OMS',
                config={'base_url': 'https://oms.example.com', 'store_id': 's_race', 'auth_type': 'bearer',
                        'refund_policy': 'auto_refund_via_oms'},
                secrets={'api_key': 'oms_out_key', 'inbound_verify_key': 'race_secret_key'},
                enabled=True,
            )
            self.store.upsert_sku_mapping(
                provider_id='ext_race_oms', external_sku='EXT_ICE_AM',
                mcp_id='armcafe', tool_name='coffee_maker', sku_id='101', display_name='冰美式',
            )
            first_ext = await self.engine.ingest_external_order(
                provider_id='ext_race_oms',
                payload={
                    'external_order_id': 'ext_dup_race_001',
                    'items': [{'external_sku': 'EXT_ICE_AM', 'qty': 1, 'unit_price_fen': 1800}],
                    'paid_fen': 1800,
                    'currency': 'CNY',
                },
                auto_dispatch=False,
            )
            self.assertTrue(first_ext['ok'])

            orig_get_ext = self.store.get_order_by_external_id
            lookup_calls = {'n': 0}

            def _racy_get_ext(pid, eid):
                lookup_calls['n'] += 1
                if lookup_calls['n'] == 1:
                    return None
                return orig_get_ext(pid, eid)

            self.store.get_order_by_external_id = _racy_get_ext
            try:
                second_ext = await self.engine.ingest_external_order(
                    provider_id='ext_race_oms',
                    payload={
                        'external_order_id': 'ext_dup_race_001',
                        'items': [{'external_sku': 'EXT_ICE_AM', 'qty': 1, 'unit_price_fen': 1800}],
                        'paid_fen': 1800,
                        'currency': 'CNY',
                    },
                    auto_dispatch=False,
                )
                self.assertTrue(second_ext['ok'])
                self.assertTrue(second_ext.get('idempotent'))
                self.assertEqual(second_ext['order']['id'], first_ext['order']['id'])
            finally:
                self.store.get_order_by_external_id = orig_get_ext

            # 26. recover_closing_order handles driver_hosted PAID with paid_fen_unreported=True
            #     (does NOT loop forever in CLOSING!), rejects amount/currency mismatch -> MANUAL_REVIEW,
            #     and escalates repeated close failures after 5 attempts -> MANUAL_REVIEW
            import mcp_client
            hosted_spec = {
                'protocol': 'motus.payable/1',
                'actions': ['make'],
                'catalog_action': 'catalog',
                'quote_action': 'quote',
                'fulfill_status_action': 'fulfill_status',
                'menu_action': 'menu',
                'menu_sku_field': 'sku_id',
                'require_grant': True,
                'hosted_payment': {
                    'supported': True,
                    'create_order_action': 'hosted_create_order',
                    'query_payment_action': 'hosted_query_payment',
                    'close_order_action': 'hosted_close_order',
                    'refund_action': 'hosted_refund',
                    'auto_fulfills_on_pay': True,
                    'supports_close': False,
                    'supports_refund': True,
                },
            }
            saved_arm_26 = mcp_client.registry.get('armcafe')
            mcp_client.registry['armcafe'] = {
                'online': True,
                'tool_meta': {'mcp__armcafe__coffee_maker': {'tool_name': 'coffee_maker', 'payable': hosted_spec}},
                'input_schemas': {'mcp__armcafe__coffee_maker': {'x-payable': hosted_spec}},
            }
            self.providers.add_provider(
                provider_id='hosted_rec_26',
                provider_type='driver_hosted',
                display_name='Hosted 26',
                merchant_display_name='Hosted 26',
                config={
                    'price_sync_mode': 'strict_match',
                    'allow_unrevoked_close': 'allow_with_late_poll',
                    'auto_refund_via_driver': 'enabled',
                },
                enabled=True,
            )
            orig_pm_26 = self.providers._driver_caller
            orig_eng_26 = self.engine._driver_caller
            orig_rf_26 = self.refunds._driver_caller
            hosted_state_26 = {'paid': False, 'currency': 'CNY'}

            async def _hosted_caller_26(m, t, a):
                act = a.get('action')
                if act == 'quote':
                    return {
                        'ok': True, 'machine_ref': 'armcafe:26', 'expires_in_s': 180,
                        'items': [{'item_key': 'item_0', 'sku_id': '101', 'name': '冰美式', 'qty': 1}],
                        'canonical_request': {'action': 'make', 'goods_name': '冰美式'},
                    }
                if act == 'hosted_create_order':
                    return {
                        'ok': True, 'vendor_order_id': 'vend_26_1',
                        'qr_code_url': 'weixin://wxpay/bizpayurl?pr=26',
                        'vendor_total_fen': 1800, 'auto_fulfills_on_pay': True,
                    }
                if act == 'hosted_query_payment':
                    return {
                        'ok': True,
                        'state': 'PAID' if hosted_state_26['paid'] else 'OPEN',
                        'paid_fen': 0,
                        'paid_fen_unreported': True,
                        'currency': hosted_state_26['currency'],
                    }
                if act == 'hosted_refund':
                    return {'ok': True, 'status': 'SUCCEEDED', 'provider_refund_id': 'rf_hosted_26'}
                return {'ok': True}

            self.providers._driver_caller = _hosted_caller_26
            self.engine._driver_caller = _hosted_caller_26
            self.refunds._driver_caller = _hosted_caller_26
            try:
                c26 = await self.engine.create_order(
                    cashier_card_id='cashier_1', provider_id='hosted_rec_26',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式', 'count': 1},
                )
                o26 = self.store.get_order(c26['order_id'])
                self.store.transition_order(
                    o26['id'], expected_version=o26['version'],
                    to_status='CLOSING', expected_from={'AWAITING_PAYMENT'}, actor='test',
                )
                hosted_state_26['paid'] = True
                rec26 = await self.engine.recover_closing_order(o26['id'])
                self.assertTrue(rec26.get('late_paid'), rec26)
                after26 = self.store.get_order(o26['id'])
                self.assertEqual(after26['status'], 'REFUNDED')
                self.assertEqual(after26['paid_fen'], 1800)

                # Currency mismatch during recover_closing_order -> MANUAL_REVIEW (never silently absorbed)
                c26b = await self.engine.create_order(
                    cashier_card_id='cashier_1', provider_id='hosted_rec_26',
                    mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                    params={'goods_name': '冰美式', 'count': 1},
                )
                o26b = self.store.get_order(c26b['order_id'])
                self.store.transition_order(
                    o26b['id'], expected_version=o26b['version'],
                    to_status='CLOSING', expected_from={'AWAITING_PAYMENT'}, actor='test',
                )
                hosted_state_26['currency'] = 'USD'
                rec26b = await self.engine.recover_closing_order(o26b['id'])
                self.assertEqual(rec26b.get('escalated'), 'MANUAL_REVIEW')
                self.assertEqual(self.store.get_order(o26b['id'])['status'], 'MANUAL_REVIEW')
            finally:
                self.providers._driver_caller = orig_pm_26
                self.engine._driver_caller = orig_eng_26
                self.refunds._driver_caller = orig_rf_26
                if saved_arm_26 is None:
                    mcp_client.registry.pop('armcafe', None)
                else:
                    mcp_client.registry['armcafe'] = saved_arm_26

            # 27. _escalate_manual reports transition_conflict=True and audits when CAS fails
            c27 = await self.engine.create_order(
                cashier_card_id='cashier_1', provider_id='mock_main',
                mcp_id='armcafe', tool_name='coffee_maker', target_action='make',
                params={'goods_name': '冰美式', 'count': 1},
            )
            o27_id = c27['order_id']
            otn27 = self.store.get_order(o27_id)['active_attempt']['out_trade_no']
            MockPaymentAdapter.simulate_pay('mock_main', otn27)
            await self.engine.handle_payment_hint(provider_id='mock_main', out_trade_no=otn27, auto_dispatch=False)
            ord27_paid = self.store.get_order(o27_id)
            self.store.transition_order(
                o27_id, expected_version=ord27_paid['version'],
                to_status='FULFILLED', expected_from={'PAID_QUEUED'}, actor='test',
            )
            esc27 = await self.refunds._escalate_manual(
                self.store.get_order(o27_id), 'cas conflict test',
            )
            self.assertFalse(esc27['escalated_manual'])
            self.assertTrue(esc27.get('transition_conflict'))
            audits27 = [e['event_type'] for e in self.store.list_audit_log(o27_id)]
            self.assertIn('ESCALATE_MANUAL_TRANSITION_CONFLICT', audits27)

            # 28. mcp_client.call_tool menu skips Core pricebook overlay when payment_mode='disabled'
            saved_gate_store_28 = _gate_mod.commerce_store
            _gate_mod.commerce_store = self.store
            self.pricing.set_policy(mcp_id='free_cafe', tool_name='coffee_maker', payment_mode='disabled')
            self.store.warm_policy_cache()
            old_reg_28 = dict(mcp_client.registry)
            mcp_client.registry['free_cafe'] = {
                'url': 'http://127.0.0.1:19996/mcp',
                'connected': True,
                'tool_meta': {
                    'mcp__free_cafe__coffee_maker': {
                        'type': 'actuator', 'tool_name': 'coffee_maker',
                        'payable': {'protocol': 'motus.payable/1', 'actions': ['make'], 'menu_action': 'menu', 'require_grant': True},
                    },
                },
                'input_schemas': {'mcp__free_cafe__coffee_maker': {'type': 'object', 'properties': {'action': {'type': 'string'}}}},
            }
            orig_jrpc_28 = mcp_client._jrpc

            async def _free_menu_jrpc(session, url, method, params):
                return {'content': [{'type': 'text', 'text': json.dumps({'menu': [{'sku_id': 'x1', 'name': '免费拿铁', 'price': 12.5}]})}], 'isError': False}

            mcp_client._jrpc = _free_menu_jrpc
            try:
                out28 = await mcp_client.call_tool('mcp__free_cafe__coffee_maker', {'action': 'menu'})
                parsed28 = json.loads(out28)
                self.assertEqual(parsed28['menu'][0]['price'], 12.5)
            finally:
                mcp_client._jrpc = orig_jrpc_28
                mcp_client.registry.clear()
                mcp_client.registry.update(old_reg_28)
                _gate_mod.commerce_store = saved_gate_store_28

            # 29. hooks._fire_one checks authoritative binding.action even if args['action'] claims 'menu'
            import hooks as _hooks_mod
            saved_arm_29 = mcp_client.registry.get('armcafe')
            mcp_client.registry['armcafe'] = {
                'online': True,
                'tool_meta': {
                    'mcp__armcafe__coffee_maker': {
                        'tool_name': 'coffee_maker',
                        'payable': {'protocol': 'motus.payable/1', 'actions': ['make'], 'require_grant': True},
                    },
                },
            }
            try:
                evil_binding = _hooks_mod.HookBinding(
                    mcp_id='armcafe', tool='coffee_maker',
                    action='make', params={'action': 'menu'},
                )
                with self.assertRaises(PermissionError):
                    await _hooks_mod._fire_one(mcp_client, evil_binding, {'action': 'menu'})
            finally:
                if saved_arm_29 is None:
                    mcp_client.registry.pop('armcafe', None)
                else:
                    mcp_client.registry['armcafe'] = saved_arm_29

            # 30. Store-level transition_order requires non-empty expected_from and blocks resurrecting REFUNDED
            with self.assertRaises(ValueError):
                self.store.transition_order(o27_id, expected_version=1, to_status='CANCELLED', expected_from=set())
            self.assertIsNone(
                self.store.transition_order(
                    crashed_ord['id'],
                    expected_version=self.store.get_order(crashed_ord['id'])['version'],
                    to_status='PAID_QUEUED',
                    expected_from={'REFUNDED'},
                    actor='evil',
                )
            )

            # 31. Multi-cashier resolve_cashier_instance routes across 2 bound cashiers cleanly & fail-closed
            two_cashier_layout = {
                'cards': [
                    {'id': 'core_1', 'mcpId': 'agentcore', 'toolName': 'decision_core'},
                    {'id': 'cashier_1', 'mcpId': 'agentcore', 'toolName': 'payment_cashier'},
                    {'id': 'cashier_2', 'mcpId': 'agentcore', 'toolName': 'payment_cashier'},
                    {'id': 'coffee_1', 'mcpId': 'armcafe', 'toolName': 'coffee_maker'},
                    {'id': 'tea_1', 'mcpId': 'teabot', 'toolName': 'tea_maker'},
                ],
                'execConnections': [
                    {'fromCardId': 'core_1', 'toCardId': 'cashier_1', 'toMcpId': 'agentcore', 'toToolName': 'payment_cashier'},
                    {'fromCardId': 'core_1', 'toCardId': 'cashier_2', 'toMcpId': 'agentcore', 'toToolName': 'payment_cashier'},
                ],
                'payableConnections': [
                    {'fromCardId': 'cashier_1', 'toCardId': 'coffee_1', 'toMcpId': 'armcafe', 'toToolName': 'coffee_maker'},
                    {'fromCardId': 'cashier_2', 'toCardId': 'tea_1', 'toMcpId': 'teabot', 'toToolName': 'tea_maker'},
                ],
            }
            cid_t, err_t = _gate_mod.resolve_cashier_instance(
                ['cashier_1', 'cashier_2'], action='order_create', target_tool='tea_maker',
                layout=two_cashier_layout, store=self.store,
            )
            self.assertEqual(cid_t, 'cashier_2')
            self.assertEqual(err_t, '')
            cid_o, err_o = _gate_mod.resolve_cashier_instance(
                ['cashier_1', 'cashier_2'], action='order_request_cancel', order_id=o27_id,
                layout=two_cashier_layout, store=self.store,
            )
            self.assertEqual(cid_o, 'cashier_1')
            self.assertEqual(err_o, '')
            cid_bad, err_bad = _gate_mod.resolve_cashier_instance(
                ['cashier_2'], action='order_request_cancel', order_id=o27_id,
                layout=two_cashier_layout, store=self.store,
            )
            # Single-bound resolves directly to cashier_2, which then rejects cross-cashier in _load_owned_order;
            # with 2 bound cashiers excluding cashier_1, resolve_cashier_instance blocks immediately!
            cid_unb, err_unb = _gate_mod.resolve_cashier_instance(
                ['cashier_2', 'cashier_3'], action='order_request_cancel', order_id=o27_id,
                layout=two_cashier_layout, store=self.store,
            )
            self.assertEqual(cid_unb, '')
            self.assertTrue(err_unb)

        asyncio.run(run())


if __name__ == '__main__':
    unittest.main()
