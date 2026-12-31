"""Deterministic post-payment fulfillment dispatcher (bypasses LLM completely).

After verified payment, persists DISPATCHING with a fresh grant_jti + fulfill_nonce
BEFORE calling the driver, signs a single-use `_payment_grant`, serializes orders per
physical device via FIFO queue, and handles ACP completion callbacks cleanly.
"""

from __future__ import annotations

import asyncio
import secrets
import time
import uuid
import weakref
from typing import Any, Awaitable, Callable

from commerce.display import publish_order_closed, publish_order_update
from commerce.grant import GrantIssuer, grant_issuer
from commerce.refund import RefundEngine, refund_engine
from commerce.store import CommerceStore, commerce_store
from payment.manager import PaymentManager, payment_manager


class FulfillmentDispatcher:
    def __init__(
        self,
        *,
        store: CommerceStore | None = None,
        providers: PaymentManager | None = None,
        issuer: GrantIssuer | None = None,
        refunds: RefundEngine | None = None,
        driver_caller: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    ):
        self._store = store or commerce_store
        self._providers = providers or payment_manager
        self._issuer = issuer or grant_issuer
        self._refunds = refunds or refund_engine
        self._driver_caller = driver_caller
        self._device_locks: weakref.WeakValueDictionary[tuple[str, str], asyncio.Lock] = weakref.WeakValueDictionary()
        self._active_tasks: set[asyncio.Task] = set()
        self._pending_order_ids: set[str] = set()
        self._busy_retry_not_before: dict[str, float] = {}
        self._last_oms_err: dict[str, str] = {}

    @property
    def issuer(self) -> GrantIssuer:
        return self._issuer

    def _lock_for(self, mcp_id: str, tool_name: str) -> asyncio.Lock:
        key = (mcp_id, tool_name)
        lock = self._device_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._device_locks[key] = lock
        return lock

    async def _call_driver(self, mcp_id: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._driver_caller is not None:
            return await self._driver_caller(mcp_id, tool_name, args)
        import mcp_client
        return await mcp_client.call_tool_direct(mcp_id, tool_name, args, timeout_s=30.0)

    def schedule_dispatch(self, order_id: str) -> asyncio.Task | None:
        if order_id in self._pending_order_ids:
            return None
        not_before = self._busy_retry_not_before.get(order_id, 0.0)
        if not_before and time.time() < not_before:
            return None
        self._pending_order_ids.add(order_id)
        task = asyncio.create_task(self.dispatch_order(order_id), name=f'commerce-dispatch:{order_id}')
        self._active_tasks.add(task)

        def _done(t: asyncio.Task) -> None:
            self._active_tasks.discard(t)
            self._pending_order_ids.discard(order_id)
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    print(f'[commerce/dispatcher] unhandled dispatch task error for {order_id}: {type(exc).__name__}: {exc}')

        task.add_done_callback(_done)
        return task

    async def dispatch_order(self, order_id: str) -> dict[str, Any]:
        """Dispatch a single PAID_QUEUED order to its physical driver with a signed grant."""
        order = await asyncio.to_thread(self._store.get_order, order_id)
        if order is None:
            self._busy_retry_not_before.pop(order_id, None)
            return {'ok': False, 'error': 'order_not_found'}
        if order['status'] != 'PAID_QUEUED':
            self._busy_retry_not_before.pop(order_id, None)
            return {'ok': False, 'skipped': f'status={order["status"]}'}

        # Lock-ordering invariant: always acquire per-device lock BEFORE store.order_lock(order_id).
        # Callers holding order_lock (e.g. on_acp_complete -> kick_next_queued) MUST NEVER await
        # dispatch_order inline; they enqueue via schedule_dispatch() (detached asyncio.Task).
        async with self._lock_for(order['mcp_id'], order['tool_name']), self._store.order_lock(order_id):
            order = await asyncio.to_thread(self._store.get_order, order_id)
            if order is None or order['status'] != 'PAID_QUEUED':
                self._busy_retry_not_before.pop(order_id, None)
                return {'ok': False, 'skipped': 'already_handled'}

            # Check if another order is already FULFILLING on this device; if so, stay queued until ACP completes.
            running = await asyncio.to_thread(
                self._store.list_orders,
                statuses=['DISPATCHING', 'FULFILLING'],
                mcp_id=order['mcp_id'],
                tool_name=order['tool_name'],
                limit=1,
            )
            if running:
                return {'ok': True, 'queued': True, 'waiting_on': running[0]['id']}

            # Always mint a fresh single-use jti per dispatch attempt (including PRE_DISPATCH_BUSY retries)
            # while keeping fulfill_nonce stable for the order's ACP completion correlation.
            grant_jti = f'grt_{uuid.uuid4().hex}'
            fulfill_nonce = order.get('fulfill_nonce') or f'fn_{secrets.token_hex(12)}'

            # Persist DISPATCHING BEFORE making any driver RPC (crash safety).
            dispatching = await asyncio.to_thread(
                self._store.transition_order,
                order['id'],
                expected_version=order['version'],
                to_status='DISPATCHING',
                expected_from={'PAID_QUEUED'},
                updates={'grant_jti': grant_jti, 'fulfill_nonce': fulfill_nonce},
                actor='dispatcher',
                event_type='FULFILLMENT_DISPATCHING',
                detail={'grant_jti': grant_jti},
            )
            if dispatching is None:
                return {'ok': False, 'skipped': 'cas_conflict'}

            provider = await asyncio.to_thread(self._providers.get_provider, dispatching['provider_id'])
            await publish_order_update(dispatching, provider)

            try:
                grant = self._issuer.issue(
                    order_id=dispatching['id'],
                    mcp_id=dispatching['mcp_id'],
                    tool=dispatching['tool_name'],
                    quote_hash=dispatching['quote_hash'],
                    paid_fen=int(dispatching['paid_fen']),
                    currency=dispatching['currency'],
                    fulfill_nonce=fulfill_nonce,
                    jti=grant_jti,
                )
            except Exception as exc:
                # No driver RPC has been issued yet (definitely not sent); refund safely instead
                # of stranding the paid order in DISPATCHING if grant signing is degraded.
                print(f'[commerce/dispatcher] CRITICAL: grant signing failed for {dispatching["id"]}: {type(exc).__name__}: {exc}')
                try:
                    rf = await self._refunds.auto_refund(
                        dispatching['id'],
                        reason_code='DISPATCH_DEFINITELY_NOT_SENT',
                        reason_detail=f'Failed to sign payment grant before dispatch: {exc}',
                    )
                    return {'ok': False, 'grant_sign_failed': True, 'refund_result': rf}
                except Exception as rf_exc:
                    return await self._mark_needs_reconciliation(
                        dispatching, f'grant signing failed ({exc}) and refund error ({rf_exc})', provider,
                    )

            # Build frozen execution payload with Core-locked item prices for driver verification & cloud ledger sync.
            canonical_req = dict(dispatching['canonical_request'])
            priced_items = [
                {
                    'item_key': it['item_key'],
                    'sku_id': it['sku_id'],
                    'qty': int(it['qty']),
                    'unit_price_fen': int(it['unit_price_fen']),
                    'subtotal_fen': int(it['subtotal_fen']),
                }
                for it in (dispatching.get('items') or [])
            ]
            driver_args = {
                **canonical_req,
                '_payment_grant': grant,
                '_priced_items': priced_items,
                '_total_fen': int(dispatching['total_fen']),
                '_currency': dispatching['currency'],
                '_machine_ref': dispatching.get('machine_ref', ''),
            }
            if dispatching.get('auto_fulfills_on_pay') and dispatching.get('vendor_order_id'):
                vendor_item_refs = {
                    it['item_key']: it['vendor_ref']
                    for it in (dispatching.get('items') or [])
                    if it.get('vendor_ref')
                }
                driver_args['_vendor_order_ref'] = {
                    'vendor_order_id': dispatching['vendor_order_id'],
                    'vendor_item_refs': vendor_item_refs,
                }

            try:
                res = await self._call_driver(dispatching['mcp_id'], dispatching['tool_name'], driver_args)
            except Exception as exc:
                # Transport failure / timeout: we CANNOT know whether the machine accepted the cup -> reconcile!
                return await self._mark_needs_reconciliation(dispatching, f'driver RPC exception: {exc}', provider)

            if not isinstance(res, dict):
                return await self._mark_needs_reconciliation(dispatching, 'non-dict driver response', provider)

            if res.get('error'):
                err_text = str(res['error'])
                err_code = str(res.get('error_code') or '').strip().upper()
                # Branch ONLY on explicit structured pre-dispatch error_code from Core transport
                # or the motus.payable/1 driver contract — NEVER guess from driver prose strings.
                if err_code == 'PRE_DISPATCH_BUSY':
                    # Dedicated counter (distinct from reconcile_attempts).
                    # PROVISIONAL / UNMEASURED on physical QarmBot ArmCafe (calibrate during real-machine
                    # run before enabling ARMCAFE_PAYMENT_REQUIRED=1): 24 retries with backoff min(15s, 2s*n)
                    # spans ~300s (~5 min), conservatively covering an external 2-cup brew + arm-park cycle
                    # before concluding machine unavailable.
                    attempts = int(dispatching.get('dispatch_busy_attempts') or 0) + 1
                    if attempts <= 24:
                        backoff_s = min(15.0, 2.0 * attempts)
                        self._busy_retry_not_before[dispatching['id']] = time.time() + backoff_s
                        while len(self._busy_retry_not_before) > 512:
                            self._busy_retry_not_before.pop(next(iter(self._busy_retry_not_before)), None)
                        requeued = await asyncio.to_thread(
                            self._store.transition_order,
                            dispatching['id'],
                            expected_version=dispatching['version'],
                            to_status='PAID_QUEUED',
                            expected_from={'DISPATCHING'},
                            updates={'dispatch_busy_attempts': attempts},
                            actor='dispatcher',
                            event_type='DISPATCH_REQUEUED_BUSY',
                            detail={'attempts': attempts, 'backoff_s': backoff_s, 'error': err_text[:200]},
                        )
                        return {'ok': True, 'requeued': True, 'attempts': attempts, 'order': requeued or dispatching}
                    self._busy_retry_not_before.pop(dispatching['id'], None)
                    rf = await self._refunds.auto_refund(
                        dispatching['id'],
                        reason_code='PRE_DISPATCH_UNAVAILABLE',
                        reason_detail=err_text[:200],
                    )
                    return {'ok': False, 'refunded': rf.get('ok', False), 'error': err_text}
                if err_code in ('PRE_DISPATCH_UNAVAILABLE', 'PRE_DISPATCH_REJECTED'):
                    # Defense-in-depth: never auto-refund an already-accepted or auto-fulfilling
                    # hosted order even if the driver returns a pre-dispatch error code (e.g. lost
                    # local hosted_orders file); escalate to reconciliation / manual review instead.
                    if dispatching.get('auto_fulfills_on_pay') or dispatching.get('driver_accepted_at'):
                        return await self._mark_needs_reconciliation(
                            dispatching, f'{err_code} on accepted/auto-fulfill order: {err_text}', provider,
                        )
                    reason_code = (
                        'PRE_DISPATCH_UNAVAILABLE'
                        if err_code == 'PRE_DISPATCH_UNAVAILABLE'
                        else 'DISPATCH_DEFINITELY_NOT_SENT'
                    )
                    rf = await self._refunds.auto_refund(
                        dispatching['id'],
                        reason_code=reason_code,
                        reason_detail=err_text[:200],
                    )
                    return {'ok': False, 'refunded': rf.get('ok', False), 'error': err_text}
                # Missing error_code, 'AMBIGUOUS', or any unstructured error -> NEVER blind-refund!
                # If the driver explicitly returned 'AMBIGUOUS', it already attempted cloud/hardware
                # dispense: persist driver_accepted_at so a subsequent driver restart returning
                # `not_found` escalates to MANUAL_REVIEW instead of blind-refunding.
                return await self._mark_needs_reconciliation(
                    dispatching, err_text, provider, mark_driver_accepted=(err_code == 'AMBIGUOUS'),
                )

            self._busy_retry_not_before.pop(dispatching['id'], None)
            action_id = str(res.get('action_id') or '').strip()
            if action_id:
                fulfilling = await asyncio.to_thread(
                    self._store.transition_order,
                    dispatching['id'],
                    expected_version=dispatching['version'],
                    to_status='FULFILLING',
                    expected_from={'DISPATCHING'},
                    updates={'acp_action_id': action_id, 'driver_accepted_at': time.time()},
                    actor='dispatcher',
                    event_type='FULFILLMENT_ACCEPTED',
                    detail={'action_id': action_id},
                )
                if fulfilling is None:
                    return {'ok': False, 'skipped': 'cas_conflict', 'order': dispatching}
                await publish_order_update(fulfilling, provider)
                return {'ok': True, 'status': 'FULFILLING', 'action_id': action_id, 'order': fulfilling}

            # Synchronous fulfillment (driver completed immediately without ACP action_id)
            if res.get('status') in ('completed', 'ok', 'succeeded') or res.get('state') in ('completed', 'ok'):
                outcomes = res.get('item_outcomes') or [
                    {'item_key': it['item_key'], 'status': 'succeeded'}
                    for it in (dispatching.get('items') or [])
                ]
                return await self.apply_fulfillment_outcomes(dispatching, outcomes, provider)

            # Non-error driver response without action_id: the RPC was demonstrably received and
            # not rejected by the driver, so record driver_accepted_at to forbid blind-refunding
            # if the driver later restarts and loses in-memory order state (`not_found`).
            return await self._mark_needs_reconciliation(
                dispatching,
                f'unexpected driver response without action_id: {str(res)[:200]}',
                provider,
                mark_driver_accepted=True,
            )

    async def _mark_needs_reconciliation(
        self,
        order: dict[str, Any],
        reason: str,
        provider: dict[str, Any] | None,
        *,
        mark_driver_accepted: bool = False,
    ) -> dict[str, Any]:
        updates: dict[str, Any] | None = None
        if mark_driver_accepted and not order.get('driver_accepted_at'):
            updates = {'driver_accepted_at': time.time()}
        updated = await asyncio.to_thread(
            self._store.transition_order,
            order['id'],
            expected_version=order['version'],
            to_status='NEEDS_RECONCILIATION',
            expected_from={'DISPATCHING', 'FULFILLING', 'NEEDS_RECONCILIATION'},
            updates=updates,
            actor='dispatcher',
            event_type='DISPATCH_AMBIGUOUS',
            detail={'reason': reason[:300], 'driver_accepted': bool(mark_driver_accepted or order.get('driver_accepted_at'))},
        )
        final_order = updated or order
        await publish_order_update(final_order, provider)
        return {'ok': False, 'needs_reconciliation': True, 'reason': reason, 'order': final_order}

    async def apply_fulfillment_outcomes(
        self,
        order: dict[str, Any],
        item_outcomes: list[dict[str, Any]],
        provider: dict[str, Any] | None,
    ) -> dict[str, Any]:
        await asyncio.to_thread(self._store.update_item_outcomes, order['id'], item_outcomes)
        fresh = await asyncio.to_thread(self._store.get_order, order['id']) or order

        failed_keys = [
            it['item_key'] for it in (fresh.get('items') or []) if it.get('fulfill_status') == 'FAILED'
        ]
        succeeded_keys = [
            it['item_key'] for it in (fresh.get('items') or []) if it.get('fulfill_status') == 'SUCCEEDED'
        ]

        if not failed_keys and len(succeeded_keys) == len(fresh.get('items') or []):
            fulfilled = await asyncio.to_thread(
                self._store.transition_order,
                fresh['id'],
                expected_version=fresh['version'],
                to_status='FULFILLED',
                expected_from={'DISPATCHING', 'FULFILLING', 'NEEDS_RECONCILIATION'},
                updates={'driver_accepted_at': fresh.get('driver_accepted_at') or time.time()},
                actor='dispatcher',
                event_type='ORDER_FULFILLED',
                detail={'succeeded_items': succeeded_keys},
            ) or fresh
            await publish_order_update(fulfilled, provider)
            await publish_order_closed(fulfilled['id'], 'FULFILLED')
            await self._notify_external_oms(fulfilled, 'FULFILLED', item_outcomes)
            await self.kick_next_queued(fulfilled['mcp_id'], fulfilled['tool_name'])
            return {'ok': True, 'status': 'FULFILLED', 'order': fulfilled}

        if failed_keys:
            from commerce.gate import get_payable_spec_for_tool
            spec = await asyncio.to_thread(get_payable_spec_for_tool, fresh['mcp_id'], fresh['tool_name']) or {}
            fs_action = str(spec.get('fulfill_status_action') or 'fulfill_status')
            try:
                rf = await self._refunds.auto_refund(
                    fresh['id'],
                    reason_code='DRIVER_CONFIRMED_ITEM_FAIL',
                    reason_detail=f'Failed items: {", ".join(failed_keys)}',
                    item_keys=failed_keys,
                    fulfill_status_action=fs_action,
                )
            except Exception as exc:
                return await self._mark_needs_reconciliation(
                    fresh, f'auto_refund failed for {failed_keys}: {type(exc).__name__}: {exc}', provider,
                )
            await self._notify_external_oms(fresh, 'PARTIAL_FAILED' if succeeded_keys else 'FAILED', item_outcomes)
            await self.kick_next_queued(fresh['mcp_id'], fresh['tool_name'])
            return {'ok': rf.get('ok', False), 'failed_items': failed_keys, 'refund_result': rf}

        # Partial/missing outcome details -> do not blind-refund
        return await self._mark_needs_reconciliation(
            fresh, 'incomplete item_outcomes in completion payload', provider,
        )

    async def on_acp_complete(self, action_id: str, status: str, result: dict[str, Any]) -> bool:
        """Called by /api/acp/complete when a driver reports async completion.

        Returns True if this action_id belonged to a commerce order.
        """
        initial = await asyncio.to_thread(self._store.get_order_by_acp_action_id, action_id)
        if initial is None:
            return False

        async with self._store.order_lock(initial['id']):
            order = await asyncio.to_thread(self._store.get_order, initial['id'])
            if order is None or order['status'] not in ('FULFILLING', 'DISPATCHING', 'NEEDS_RECONCILIATION'):
                return True

            res = result if isinstance(result, dict) else {}
            expected_nonce = str(order.get('fulfill_nonce') or '')
            supplied_nonce = str(res.get('fulfill_nonce') or '')
            if not expected_nonce or supplied_nonce != expected_nonce:
                await asyncio.to_thread(
                    self._store.append_audit,
                    order['id'],
                    'ACP_NONCE_MISMATCH',
                    actor='security',
                    detail={'action_id': action_id, 'nonce_present': bool(supplied_nonce), 'expected_present': bool(expected_nonce)},
                )
                return True

            provider = await asyncio.to_thread(self._providers.get_provider, order['provider_id'])
            raw_outcomes = res.get('item_outcomes')
            if isinstance(raw_outcomes, list) and raw_outcomes:
                await self.apply_fulfillment_outcomes(order, raw_outcomes, provider)
                return True

            if str(status).lower() in ('completed', 'succeeded', 'ok'):
                all_ok = [{'item_key': it['item_key'], 'status': 'succeeded'} for it in (order.get('items') or [])]
                await self.apply_fulfillment_outcomes(order, all_ok, provider)
                return True

            # Driver reported error without granular item_outcomes -> reconcile via fulfill_status before any refund.
            await self._mark_needs_reconciliation(
                order, f'ACP status={status} without item_outcomes: {res.get("error", "")}', provider,
            )
            return True

    async def _notify_external_oms(
        self, order: dict[str, Any], outcome_status: str, item_outcomes: list[dict[str, Any]]
    ) -> None:
        ext_id = order.get('external_order_id')
        if not ext_id:
            return
        try:
            from payment.adapters.external_oms import ExternalOmsAdapter
            adapter = await asyncio.to_thread(self._providers.get_adapter, order['provider_id'], require_enabled=False)
            if isinstance(adapter, ExternalOmsAdapter):
                await adapter.report_fulfillment(ext_id, {
                    'order_id': order['id'],
                    'external_order_id': ext_id,
                    'status': outcome_status,
                    'item_outcomes': item_outcomes,
                })
        except Exception as exc:
            sig = f'{type(exc).__name__}:{exc}'
            if self._last_oms_err.get(ext_id) != sig:
                self._last_oms_err[ext_id] = sig
                print(f'[commerce/dispatcher] external OMS report_fulfillment failed for {ext_id}: {exc}')

    async def kick_next_queued(self, mcp_id: str, tool_name: str) -> None:
        """Dispatch the true oldest PAID_QUEUED order for this device (FIFO by created_at ASC).

        Intentionally schedules via detached `schedule_dispatch()` task (never awaits `dispatch_order`
        inline) so callers holding `order_lock` cannot form an ABBA cycle with `dispatch_order`'s
        `device_lock -> order_lock` acquisition order.
        """
        oldest = await asyncio.to_thread(
            self._store.get_oldest_order_by_status,
            'PAID_QUEUED',
            mcp_id=mcp_id,
            tool_name=tool_name,
        )
        if not oldest:
            return
        self.schedule_dispatch(oldest['id'])


fulfillment_dispatcher = FulfillmentDispatcher()
