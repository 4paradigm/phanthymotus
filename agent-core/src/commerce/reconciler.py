"""Background reconciler: active payment polling, change-confirm TTL, order expiry, crash recovery."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable

from commerce.dispatcher import FulfillmentDispatcher, fulfillment_dispatcher
from commerce.display import publish_order_update, publish_payment_alert
from commerce.fsm import OrderEngine, order_engine
from commerce.refund import RefundEngine, refund_engine
from commerce.store import CommerceStore, RECONCILABLE_STATUSES, commerce_store
from payment.manager import PaymentManager, payment_manager

# Source states eligible for hardware fulfillment reconciliation transitions;
# prevents any stale reconciler call from dragging FULFILLED / REFUNDED orders backwards.
_RECONCILE_ALLOWED_FROM = frozenset({'DISPATCHING', 'FULFILLING', 'NEEDS_RECONCILIATION'})


class OrderReconciler:
    """Runs periodically in Agent Core lifespan to keep payment & fulfillment state consistent."""

    MAX_RECONCILE_ATTEMPTS = 5
    # PROVISIONAL / UNMEASURED on physical QarmBot ArmCafe (calibrate during real-machine run
    # before enabling ARMCAFE_PAYMENT_REQUIRED=1): conservative estimated ceiling (3x the 600s
    # default driver order_timeout_s) before escalating a stuck FULFILLING order to MANUAL_REVIEW.
    MAX_FULFILLING_WAIT_S = 1800.0
    # Window after CANCELLED/EXPIRED during which polling-only deployments re-check gateway
    # truth for stray late payments that settled seconds after close/expiry.
    LATE_PAYMENT_POLL_WINDOW_S = 900.0
    # PROVISIONAL / UNMEASURED on physical hardware: threshold after which an order stuck in
    # DISPATCHING (exceeding 30s dispatch RPC timeout + 15s headroom) is reconciled in-band
    # without waiting for an Agent Core restart.
    DISPATCHING_STALE_S = 45.0
    # Threshold after which a write-ahead CREATING order (crashed or timed out mid create_qr_order)
    # is promoted to CLOSING so recover_closing_order queries gateway truth and closes/refunds it.
    CREATING_STALE_S = 45.0

    def __init__(
        self,
        *,
        store: CommerceStore | None = None,
        providers: PaymentManager | None = None,
        engine: OrderEngine | None = None,
        dispatcher: FulfillmentDispatcher | None = None,
        refunds: RefundEngine | None = None,
        driver_caller: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        interval_s: float = 2.0,
        late_poll_min_interval_s: float = 15.0,
    ):
        self._store = store or commerce_store
        self._providers = providers or payment_manager
        self._engine = engine or order_engine
        self._dispatcher = dispatcher or fulfillment_dispatcher
        self._refunds = refunds or refund_engine
        self._driver_caller = driver_caller
        self._interval_s = max(0.5, float(interval_s))
        self._late_poll_min_interval_s = max(0.0, float(late_poll_min_interval_s))
        self._last_fulfill_poll: dict[str, float] = {}
        self._last_pay_poll: dict[str, float] = {}
        self._last_late_poll: dict[str, float] = {}
        self._last_err_by_key: dict[str, str] = {}
        self._last_policy_refresh: float = 0.0

    @staticmethod
    def _cap_dict(cache: dict[str, Any], limit: int = 512) -> None:
        """Evict oldest insertion-ordered entries when a per-order cache exceeds `limit`."""
        while len(cache) > limit:
            cache.pop(next(iter(cache)), None)

    def _log_err_once(self, key: str, msg: str) -> None:
        """Log state-transition errors once per key/message to prevent 2s tick log floods."""
        if self._last_err_by_key.get(key) != msg:
            self._last_err_by_key[key] = msg
            self._cap_dict(self._last_err_by_key)
            print(msg)

    def _clear_err(self, key: str) -> None:
        self._last_err_by_key.pop(key, None)

    async def _call_driver(self, mcp_id: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._driver_caller is not None:
            return await self._driver_caller(mcp_id, tool_name, args)
        import mcp_client
        # 20s read-only fulfill_status RPC timeout (paired with 30s dispatch RPC timeout and 45s DISPATCHING_STALE_S).
        return await mcp_client.call_tool_direct(mcp_id, tool_name, args, timeout_s=20.0)

    async def reconcile_order(self, order_id: str) -> dict[str, Any]:
        """Reconcile any stranded non-terminal order (CLOSING, LATE_PAID, REFUNDING, DISPATCHING, FULFILLING, NEEDS_RECONCILIATION)."""
        async with self._store.order_lock(order_id):
            return await self._reconcile_order_locked(order_id)

    async def _reconcile_order_locked(self, order_id: str) -> dict[str, Any]:
        order = await asyncio.to_thread(self._store.get_order, order_id)
        if order is None:
            return {'ok': False, 'error': 'order_not_found'}

        status = order['status']
        if status == 'CLOSING':
            return await self._engine.recover_closing_order(order_id)
        if status == 'LATE_PAID':
            return await self._refunds.auto_refund(
                order_id,
                reason_code='LATE_PAYMENT_AFTER_CLOSE',
                reason_detail='Manual/reconciler recovery for LATE_PAID order',
            )
        if status in ('REFUNDING', 'PARTIAL_REFUNDING'):
            results = []
            for rf in (order.get('refunds') or []):
                if rf.get('status') == 'PENDING':
                    results.append(await self._refunds.poll_pending_refund(order_id, rf['out_refund_no']))
            settled = await self._settle_stranded_refunding_order(order_id)
            return {'ok': True, 'resolved': settled or 'polled_refunds', 'results': results}
        if status not in ('NEEDS_RECONCILIATION', 'DISPATCHING', 'FULFILLING'):
            return {'ok': True, 'skipped': f'status={status}'}
        # Safety invariant: enforce DISPATCHING_STALE_S (45s = 30s dispatch RPC timeout + 15s headroom)
        # inside _reconcile_order_locked itself (not only in tick()) so manual POST /orders/{id}/reconcile
        # on a fresh in-flight DISPATCHING order can NEVER treat a pre-arrival `not_found` as auto-refundable.
        if status == 'DISPATCHING':
            age_s = time.time() - float(order.get('updated_at') or 0)
            if age_s < self.DISPATCHING_STALE_S:
                return {'ok': True, 'skipped': 'dispatching_in_flight', 'age_s': round(age_s, 1)}

        provider = await asyncio.to_thread(self._providers.get_provider, order['provider_id'])
        from commerce.gate import get_payable_spec_for_tool
        spec = await asyncio.to_thread(get_payable_spec_for_tool, order['mcp_id'], order['tool_name']) or {}
        fulfill_status_action = str(spec.get('fulfill_status_action') or 'fulfill_status')
        try:
            res = await self._call_driver(
                order['mcp_id'],
                order['tool_name'],
                {'action': fulfill_status_action, 'order_id': order['id']},
            )
        except Exception as exc:
            return await self._bump_reconcile_attempt(order, f'fulfill_status RPC error: {exc}', provider)

        if not isinstance(res, dict) or res.get('error'):
            return await self._bump_reconcile_attempt(order, f'fulfill_status error: {res}', provider)

        drv_status = str(res.get('status') or '').lower()
        outcomes = res.get('item_outcomes') or []

        if drv_status == 'not_found':
            # Safety invariant: ONLY auto-refund on `not_found` when Core has NEVER observed driver
            # acceptance (`driver_accepted_at` is NULL, `acp_action_id` is empty, and status is not
            # FULFILLING). Once a driver accepts or reports `running`, `driver_accepted_at` stays
            # persisted even across FULFILLING -> NEEDS_RECONCILIATION retries, so a later driver
            # restart/state loss returning `not_found` NEVER blind-refunds a dispensed order.
            if (
                status == 'FULFILLING'
                or bool(order.get('acp_action_id'))
                or bool(order.get('driver_accepted_at'))
                or bool(order.get('auto_fulfills_on_pay'))
            ):
                manual = await asyncio.to_thread(
                    self._store.transition_order,
                    order['id'],
                    expected_version=order['version'],
                    to_status='MANUAL_REVIEW',
                    expected_from=_RECONCILE_ALLOWED_FROM,
                    actor='reconciler',
                    event_type='FULFILLING_DRIVER_NOT_FOUND',
                    detail={
                        'acp_action_id': order.get('acp_action_id'),
                        'driver_accepted_at': order.get('driver_accepted_at'),
                        'driver_response': res,
                    },
                )
                await publish_payment_alert(
                    'critical',
                    f'订单 {order["id"]} 已被驱动受理（{status} / acp={order.get("acp_action_id") or "-"}）但驱动回报 not_found，已转人工复核（禁止盲退）',
                    {
                        'order_id': order['id'],
                        'acp_action_id': order.get('acp_action_id'),
                        'driver_accepted_at': order.get('driver_accepted_at'),
                    },
                )
                if manual:
                    await publish_order_update(manual, provider)
                return {'ok': False, 'escalated': 'MANUAL_REVIEW', 'reason': 'fulfilling_driver_not_found'}

            # Driver confirms an unaccepted DISPATCHING / NEEDS_RECONCILIATION order was never received -> safe auto-refund!
            rf = await self._refunds.auto_refund(
                order['id'],
                reason_code='DISPATCH_DEFINITELY_NOT_SENT',
                reason_detail='Driver fulfill_status confirmed not_found for unaccepted dispatch during reconciliation',
            )
            return {'ok': True, 'resolved': 'not_found_refunded', 'refund_result': rf}

        if drv_status == 'ambiguous':
            # Driver attempted hardware/cloud dispatch and crashed or errored without an order ID.
            # NEVER blind-refund and NEVER hang in FULFILLING — escalate straight to MANUAL_REVIEW.
            manual = await asyncio.to_thread(
                self._store.transition_order,
                order['id'],
                expected_version=order['version'],
                to_status='MANUAL_REVIEW',
                expected_from=_RECONCILE_ALLOWED_FROM,
                actor='reconciler',
                event_type='DRIVER_DISPATCH_AMBIGUOUS',
                detail={'driver_response': res},
            )
            await publish_payment_alert(
                'critical',
                f'订单 {order["id"]} 驱动报告下单结果不明（ambiguous），已转人工复核（禁止盲退）',
                {'order_id': order['id']},
            )
            if manual:
                await publish_order_update(manual, provider)
            return {'ok': False, 'escalated': 'MANUAL_REVIEW', 'reason': 'driver_dispatch_ambiguous'}

        if drv_status == 'running':
            now = time.time()
            self._last_fulfill_poll[order['id']] = now
            accepted_anchor = float(order.get('driver_accepted_at') or order.get('updated_at') or now)
            if status == 'FULFILLING' and (now - accepted_anchor) >= self.MAX_FULFILLING_WAIT_S:
                return await self._bump_reconcile_attempt(
                    order,
                    f'fulfill_status still running past {int(self.MAX_FULFILLING_WAIT_S)}s safety ceiling',
                    provider,
                )
            action_id = str(res.get('action_id') or order.get('acp_action_id') or '')
            has_accepted = bool(order.get('driver_accepted_at'))
            if status == 'FULFILLING' and has_accepted and (not action_id or action_id == order.get('acp_action_id')):
                # Already legitimately brewing with persisted driver_accepted_at; avoid audit spam.
                return {'ok': True, 'resolved': 'running', 'order': order}
            upd_fields: dict[str, Any] = {'driver_accepted_at': order.get('driver_accepted_at') or now}
            if action_id:
                upd_fields['acp_action_id'] = action_id
            updated = await asyncio.to_thread(
                self._store.transition_order,
                order['id'],
                expected_version=order['version'],
                to_status='FULFILLING',
                expected_from=_RECONCILE_ALLOWED_FROM,
                updates=upd_fields,
                actor='reconciler',
                event_type='RECONCILED_RUNNING',
                detail={'action_id': action_id},
            )
            if updated:
                await publish_order_update(updated, provider)
            return {'ok': True, 'resolved': 'running', 'order': updated or order}

        if drv_status == 'completed':
            self._last_fulfill_poll.pop(order['id'], None)
            if not outcomes:
                outcomes = [{'item_key': it['item_key'], 'status': 'succeeded'} for it in (order.get('items') or [])]
            applied = await self._dispatcher.apply_fulfillment_outcomes(order, outcomes, provider)
            return {'ok': applied.get('ok', True), 'resolved': 'completed', 'order': applied.get('order') or order}

        if drv_status in ('partial_failed', 'failed'):
            self._last_fulfill_poll.pop(order['id'], None)
            if outcomes:
                applied = await self._dispatcher.apply_fulfillment_outcomes(order, outcomes, provider)
                return {'ok': True, 'resolved': drv_status, 'refund_result': applied.get('refund_result')}

        return await self._bump_reconcile_attempt(order, f'unresolved fulfill_status={drv_status}', provider)

    async def _settle_stranded_refunding_order(self, order_id: str) -> str | None:
        """Recover a REFUNDING/PARTIAL_REFUNDING order whose primary refund rows already settled
        (e.g. process crashed or CAS lost right between finalize_refund and transition_order)."""
        for _attempt in range(2):
            fresh = await asyncio.to_thread(self._store.get_order, order_id)
            if fresh is None or fresh['status'] not in ('REFUNDING', 'PARTIAL_REFUNDING'):
                return None
            primary_refunds = [
                r for r in (fresh.get('refunds') or [])
                if r.get('reason_code') != 'DUPLICATE_PAYMENT'
            ]
            if any(r.get('status') == 'PENDING' for r in primary_refunds):
                return None

            provider = await asyncio.to_thread(self._providers.get_provider, fresh['provider_id'])
            paid_fen = int(fresh.get('paid_fen') or 0)
            refunded_fen = int(fresh.get('refunded_fen') or 0)

            if any(r.get('status') == 'NEEDS_MANUAL' for r in primary_refunds):
                target = 'REFUND_MANUAL'
                ev_type = 'REFUNDING_RECOVERED_MANUAL'
            elif any(r.get('status') == 'REPORTED' for r in primary_refunds):
                target = 'MANUAL_REVIEW'
                ev_type = 'REFUNDING_RECOVERED_REPORTED'
            elif paid_fen > 0 and refunded_fen >= paid_fen:
                target = 'REFUNDED'
                ev_type = 'REFUNDING_RECOVERED_SUCCEEDED'
            elif refunded_fen > 0:
                target = 'PARTIAL_REFUNDED'
                ev_type = 'REFUNDING_RECOVERED_PARTIAL'
            else:
                target = 'MANUAL_REVIEW'
                ev_type = 'REFUNDING_RECOVERED_ORPHANED'
                await publish_payment_alert(
                    'critical',
                    f'订单 {order_id} 滞留在 {fresh["status"]} 且无在途退款，已转人工复核',
                    {'order_id': order_id},
                )

            updated = await asyncio.to_thread(
                self._store.transition_order,
                fresh['id'],
                expected_version=fresh['version'],
                to_status=target,
                expected_from={'REFUNDING', 'PARTIAL_REFUNDING'},
                actor='reconciler',
                event_type=ev_type,
                detail={'refunded_fen': refunded_fen, 'paid_fen': paid_fen},
            )
            if updated:
                self._clear_err(f'settle_refund:{order_id}')
                await publish_order_update(updated, provider)
                return f'recovered_{target.lower()}'
        self._log_err_once(
            f'settle_refund:{order_id}',
            f'[commerce/reconciler] CAS conflict settling stranded REFUNDING order {order_id}; will retry next tick',
        )
        return None

    async def _bump_reconcile_attempt(
        self, order: dict[str, Any], reason: str, provider: dict[str, Any] | None
    ) -> dict[str, Any]:
        attempts = int(order.get('reconcile_attempts') or 0) + 1
        if attempts >= self.MAX_RECONCILE_ATTEMPTS:
            manual = await asyncio.to_thread(
                self._store.transition_order,
                order['id'],
                expected_version=order['version'],
                to_status='MANUAL_REVIEW',
                expected_from=_RECONCILE_ALLOWED_FROM,
                updates={'reconcile_attempts': attempts},
                actor='reconciler',
                event_type='RECONCILE_EXHAUSTED',
                detail={'attempts': attempts, 'reason': reason},
            )
            await publish_payment_alert(
                'critical',
                f'订单 {order["id"]} 多次对账仍无法确认制作状态，已转人工复核（禁止盲退）：{reason}',
                {'order_id': order['id']},
            )
            if manual:
                await publish_order_update(manual, provider)
            return {'ok': False, 'escalated': 'MANUAL_REVIEW', 'reason': reason}

        await asyncio.to_thread(
            self._store.transition_order,
            order['id'],
            expected_version=order['version'],
            to_status='NEEDS_RECONCILIATION',
            expected_from=_RECONCILE_ALLOWED_FROM,
            updates={'reconcile_attempts': attempts},
            actor='reconciler',
            event_type='RECONCILE_RETRY',
            detail={'attempts': attempts, 'reason': reason},
        )
        return {'ok': False, 'retrying': True, 'attempts': attempts, 'reason': reason}

    async def tick(self) -> None:
        """One reconciliation sweep (testable directly without sleeping)."""
        now = time.time()
        # Periodically refresh in-memory price_policy & canvas cashier-binding caches off the
        # event loop so cross-process / indirect DB updates propagate without blocking prompt presentation.
        if (now - self._last_policy_refresh) >= 10.0:
            self._last_policy_refresh = now
            from commerce.gate import warm_cashier_bindings_cache
            await asyncio.to_thread(self._store.warm_policy_cache)
            await asyncio.to_thread(warm_cashier_bindings_cache)

        # Poll all PENDING refunds across all orders (including duplicate-payment refunds attached
        # to already-FULFILLED orders which are excluded from list_active_orders).
        pending_refunds = await asyncio.to_thread(self._store.list_pending_refunds, 50)
        polled_refund_nos: set[str] = set()
        for rf in pending_refunds:
            rf_no = rf['out_refund_no']
            try:
                polled_refund_nos.add(rf_no)
                await self._refunds.poll_pending_refund(rf['order_id'], rf_no)
                self._clear_err(f'rf:{rf_no}')
            except Exception as exc:
                self._log_err_once(
                    f'rf:{rf_no}',
                    f'[commerce/reconciler] error polling pending refund {rf_no}: {type(exc).__name__}: {exc}',
                )

        # Query only automated in-flight states so accumulated MANUAL_REVIEW / REFUND_MANUAL
        # orders can never starve live AWAITING_PAYMENT / DISPATCHING / FULFILLING orders.
        active = await asyncio.to_thread(
            self._store.list_orders, statuses=sorted(RECONCILABLE_STATUSES), limit=200,
        )
        active_ids = {o['id'] for o in active}
        # Prune cached poll timestamps for orders that have left active states so memory stays bounded.
        for stale_id in [k for k in self._last_pay_poll if k not in active_ids]:
            self._last_pay_poll.pop(stale_id, None)
        for stale_id in [k for k in self._last_fulfill_poll if k not in active_ids]:
            self._last_fulfill_poll.pop(stale_id, None)
        self._cap_dict(self._last_pay_poll)
        self._cap_dict(self._last_fulfill_poll)
        for order in active:
            status = order['status']
            try:
                # 0. Recover stranded write-ahead CREATING orders that outlived create_qr_order RPC
                if status == 'CREATING':
                    if (now - float(order.get('updated_at') or 0)) >= self.CREATING_STALE_S:
                        moved = await asyncio.to_thread(
                            self._store.transition_order,
                            order['id'],
                            expected_version=order['version'],
                            to_status='CLOSING',
                            expected_from={'CREATING'},
                            actor='reconciler',
                            event_type='CREATING_ORDER_STALE',
                            detail={'age_s': round(now - float(order.get('updated_at') or 0), 1)},
                        )
                        if moved is not None:
                            await self._engine.recover_closing_order(order['id'])
                    continue

                # 1. Expire stale pending voice confirmation -> lift mask, restore AWAITING_PAYMENT
                if status == 'PENDING_CHANGE_CONFIRM':
                    pc = order.get('pending_change')
                    if pc and now >= float(pc['expires_at']):
                        await self._engine.abort_change(
                            order_id=order['id'],
                            confirm_token=pc['confirm_token'],
                            terminal_status='EXPIRED',
                        )
                        continue

                # 2. Poll payment status (honouring provider poll_interval_s) + handle TTL expiry
                if status in ('AWAITING_PAYMENT', 'PENDING_CHANGE_CONFIRM'):
                    attempt = order.get('active_attempt')
                    if attempt and attempt.get('status') == 'OPEN':
                        provider = await asyncio.to_thread(self._providers.get_provider, order['provider_id'])
                        poll_cadence = max(1.0, float(((provider or {}).get('risk_limits') or {}).get('poll_interval_s', 3) or 3))
                        if (now - self._last_pay_poll.get(order['id'], 0.0)) >= poll_cadence:
                            self._last_pay_poll[order['id']] = now
                            poll_res = await self._engine.handle_payment_hint(
                                provider_id=order['provider_id'],
                                out_trade_no=attempt['out_trade_no'],
                            )
                            if poll_res.get('paid'):
                                self._last_pay_poll.pop(order['id'], None)
                                self._clear_err(f'ord:{order["id"]}')
                                continue
                    if now >= float(order['expires_at']):
                        await self._engine.expire_order(order['id'])
                    self._clear_err(f'ord:{order["id"]}')
                    continue

                # 3. Recover stranded CLOSING orders & trigger refunds on LATE_PAID orders
                if status == 'CLOSING':
                    await self._engine.recover_closing_order(order['id'])
                    continue

                if status == 'LATE_PAID':
                    await self._refunds.auto_refund(
                        order['id'],
                        reason_code='LATE_PAYMENT_AFTER_CLOSE',
                        reason_detail='Reconciler recovery for LATE_PAID order',
                    )
                    continue

                # 4. Settle PENDING async refunds (and recover orders stranded in REFUNDING after crash/CAS loss)
                if status in ('REFUNDING', 'PARTIAL_REFUNDING'):
                    for rf in (order.get('refunds') or []):
                        if rf.get('status') == 'PENDING' and rf['out_refund_no'] not in polled_refund_nos:
                            await self._refunds.poll_pending_refund(order['id'], rf['out_refund_no'])
                    async with self._store.order_lock(order['id']):
                        await self._settle_stranded_refunding_order(order['id'])
                    continue

                # 5. Kick idle PAID_QUEUED orders
                if status == 'PAID_QUEUED':
                    self._dispatcher.schedule_dispatch(order['id'])
                    continue

                # 6. Reconcile ambiguous DISPATCHING / NEEDS_RECONCILIATION or long-running FULFILLING
                if status == 'DISPATCHING':
                    if (now - float(order.get('updated_at') or 0)) >= self.DISPATCHING_STALE_S:
                        await self.reconcile_order(order['id'])
                    continue

                if status == 'NEEDS_RECONCILIATION':
                    await self.reconcile_order(order['id'])
                    continue

                if status == 'FULFILLING':
                    last_chk = max(float(order.get('updated_at') or 0), self._last_fulfill_poll.get(order['id'], 0.0))
                    if (now - last_chk) >= 15.0:
                        await self.reconcile_order(order['id'])
                self._clear_err(f'ord:{order["id"]}')
            except Exception as exc:
                self._log_err_once(
                    f'ord:{order["id"]}',
                    f'[commerce/reconciler] error processing order {order["id"]}: {type(exc).__name__}: {exc}',
                )

        # 7. Polling-only late-payment recovery: re-query recently CANCELLED/EXPIRED orders
        # whose payment attempt is not yet PAID/REFUNDED so payments that settle right after
        # close/expiry are detected and auto-refunded even without a public webhook URL.
        recent_closed = await asyncio.to_thread(
            self._store.list_recent_closed_orders_for_late_poll,
            now - self.LATE_PAYMENT_POLL_WINDOW_S,
            30,
        )
        self._cap_dict(self._last_late_poll)
        for row in recent_closed:
            otn = row['out_trade_no']
            try:
                provider = await asyncio.to_thread(self._providers.get_provider, row['provider_id'])
                base_poll = max(1.0, float(((provider or {}).get('risk_limits') or {}).get('poll_interval_s', 3) or 3))
                cadence = max(self._late_poll_min_interval_s, base_poll * 3.0) if self._late_poll_min_interval_s > 0 else 0.0
                last_t = self._last_late_poll.get(otn, float(row.get('updated_at') or 0.0))
                if (now - last_t) < cadence:
                    continue
                self._last_late_poll[otn] = now
                self._cap_dict(self._last_late_poll)
                await self._engine.handle_payment_hint(
                    provider_id=row['provider_id'],
                    out_trade_no=otn,
                )
                self._clear_err(f'late:{otn}')
            except Exception as exc:
                self._log_err_once(
                    f'late:{otn}',
                    f'[commerce/reconciler] error late-polling {otn}: {type(exc).__name__}: {exc}',
                )

    async def startup_recovery(self) -> None:
        """On Agent Core restart, move stranded DISPATCHING orders to NEEDS_RECONCILIATION and kick queues.

        Intentional zero grace window: any DISPATCHING row surviving a Core process restart lost its
        in-flight RPC future and must query the driver's read-only fulfill_status immediately rather
        than wait for DISPATCHING_STALE_S.
        """
        stranded_creating = await asyncio.to_thread(self._store.list_orders, status='CREATING', limit=50)
        for order in stranded_creating:
            await asyncio.to_thread(
                self._store.transition_order,
                order['id'],
                expected_version=order['version'],
                to_status='CLOSING',
                expected_from={'CREATING'},
                actor='reconciler',
                event_type='STARTUP_RECOVERY_CREATING',
                detail={'note': 'Process restarted while CREATING (before QR confirmation)'},
            )
        stranded = await asyncio.to_thread(self._store.list_orders, status='DISPATCHING', limit=50)
        for order in stranded:
            await asyncio.to_thread(
                self._store.transition_order,
                order['id'],
                expected_version=order['version'],
                to_status='NEEDS_RECONCILIATION',
                expected_from={'DISPATCHING'},
                actor='reconciler',
                event_type='STARTUP_RECOVERY',
                detail={'note': 'Process restarted while DISPATCHING'},
            )
        await self.tick()

    async def run(self) -> None:
        await self.startup_recovery()
        while True:
            await asyncio.sleep(self._interval_s)
            try:
                await self.tick()
                self._clear_err('loop')
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._log_err_once(
                    'loop',
                    f'[commerce/reconciler] loop error: {type(exc).__name__}: {exc}',
                )


order_reconciler = OrderReconciler()
