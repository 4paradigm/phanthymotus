"""Deterministic post-payment fulfillment dispatcher (bypasses LLM completely).

After verified payment, persists DISPATCHING with a fresh grant_jti + fulfill_nonce
BEFORE calling the driver, signs a single-use `_payment_grant`, serializes orders per
physical device via FIFO queue, and handles ACP completion callbacks cleanly.
"""

from __future__ import annotations

import asyncio
import secrets
import uuid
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
        self._device_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._active_tasks: set[asyncio.Task] = set()

    def bind(
        self,
        *,
        store: CommerceStore | None = None,
        providers: PaymentManager | None = None,
        issuer: GrantIssuer | None = None,
        refunds: RefundEngine | None = None,
        driver_caller: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        if store is not None:
            self._store = store
        if providers is not None:
            self._providers = providers
        if issuer is not None:
            self._issuer = issuer
        if refunds is not None:
            self._refunds = refunds
        if driver_caller is not None:
            self._driver_caller = driver_caller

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

    def schedule_dispatch(self, order_id: str) -> asyncio.Task:
        task = asyncio.create_task(self.dispatch_order(order_id), name=f'commerce-dispatch:{order_id}')
        self._active_tasks.add(task)
        task.add_done_callback(self._active_tasks.discard)
        return task

    async def dispatch_order(self, order_id: str) -> dict[str, Any]:
        """Dispatch a single PAID_QUEUED order to its physical driver with a signed grant."""
        order = await asyncio.to_thread(self._store.get_order, order_id)
        if order is None:
            return {'ok': False, 'error': 'order_not_found'}
        if order['status'] != 'PAID_QUEUED':
            return {'ok': False, 'skipped': f'status={order["status"]}'}

        async with self._lock_for(order['mcp_id'], order['tool_name']):
            order = await asyncio.to_thread(self._store.get_order, order_id)
            if order is None or order['status'] != 'PAID_QUEUED':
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

            grant_jti = order.get('grant_jti') or f'grt_{uuid.uuid4().hex}'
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

            try:
                res = await self._call_driver(dispatching['mcp_id'], dispatching['tool_name'], driver_args)
            except Exception as exc:
                # Transport failure / timeout: we CANNOT know whether the machine accepted the cup -> reconcile!
                return await self._mark_needs_reconciliation(dispatching, f'driver RPC exception: {exc}', provider)

            if not isinstance(res, dict):
                return await self._mark_needs_reconciliation(dispatching, 'non-dict driver response', provider)

            if res.get('error'):
                err_text = str(res['error'])
                # Transient pre-dispatch busy (e.g. robot arm parking for 2-5s right after previous cup):
                # re-queue safely without invoking hardware or prematurely refunding customer.
                if _is_transient_pre_dispatch_busy(err_text):
                    attempts = int(dispatching.get('reconcile_attempts') or 0) + 1
                    if attempts <= 10:
                        requeued = await asyncio.to_thread(
                            self._store.transition_order,
                            dispatching['id'],
                            expected_version=dispatching['version'],
                            to_status='PAID_QUEUED',
                            expected_from={'DISPATCHING'},
                            updates={'reconcile_attempts': attempts},
                            actor='dispatcher',
                            event_type='DISPATCH_REQUEUED_BUSY',
                            detail={'attempts': attempts, 'error': err_text[:200]},
                        )
                        return {'ok': True, 'requeued': True, 'attempts': attempts, 'order': requeued or dispatching}
                # Explicit pre-dispatch refusal (device offline, machine unavailable, missing materials, persistent busy)
                if _is_definite_pre_dispatch_refusal(err_text):
                    reason_code = (
                        'PRE_DISPATCH_UNAVAILABLE'
                        if any(k in err_text.lower() for k in ('offline', 'not registered', 'not ready', 'unavailable', 'busy', 'status='))
                        else 'DISPATCH_DEFINITELY_NOT_SENT'
                    )
                    rf = await self._refunds.auto_refund(
                        dispatching['id'],
                        reason_code=reason_code,
                        reason_detail=err_text[:200],
                    )
                    return {'ok': False, 'refunded': rf.get('ok', False), 'error': err_text}
                return await self._mark_needs_reconciliation(dispatching, err_text, provider)

            action_id = str(res.get('action_id') or '').strip()
            if action_id:
                fulfilling = await asyncio.to_thread(
                    self._store.transition_order,
                    dispatching['id'],
                    expected_version=dispatching['version'],
                    to_status='FULFILLING',
                    expected_from={'DISPATCHING'},
                    updates={'acp_action_id': action_id},
                    actor='dispatcher',
                    event_type='FULFILLMENT_ACCEPTED',
                    detail={'action_id': action_id},
                )
                if fulfilling is not None:
                    await publish_order_update(fulfilling, provider)
                return {'ok': True, 'status': 'FULFILLING', 'action_id': action_id, 'order': fulfilling or dispatching}

            # Synchronous fulfillment (driver completed immediately without ACP action_id)
            if res.get('status') in ('completed', 'ok', 'succeeded') or res.get('state') in ('completed', 'ok'):
                outcomes = res.get('item_outcomes') or [
                    {'item_key': it['item_key'], 'status': 'succeeded'}
                    for it in (dispatching.get('items') or [])
                ]
                return await self._apply_fulfillment_outcomes(dispatching, outcomes, provider)

            return await self._mark_needs_reconciliation(
                dispatching, f'unexpected driver response without action_id: {str(res)[:200]}', provider,
            )

    async def _mark_needs_reconciliation(
        self, order: dict[str, Any], reason: str, provider: dict[str, Any] | None
    ) -> dict[str, Any]:
        updated = await asyncio.to_thread(
            self._store.transition_order,
            order['id'],
            expected_version=order['version'],
            to_status='NEEDS_RECONCILIATION',
            actor='dispatcher',
            event_type='DISPATCH_AMBIGUOUS',
            detail={'reason': reason[:300]},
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
        return await self._apply_fulfillment_outcomes(order, item_outcomes, provider)

    async def _apply_fulfillment_outcomes(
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
            rf = await self._refunds.auto_refund(
                fresh['id'],
                reason_code='DRIVER_CONFIRMED_ITEM_FAIL',
                reason_detail=f'Failed items: {", ".join(failed_keys)}',
                item_keys=failed_keys,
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
        order = await asyncio.to_thread(self._store.get_order_by_acp_action_id, action_id)
        if order is None:
            return False
        if order['status'] not in ('FULFILLING', 'DISPATCHING', 'NEEDS_RECONCILIATION'):
            return True

        res = result if isinstance(result, dict) else {}
        expected_nonce = order.get('fulfill_nonce') or ''
        supplied_nonce = str(res.get('fulfill_nonce') or '')
        if expected_nonce and supplied_nonce != expected_nonce:
            await asyncio.to_thread(
                self._store.append_audit,
                order['id'],
                'ACP_NONCE_MISMATCH',
                actor='security',
                detail={'action_id': action_id, 'nonce_present': bool(supplied_nonce)},
            )
            return True

        provider = await asyncio.to_thread(self._providers.get_provider, order['provider_id'])
        raw_outcomes = res.get('item_outcomes')
        if isinstance(raw_outcomes, list) and raw_outcomes:
            await self._apply_fulfillment_outcomes(order, raw_outcomes, provider)
            return True

        if str(status).lower() in ('completed', 'succeeded', 'ok'):
            all_ok = [{'item_key': it['item_key'], 'status': 'succeeded'} for it in (order.get('items') or [])]
            await self._apply_fulfillment_outcomes(order, all_ok, provider)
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
            print(f'[commerce/dispatcher] external OMS report_fulfillment failed for {ext_id}: {exc}')

    async def kick_next_queued(self, mcp_id: str, tool_name: str) -> None:
        """Dispatch the oldest PAID_QUEUED order for this device (FIFO)."""
        queued = await asyncio.to_thread(
            self._store.list_orders,
            status='PAID_QUEUED',
            mcp_id=mcp_id,
            tool_name=tool_name,
            limit=20,
        )
        if not queued:
            return
        # list_orders returns DESC; pick oldest (FIFO)
        oldest = queued[-1]
        self.schedule_dispatch(oldest['id'])


def _is_transient_pre_dispatch_busy(err_text: str) -> bool:
    low = (err_text or '').lower()
    if any(k in low for k in ('timeout', 'timed out', 'connection reset', 'broken pipe', 'eof')):
        return False
    return 'status=423' in low or 'already has an active order' in low or 'already has an active brew' in low


def _is_definite_pre_dispatch_refusal(err_text: str) -> bool:
    low = (err_text or '').lower()
    # Timeout / broken pipe after sending is ambiguous (must reconcile, never blind refund).
    if any(k in low for k in ('timeout', 'timed out', 'connection reset', 'broken pipe', 'eof')):
        return False
    return any(k in low for k in (
        'offline', 'not registered', 'not ready', 'unavailable', 'busy',
        'cannot connect', 'connection refused', 'missing', 'invalid', 'status=406', 'status=410', 'status=415',
    ))


fulfillment_dispatcher = FulfillmentDispatcher()
