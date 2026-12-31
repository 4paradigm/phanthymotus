"""Six-layer safe automatic refund engine and operator manual refund handler."""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from typing import Any, Callable, Awaitable

from commerce.display import publish_order_update, publish_payment_alert
from commerce.store import CommerceStore, commerce_store
from payment.adapter import DEFAULT_RISK_LIMITS
from payment.manager import PaymentManager, payment_manager


AUTO_REFUND_WHITELIST = frozenset({
    'LATE_PAYMENT_AFTER_CLOSE',
    'PRE_DISPATCH_UNAVAILABLE',
    'DRIVER_CONFIRMED_ITEM_FAIL',
    'DISPATCH_DEFINITELY_NOT_SENT',
})

# Source states eligible to enter automatic refund; terminal states (FULFILLED, REFUNDED,
# CANCELLED, EXPIRED, MANUAL_REVIEW, REFUND_MANUAL) can never be resurrected by auto_refund.
AUTO_REFUND_ALLOWED_FROM = frozenset({
    'LATE_PAID',
    'PAID_QUEUED',
    'DISPATCHING',
    'FULFILLING',
    'NEEDS_RECONCILIATION',
    'PARTIAL_REFUNDED',
    'REFUNDING',
    'PARTIAL_REFUNDING',
})

# Source states eligible for operator manual refund transitions (excludes unpaid/closed
# states and fully REFUNDED orders; duplicate-attempt refunds bypass primary transitions).
MANUAL_REFUND_ALLOWED_FROM = AUTO_REFUND_ALLOWED_FROM | frozenset({
    'FULFILLED',
    'MANUAL_REVIEW',
    'REFUND_MANUAL',
})


def compute_out_refund_no(order_id: str, item_keys: list[str], reason_code: str) -> str:
    """Deterministic idempotent refund number bound to order, item subset, and reason."""
    scope = ','.join(sorted(str(k) for k in item_keys)) + '|' + str(reason_code)
    digest = hashlib.sha256(scope.encode('utf-8')).hexdigest()[:10]
    tail = order_id[-12:] if len(order_id) >= 12 else order_id
    return f'rf_{tail}_{digest}'


class RefundError(ValueError):
    """Raised when a refund request violates safety or ledger invariants."""

    def __init__(self, message: str, *, code: str = 'refund_error'):
        super().__init__(message)
        self.code = code


class RefundEngine:
    """Enforces the 6-layer defense-in-depth refund safety architecture."""

    def __init__(
        self,
        store: CommerceStore | None = None,
        providers: PaymentManager | None = None,
        driver_caller: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    ):
        self._store = store or commerce_store
        self._providers = providers or payment_manager
        self._driver_caller = driver_caller

    def _lock_for(self, order_id: str):
        return self._store.order_lock(order_id)

    async def _call_driver(self, mcp_id: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._driver_caller is not None:
            return await self._driver_caller(mcp_id, tool_name, args)
        import mcp_client
        return await mcp_client.call_tool_direct(mcp_id, tool_name, args, timeout_s=20.0)

    async def _verify_driver_item_failures(
        self, order: dict[str, Any], failed_item_keys: list[str], fulfill_status_action: str = 'fulfill_status',
    ) -> tuple[bool, str]:
        """Layer 4: Secondary read-only fulfill_status verification before moving money."""
        try:
            resp = await self._call_driver(
                order['mcp_id'],
                order['tool_name'],
                {'action': fulfill_status_action, 'order_id': order['id']},
            )
        except Exception as exc:
            return False, f'fulfill_status query failed: {exc}'
        if not isinstance(resp, dict) or resp.get('error'):
            return False, f'fulfill_status returned error: {resp}'

        outcomes = resp.get('item_outcomes') or []
        if not isinstance(outcomes, list) or not outcomes:
            return False, 'fulfill_status returned no item_outcomes'

        status_by_key = {
            str(o.get('item_key') or ''): str(o.get('status') or '').lower()
            for o in outcomes if isinstance(o, dict)
        }
        unconfirmed = [k for k in failed_item_keys if status_by_key.get(k) != 'failed']
        if unconfirmed:
            return False, f'driver fulfill_status did not confirm failure for items: {unconfirmed}'
        return True, 'verified'

    async def _escalate_manual(
        self,
        order: dict[str, Any],
        reason: str,
        *,
        trip_breaker: bool = False,
        out_refund_no: str | None = None,
    ) -> dict[str, Any]:
        if out_refund_no:
            await asyncio.to_thread(
                self._store.finalize_refund, out_refund_no, status='NEEDS_MANUAL', detail=reason,
            )
        fresh = await asyncio.to_thread(self._store.get_order, order['id']) or order
        updated = None
        cand = fresh
        for _ in range(2):
            updated = await asyncio.to_thread(
                self._store.transition_order,
                cand['id'],
                expected_version=cand['version'],
                to_status='REFUND_MANUAL',
                expected_from=AUTO_REFUND_ALLOWED_FROM,
                actor='refund_engine',
                event_type='REFUND_ESCALATED_MANUAL',
                detail={'reason': reason, 'trip_breaker': trip_breaker},
            )
            if updated is not None:
                break
            reloaded = await asyncio.to_thread(self._store.get_order, cand['id'])
            if reloaded is None or reloaded['status'] not in AUTO_REFUND_ALLOWED_FROM:
                cand = reloaded or cand
                break
            cand = reloaded
        cas_conflict = updated is None
        if trip_breaker:
            await asyncio.to_thread(
                self._store.set_circuit_breaker,
                fresh['mcp_id'],
                fresh['tool_name'],
                paused=True,
                reason=reason,
                provider_id=fresh['provider_id'],
            )
            await publish_payment_alert(
                'critical',
                f'退款熔断已触发，已自动暂停 {fresh["tool_name"]} 接单：{reason}',
                {'order_id': fresh['id'], 'mcp_id': fresh['mcp_id'], 'tool_name': fresh['tool_name']},
            )
        elif cas_conflict:
            await asyncio.to_thread(
                self._store.append_audit,
                cand['id'],
                'ESCALATE_MANUAL_TRANSITION_CONFLICT',
                actor='refund_engine',
                detail={
                    'reason': reason,
                    'out_refund_no': out_refund_no,
                    'actual_status': cand['status'],
                },
            )
            await publish_payment_alert(
                'critical',
                f'订单 {cand["id"]} 自动退款转人工状态跃迁发生并发冲突（当前 {cand["status"]}，原原因：{reason}），请立即人工核对账本',
                {'order_id': cand['id'], 'out_refund_no': out_refund_no, 'actual_status': cand['status']},
            )
        else:
            await publish_payment_alert(
                'warning',
                f'订单 {fresh["id"]} 自动退款转人工处理：{reason}',
                {'order_id': fresh['id']},
            )
        provider = await asyncio.to_thread(self._providers.get_provider, fresh['provider_id'])
        final_order = updated or await asyncio.to_thread(self._store.get_order, fresh['id'])
        if final_order:
            await publish_order_update(final_order, provider)
        return {
            'ok': False,
            'escalated_manual': not cas_conflict,
            **({'transition_conflict': True} if cas_conflict else {}),
            'reason': reason,
            'order': final_order,
        }

    async def auto_refund(
        self,
        order_id: str,
        *,
        reason_code: str,
        reason_detail: str,
        item_keys: list[str] | None = None,
        fulfill_status_action: str = 'fulfill_status',
        out_trade_no: str | None = None,
    ) -> dict[str, Any]:
        """Execute a strictly verified automatic refund (never callable by LLM)."""
        # Layer 1: Whitelist reason gate
        if reason_code not in AUTO_REFUND_WHITELIST:
            raise RefundError(f'Reason "{reason_code}" is not in AUTO_REFUND_WHITELIST', code='reason_forbidden')

        async with self._lock_for(order_id):
            return await self._auto_refund_locked(
                order_id,
                reason_code=reason_code,
                reason_detail=reason_detail,
                item_keys=item_keys,
                fulfill_status_action=fulfill_status_action,
                out_trade_no_override=out_trade_no,
            )

    async def _auto_refund_locked(
        self,
        order_id: str,
        *,
        reason_code: str,
        reason_detail: str,
        item_keys: list[str] | None = None,
        fulfill_status_action: str = 'fulfill_status',
        out_trade_no_override: str | None = None,
    ) -> dict[str, Any]:
        order = await asyncio.to_thread(self._store.get_order, order_id)
        if order is None:
            raise RefundError(f'Order not found: {order_id}', code='not_found')

        # Layer 2: FULFILLED permanent lock + strict source-state allowlist
        if order['status'] == 'FULFILLED':
            raise RefundError('FULFILLED orders are permanently locked against automatic refund', code='fulfilled_locked')
        if order['status'] not in AUTO_REFUND_ALLOWED_FROM:
            raise RefundError(
                f'Order in state "{order["status"]}" is not eligible for automatic refund',
                code='invalid_state',
            )

        paid_fen = int(order.get('paid_fen') or 0)
        if paid_fen <= 0:
            raise RefundError('Order has no verified paid amount to refund', code='unpaid')

        all_items = order.get('items') or []
        if reason_code == 'LATE_PAYMENT_AFTER_CLOSE' and item_keys is None:
            # Always refund the full remaining unrefunded balance on LATE_PAYMENT_AFTER_CLOSE even
            # if a prior partial amount-only manual refund already marked item rows REFUNDED.
            remaining = paid_fen - int(order.get('refunded_fen') or 0)
            if remaining <= 0:
                return {'ok': True, 'already_refunded': True, 'order': order}
            target_items = [it for it in all_items if it.get('refund_status') == 'NONE']
            target_keys = [it['item_key'] for it in target_items]
            is_partial = False
            refund_fen = min(paid_fen, remaining)
        else:
            if item_keys is None:
                target_items = [it for it in all_items if it.get('refund_status') == 'NONE']
            else:
                key_set = set(item_keys)
                target_items = [it for it in all_items if it['item_key'] in key_set]

            if not target_items:
                return {'ok': True, 'already_refunded': True, 'order': order}

            target_keys = [it['item_key'] for it in target_items]
            is_partial = len(target_keys) < len(all_items)
            refund_fen = sum(int(it['allocated_paid_fen']) for it in target_items)
        if refund_fen <= 0:
            raise RefundError('Computed refund_fen must be > 0', code='invalid_refund_amount')

        # Layer 4: Secondary driver fulfill_status verification for DRIVER_CONFIRMED_ITEM_FAIL
        if reason_code == 'DRIVER_CONFIRMED_ITEM_FAIL':
            verified, vmsg = await self._verify_driver_item_failures(
                order, target_keys, fulfill_status_action=fulfill_status_action,
            )
            if not verified:
                return await self._escalate_manual(
                    order, f'二次核验未通过，拒绝盲退：{vmsg}', trip_breaker=False,
                )

        # Layer 5: Per-provider circuit breaker check
        provider = await asyncio.to_thread(self._providers.get_provider, order['provider_id'])
        limits = {**DEFAULT_RISK_LIMITS, **((provider or {}).get('risk_limits') or {})}
        if not limits.get('auto_refund_enabled', True):
            return await self._escalate_manual(
                order, '支付通道已关闭自动退款开关', trip_breaker=False,
            )
        if refund_fen > int(limits['max_single_auto_refund_fen']):
            return await self._escalate_manual(
                order,
                f'单笔退款 ¥{refund_fen / 100:.2f} 超过自动退款上限 ¥{int(limits["max_single_auto_refund_fen"]) / 100:.2f}',
                trip_breaker=True,
            )
        stats = await asyncio.to_thread(
            self._store.auto_refund_stats, order['provider_id'], int(limits['window_seconds']),
        )
        if stats['window_count'] >= int(limits['max_window_auto_refunds']):
            return await self._escalate_manual(
                order,
                f'滑动窗口 {int(limits["window_seconds"])}s 内自动退款已达上限 ({stats["window_count"]}/{limits["max_window_auto_refunds"]} 笔)',
                trip_breaker=True,
            )
        if stats['daily_fen'] + refund_fen > int(limits['max_daily_auto_refund_fen']):
            return await self._escalate_manual(
                order,
                f'24 小时自动退款总额将超上限 ¥{int(limits["max_daily_auto_refund_fen"]) / 100:.2f}',
                trip_breaker=True,
            )

        # Layer 3 + DB ledger reservation BEFORE transitioning order status so a failed
        # reservation (over-refund / duplicate item) never strands the order in REFUNDING.
        if out_trade_no_override:
            belongs = await asyncio.to_thread(
                self._store.attempt_belongs_to_order, order['id'], out_trade_no_override,
            )
            if not belongs:
                raise RefundError(
                    f'out_trade_no {out_trade_no_override!r} does not belong to order {order["id"]}',
                    code='invalid_attempt_for_order',
                )
        paid_attempt = next(
            (a for a in (order.get('attempts') or []) if a.get('status') == 'PAID'),
            None,
        )
        attempt = paid_attempt or order.get('active_attempt') or {}
        out_trade_no = (
            out_trade_no_override
            or attempt.get('out_trade_no')
            or order.get('external_order_id')
            or order['id']
        )
        out_refund_no = compute_out_refund_no(
            order['id'], target_keys or [f'rem_{refund_fen}'], reason_code,
        )

        try:
            created_new, rf_record = await asyncio.to_thread(
                self._store.reserve_refund,
                out_refund_no=out_refund_no,
                order_id=order['id'],
                out_trade_no=out_trade_no,
                provider_id=order['provider_id'],
                trigger_source='AUTO',
                reason_code=reason_code,
                reason_detail=reason_detail,
                item_keys=target_keys,
                refund_fen=refund_fen,
            )
        except (ValueError, PermissionError) as exc:
            raise RefundError(str(exc), code='refund_rejected') from exc

        if not created_new:
            if rf_record['status'] == 'SUCCEEDED':
                return {'ok': True, 'idempotent_replay': True, 'refund': rf_record, 'order': order}
            if rf_record['status'] == 'PENDING':
                return await self._poll_pending_refund_locked(order['id'], out_refund_no)

        # Transition order to REFUNDING / PARTIAL_REFUNDING only after refund row is safely reserved.
        # Abort before calling the gateway if CAS fails (e.g. concurrent ACP moved order to FULFILLED).
        in_progress_status = 'PARTIAL_REFUNDING' if is_partial else 'REFUNDING'
        if order['status'] != in_progress_status:
            transitioned = await asyncio.to_thread(
                self._store.transition_order,
                order['id'],
                expected_version=order['version'],
                to_status=in_progress_status,
                expected_from=AUTO_REFUND_ALLOWED_FROM,
                actor='refund_engine',
                event_type='AUTO_REFUND_STARTED',
                detail={'reason_code': reason_code, 'item_keys': target_keys, 'refund_fen': refund_fen},
            )
            if transitioned is None:
                fresh = await asyncio.to_thread(self._store.get_order, order['id'])
                if fresh is None or fresh['status'] != in_progress_status:
                    if created_new:
                        await asyncio.to_thread(
                            self._store.finalize_refund,
                            out_refund_no,
                            status='FAILED',
                            detail=f'Aborted before gateway call: order state CAS conflict (now={(fresh or {}).get("status")})',
                            actor='refund_engine',
                        )
                    return {
                        'ok': False,
                        'conflict': True,
                        'status': (fresh or {}).get('status', 'UNKNOWN'),
                        'order': fresh or order,
                    }
                order = fresh
            else:
                order = transitioned
                await publish_order_update(order, provider)

        # Execute refund at payment gateway
        try:
            adapter = await asyncio.to_thread(self._providers.get_adapter, order['provider_id'], require_enabled=False)
            gw_res = await adapter.refund(
                out_trade_no=out_trade_no,
                out_refund_no=out_refund_no,
                refund_fen=refund_fen,
                total_fen=paid_fen,
                reason=f'{reason_code}: {reason_detail}'[:120],
                metadata={'order_id': order['id'], 'item_keys': target_keys},
            )
        except Exception as exc:
            return await self._escalate_manual(
                order, f'支付网关退款调用异常: {exc}', trip_breaker=False, out_refund_no=out_refund_no,
            )

        if gw_res.status == 'SUCCEEDED':
            return await self._settle_refund_succeeded(order['id'], out_refund_no, gw_res, provider, actor='refund_engine')

        if gw_res.status == 'REPORTED':
            settled_rf = await asyncio.to_thread(
                self._store.finalize_refund,
                out_refund_no,
                status='REPORTED',
                provider_refund_id=gw_res.provider_refund_id,
                detail=gw_res.detail,
            )
            fresh = await asyncio.to_thread(self._store.get_order, order['id']) or order
            final_order = await asyncio.to_thread(
                self._store.transition_order,
                fresh['id'],
                expected_version=fresh['version'],
                to_status='MANUAL_REVIEW',
                expected_from=AUTO_REFUND_ALLOWED_FROM,
                actor='refund_engine',
                event_type='FAILURE_REPORTED_TO_EXTERNAL_OMS',
                detail={'out_refund_no': out_refund_no, 'detail': gw_res.detail},
            ) or fresh
            await publish_order_update(final_order, provider)
            return {'ok': True, 'reported': True, 'refund': settled_rf, 'order': final_order}

        if gw_res.status == 'PENDING':
            return {'ok': True, 'pending': True, 'refund': rf_record, 'order': order}

        return await self._escalate_manual(
            order,
            f'支付网关拒绝退款: {gw_res.detail or gw_res.status}',
            trip_breaker=False,
            out_refund_no=out_refund_no,
        )

    async def _settle_refund_succeeded(
        self, order_id: str, out_refund_no: str, gw_res: Any, provider: dict[str, Any] | None, *, actor: str
    ) -> dict[str, Any]:
        settled_rf = await asyncio.to_thread(
            self._store.finalize_refund,
            out_refund_no,
            status='SUCCEEDED',
            provider_refund_id=gw_res.provider_refund_id,
            detail=gw_res.detail,
        )
        fresh = await asyncio.to_thread(self._store.get_order, order_id)
        if fresh is None:
            return {'ok': True, 'refund': settled_rf}
        allowed_from = (
            AUTO_REFUND_ALLOWED_FROM | {'FULFILLED', 'MANUAL_REVIEW', 'REFUND_MANUAL'}
            if settled_rf.get('trigger_source') == 'MANUAL'
            else AUTO_REFUND_ALLOWED_FROM
        )
        done_status = 'PARTIAL_REFUNDED' if int(fresh['refunded_fen']) < int(fresh['paid_fen']) else 'REFUNDED'
        final_order = await asyncio.to_thread(
            self._store.transition_order,
            fresh['id'],
            expected_version=fresh['version'],
            to_status=done_status,
            expected_from=allowed_from,
            actor=actor,
            event_type='REFUND_SUCCEEDED',
            detail={'out_refund_no': out_refund_no, 'refund_fen': settled_rf['refund_fen']},
        ) or fresh
        await publish_order_update(final_order, provider)
        return {'ok': True, 'refund': settled_rf, 'order': final_order}

    async def poll_pending_refund(self, order_id: str, out_refund_no: str) -> dict[str, Any]:
        """Query gateway truth for a PENDING refund and settle or escalate."""
        async with self._lock_for(order_id):
            return await self._poll_pending_refund_locked(order_id, out_refund_no)

    async def _poll_pending_refund_locked(self, order_id: str, out_refund_no: str) -> dict[str, Any]:
        rf = await asyncio.to_thread(self._store.get_refund, out_refund_no)
        if rf is None or rf['order_id'] != order_id:
            return {'ok': False, 'error': 'refund_not_found'}
        if rf['status'] != 'PENDING':
            return {'ok': True, 'status': rf['status'], 'refund': rf}

        order = await asyncio.to_thread(self._store.get_order, order_id)
        if order is None:
            return {'ok': False, 'error': 'order_not_found'}

        adapter = await asyncio.to_thread(self._providers.get_adapter, rf['provider_id'], require_enabled=False)
        gw_res = await adapter.query_refund(out_trade_no=rf['out_trade_no'], out_refund_no=out_refund_no)
        provider = await asyncio.to_thread(self._providers.get_provider, rf['provider_id'])

        if gw_res.status == 'SUCCEEDED':
            if rf['reason_code'] == 'DUPLICATE_PAYMENT':
                settled_rf = await asyncio.to_thread(
                    self._store.finalize_refund,
                    out_refund_no,
                    status='SUCCEEDED',
                    provider_refund_id=gw_res.provider_refund_id,
                    detail=gw_res.detail,
                    actor='reconciler',
                )
                await asyncio.to_thread(
                    self._store.append_audit,
                    order_id,
                    'DUPLICATE_PAYMENT_REFUNDED',
                    actor='reconciler',
                    detail={'out_trade_no': rf['out_trade_no'], 'out_refund_no': out_refund_no},
                )
                return {'ok': True, 'duplicate_payment': True, 'status': 'SUCCEEDED', 'refund': settled_rf}
            return await self._settle_refund_succeeded(order_id, out_refund_no, gw_res, provider, actor='reconciler')
        if gw_res.status == 'FAILED':
            if rf['reason_code'] == 'DUPLICATE_PAYMENT':
                settled_rf = await asyncio.to_thread(
                    self._store.finalize_refund,
                    out_refund_no,
                    status='NEEDS_MANUAL',
                    provider_refund_id=gw_res.provider_refund_id,
                    detail=gw_res.detail or 'FAILED',
                    actor='reconciler',
                )
                await publish_payment_alert(
                    'critical',
                    f'订单 {order_id} 重复支付 {rf["out_trade_no"]} 异步退款失败，请人工处理：{gw_res.detail or "FAILED"}',
                    {'order_id': order_id, 'out_trade_no': rf['out_trade_no'], 'out_refund_no': out_refund_no},
                )
                return {'ok': False, 'duplicate_payment': True, 'escalated_manual': True, 'refund': settled_rf}
            return await self._escalate_manual(
                order,
                f'退款通道查询返回失败：{gw_res.detail or "FAILED"}',
                trip_breaker=False,
                out_refund_no=out_refund_no,
            )
        return {'ok': True, 'pending': True, 'status': gw_res.status, 'refund': rf}

    async def manual_refund(
        self,
        order_id: str,
        *,
        reason: str,
        item_keys: list[str] | None = None,
        amount_fen: int | None = None,
        operator_note: str = '',
        out_refund_no: str | None = None,
    ) -> dict[str, Any]:
        """Operator-initiated refund (API must enforce require_browser / ACCESS_TOKEN)."""
        clean_reason = str(reason or '').strip()
        if not clean_reason:
            raise RefundError('Manual refund requires a non-empty reason', code='reason_required')

        async with self._lock_for(order_id):
            return await self._manual_refund_locked(
                order_id,
                clean_reason=clean_reason,
                item_keys=item_keys,
                amount_fen=amount_fen,
                operator_note=operator_note,
                explicit_out_refund_no=out_refund_no,
            )

    async def _manual_refund_locked(
        self,
        order_id: str,
        *,
        clean_reason: str,
        item_keys: list[str] | None = None,
        amount_fen: int | None = None,
        operator_note: str = '',
        explicit_out_refund_no: str | None = None,
    ) -> dict[str, Any]:
        order = await asyncio.to_thread(self._store.get_order, order_id)
        if order is None:
            raise RefundError(f'Order not found: {order_id}', code='not_found')

        paid_fen = int(order.get('paid_fen') or 0)
        already_refunded = int(order.get('refunded_fen') or 0)
        remaining_fen = paid_fen - already_refunded

        # Match an existing NEEDS_MANUAL refund row ONLY when explicitly targeted (via out_refund_no
        # or exact item_keys/amount_fen match) OR when it is the sole unambiguous refund covering
        # 100% of remaining refundable balance — NEVER silently redirect an unqualified refund request
        # onto a partial or DUPLICATE_PAYMENT NEEDS_MANUAL row when other balance remains.
        all_refunds = order.get('refunds') or []
        manual_rows = [r for r in all_refunds if r['status'] == 'NEEDS_MANUAL']
        attempt = order.get('active_attempt') or {}
        out_trade_no = attempt.get('out_trade_no') or order.get('external_order_id') or order['id']
        gateway_total_fen = paid_fen
        is_dup_manual = False

        selected_manual: dict[str, Any] | None = None
        clean_explicit_rf = str(explicit_out_refund_no or '').strip()
        if clean_explicit_rf:
            selected_manual = next((r for r in manual_rows if r['out_refund_no'] == clean_explicit_rf), None)
            if selected_manual is None:
                raise RefundError(
                    f'未找到状态为 NEEDS_MANUAL 的退款单：{clean_explicit_rf}',
                    code='refund_not_found',
                )
        elif item_keys is not None:
            selected_manual = next(
                (
                    r for r in manual_rows
                    if r.get('reason_code') != 'DUPLICATE_PAYMENT'
                    and set(item_keys) == set(r.get('item_keys') or [])
                    and (amount_fen is None or int(amount_fen) == int(r['refund_fen']))
                ),
                None,
            )
        elif amount_fen is None and manual_rows:
            if len(manual_rows) == 1:
                sole = manual_rows[0]
                is_sole_dup = sole.get('reason_code') == 'DUPLICATE_PAYMENT'
                if (not is_sole_dup and int(sole['refund_fen']) == remaining_fen) or (is_sole_dup and remaining_fen <= 0):
                    selected_manual = sole
                else:
                    raise RefundError(
                        f'订单存在待人工重试的退款单（{sole["out_refund_no"]}）且仍有其他可退余额；'
                        '请显式指定 out_refund_no 重试该笔退款，或指定 item_keys / amount_fen 发起新退款。',
                        code='ambiguous_manual_refund',
                    )
            else:
                ids = ', '.join(r['out_refund_no'] for r in manual_rows)
                raise RefundError(
                    f'订单存在多笔待人工重试的退款单（{ids}），请显式指定 out_refund_no，或指定 item_keys / amount_fen。',
                    code='ambiguous_manual_refund',
                )

        if selected_manual is not None:
            is_dup_manual = selected_manual.get('reason_code') == 'DUPLICATE_PAYMENT'
            if not is_dup_manual and order['status'] not in MANUAL_REFUND_ALLOWED_FROM:
                raise RefundError(
                    f'订单当前状态（{order["status"]}）不允许发起人工退款。',
                    code='invalid_state',
                )
            if not is_dup_manual and remaining_fen <= 0:
                raise RefundError('Order has no remaining refundable balance', code='nothing_to_refund')
            out_refund_no = selected_manual['out_refund_no']
            refund_fen = int(selected_manual['refund_fen'])
            target_keys = list(selected_manual.get('item_keys') or [])
            # Always bind gateway refund to THIS refund row's own out_trade_no and attempt total.
            out_trade_no = selected_manual.get('out_trade_no') or out_trade_no
            if is_dup_manual:
                matched_att = next(
                    (a for a in (order.get('attempts') or []) if a.get('out_trade_no') == out_trade_no),
                    None,
                )
                gateway_total_fen = int((matched_att or {}).get('amount_fen') or refund_fen)
        else:
            if order['status'] not in MANUAL_REFUND_ALLOWED_FROM:
                raise RefundError(
                    f'订单当前状态（{order["status"]}）不允许发起人工退款。',
                    code='invalid_state',
                )
            if remaining_fen <= 0:
                raise RefundError('Order has no remaining refundable balance', code='nothing_to_refund')
            # Exclude balances already reserved by PENDING / NEEDS_MANUAL / REPORTED primary refunds
            # so opening a new distinct out_refund_no can never exceed paid_fen.
            reserved_fen = sum(
                int(r.get('refund_fen') or 0)
                for r in all_refunds
                if r.get('reason_code') != 'DUPLICATE_PAYMENT'
                and r.get('status') in ('PENDING', 'NEEDS_MANUAL', 'REPORTED')
            )
            available_fen = max(0, remaining_fen - reserved_fen)
            if available_fen <= 0:
                raise RefundError(
                    'Order refundable balance is already reserved by pending or manual-review refunds '
                    '(omit amount_fen/item_keys to retry the existing NEEDS_MANUAL refund)',
                    code='nothing_to_refund',
                )
            all_items = order.get('items') or []
            if item_keys:
                key_set = set(item_keys)
                matched = [it for it in all_items if it['item_key'] in key_set]
                if not matched:
                    raise RefundError('No matching order items found for item_keys', code='invalid_items')
                already_done = [it['item_key'] for it in matched if it.get('refund_status') != 'NONE']
                if already_done:
                    raise RefundError(
                        f'Order item(s) already refunding or refunded: {", ".join(already_done)}',
                        code='item_already_refunded',
                    )
                target_items = matched
                target_keys = [it['item_key'] for it in target_items]
                refund_fen = int(amount_fen) if amount_fen is not None else sum(
                    int(it['allocated_paid_fen']) for it in target_items
                )
            else:
                target_items = [it for it in all_items if it.get('refund_status') == 'NONE']
                refund_fen = int(amount_fen) if amount_fen is not None else available_fen
                # Only mark all remaining items REFUNDED when refunding the full available balance;
                # a partial amount-only manual refund leaves item refund_status untouched so the
                # remaining balance stays cleanly refundable without item-level conflicts.
                target_keys = [it['item_key'] for it in target_items] if refund_fen == available_fen else []

            if refund_fen <= 0 or refund_fen > available_fen:
                raise RefundError(
                    f'Invalid refund amount {refund_fen} fen (available refundable: {available_fen} fen)',
                    code='invalid_refund_amount',
                )
            out_refund_no = compute_out_refund_no(
                order['id'],
                target_keys or [f'amt_{refund_fen}_{uuid.uuid4().hex[:8]}'],
                'MANUAL_OPS',
            )
            try:
                created_new, rf_rec = await asyncio.to_thread(
                    self._store.reserve_refund,
                    out_refund_no=out_refund_no,
                    order_id=order['id'],
                    out_trade_no=out_trade_no,
                    provider_id=order['provider_id'],
                    trigger_source='MANUAL',
                    reason_code='MANUAL_OPS',
                    reason_detail=clean_reason,
                    item_keys=target_keys,
                    refund_fen=refund_fen,
                    operator_note=operator_note or clean_reason,
                )
            except (ValueError, PermissionError) as exc:
                raise RefundError(str(exc), code='refund_rejected') from exc
            if not created_new:
                if rf_rec['status'] == 'SUCCEEDED':
                    return {'ok': True, 'idempotent_replay': True, 'refund': rf_rec, 'order': order}
                if rf_rec['status'] == 'PENDING':
                    return await self._poll_pending_refund_locked(order['id'], out_refund_no)

        adapter = await asyncio.to_thread(self._providers.get_adapter, order['provider_id'], require_enabled=False)
        provider = await asyncio.to_thread(self._providers.get_provider, order['provider_id'])
        try:
            gw_res = await adapter.refund(
                out_trade_no=out_trade_no,
                out_refund_no=out_refund_no,
                refund_fen=refund_fen,
                total_fen=gateway_total_fen,
                reason=f'MANUAL: {clean_reason}'[:120],
                metadata={
                    'order_id': order['id'],
                    'item_keys': target_keys,
                    'operator_note': operator_note,
                    'trigger_source': 'MANUAL',
                },
            )
        except Exception as exc:
            # Gateway may have accepted the request before timing out / raising; keep the reserved row
            # in PENDING so OrderReconciler actively queries gateway truth instead of returning an opaque 500.
            await asyncio.to_thread(
                self._store.finalize_refund,
                out_refund_no,
                status='PENDING',
                detail=f'Manual refund gateway exception (queued for reconciler query): {exc}',
                actor='operator',
            )
            raise RefundError(
                f'支付网关退款调用异常，已转入后台对账轮询确认结果（退款单号 {out_refund_no}）：{exc}',
                code='gateway_error',
            ) from exc
        async def _transition_manual_order(
            current: dict[str, Any],
            *,
            to_status: str,
            event_type: str,
            detail: dict[str, Any],
        ) -> tuple[dict[str, Any], bool]:
            """Transition order after gateway manual refund without silently swallowing a lost CAS."""
            cand = current
            for _ in range(2):
                moved = await asyncio.to_thread(
                    self._store.transition_order,
                    cand['id'],
                    expected_version=cand['version'],
                    to_status=to_status,
                    expected_from=MANUAL_REFUND_ALLOWED_FROM,
                    actor='operator',
                    event_type=event_type,
                    detail=detail,
                )
                if moved is not None:
                    return moved, False
                reloaded = await asyncio.to_thread(self._store.get_order, cand['id'])
                if reloaded is None or reloaded['status'] not in MANUAL_REFUND_ALLOWED_FROM:
                    cand = reloaded or cand
                    break
                cand = reloaded
            await asyncio.to_thread(
                self._store.append_audit,
                cand['id'],
                'MANUAL_REFUND_TRANSITION_CONFLICT',
                actor='operator',
                detail={'intended_status': to_status, 'actual_status': cand['status'], **detail},
            )
            await publish_payment_alert(
                'critical',
                f'订单 {cand["id"]} 人工退款已提交网关（{out_refund_no}），但主订单状态跃迁至 {to_status} 发生并发冲突（当前 {cand["status"]}），请核对账本',
                {'order_id': cand['id'], 'out_refund_no': out_refund_no, 'actual_status': cand['status']},
            )
            return cand, True

        if gw_res.status == 'SUCCEEDED':
            rf = await asyncio.to_thread(
                self._store.finalize_refund,
                out_refund_no,
                status='SUCCEEDED',
                provider_refund_id=gw_res.provider_refund_id,
                detail=gw_res.detail,
                actor='operator',
            )
            fresh = await asyncio.to_thread(self._store.get_order, order['id']) or order
            if is_dup_manual:
                await asyncio.to_thread(
                    self._store.append_audit,
                    order['id'],
                    'DUPLICATE_PAYMENT_REFUNDED',
                    actor='operator',
                    detail={'out_trade_no': out_trade_no, 'out_refund_no': out_refund_no, 'reason': clean_reason},
                )
                return {'ok': True, 'duplicate_payment': True, 'refund': rf, 'order': fresh}
            done_status = 'PARTIAL_REFUNDED' if int(fresh['refunded_fen']) < int(fresh['paid_fen']) else 'REFUNDED'
            final_order, cas_conflict = await _transition_manual_order(
                fresh,
                to_status=done_status,
                event_type='MANUAL_REFUND_SUCCEEDED',
                detail={'out_refund_no': out_refund_no, 'refund_fen': refund_fen, 'reason': clean_reason},
            )
            await publish_order_update(final_order, provider)
            return {
                'ok': not cas_conflict,
                **({'transition_conflict': True} if cas_conflict else {}),
                'refund': rf,
                'order': final_order,
            }

        if gw_res.status == 'REPORTED':
            rf = await asyncio.to_thread(
                self._store.finalize_refund,
                out_refund_no,
                status='REPORTED',
                provider_refund_id=gw_res.provider_refund_id,
                detail=gw_res.detail,
                actor='operator',
            )
            fresh = await asyncio.to_thread(self._store.get_order, order['id']) or order
            if is_dup_manual:
                return {'ok': True, 'duplicate_payment': True, 'reported': True, 'refund': rf, 'order': fresh}
            final_order, cas_conflict = await _transition_manual_order(
                fresh,
                to_status='MANUAL_REVIEW',
                event_type='MANUAL_REFUND_REPORTED_OMS',
                detail={'out_refund_no': out_refund_no, 'detail': gw_res.detail},
            )
            await publish_order_update(final_order, provider)
            return {
                'ok': not cas_conflict,
                'reported': True,
                **({'transition_conflict': True} if cas_conflict else {}),
                'refund': rf,
                'order': final_order,
            }

        rf = await asyncio.to_thread(
            self._store.finalize_refund,
            out_refund_no,
            status='NEEDS_MANUAL' if gw_res.status == 'FAILED' else 'PENDING',
            provider_refund_id=gw_res.provider_refund_id,
            detail=gw_res.detail,
            actor='operator',
        )
        if gw_res.status == 'PENDING':
            fresh = await asyncio.to_thread(self._store.get_order, order['id']) or order
            if is_dup_manual:
                return {'ok': True, 'duplicate_payment': True, 'pending': True, 'refund': rf, 'order': fresh}
            in_prog = 'PARTIAL_REFUNDING' if (already_refunded + refund_fen) < paid_fen else 'REFUNDING'
            updated, cas_conflict = await _transition_manual_order(
                fresh,
                to_status=in_prog,
                event_type='MANUAL_REFUND_PENDING',
                detail={'out_refund_no': out_refund_no, 'refund_fen': refund_fen},
            )
            await publish_order_update(updated, provider)
            return {
                'ok': not cas_conflict,
                'pending': True,
                **({'transition_conflict': True} if cas_conflict else {}),
                'refund': rf,
                'order': updated,
            }
        return {'ok': False, 'refund': rf, 'detail': gw_res.detail}

    async def refund_duplicate_attempt(
        self,
        order_id: str,
        *,
        out_trade_no: str,
        paid_fen: int,
        reason_detail: str = 'Duplicate or late second payment on an order already past AWAITING_PAYMENT',
    ) -> dict[str, Any]:
        """Auto-refund a second/duplicate paid attempt via the `refunds` ledger without mutating the primary order.

        Records a real `refunds` row (`reason_code='DUPLICATE_PAYMENT'`, `trigger_source='AUTO'`)
        so per-provider risk limits (`auto_refund_stats`) count these payouts AND `OrderReconciler`
        automatically polls & settles `PENDING` duplicate refunds even on `FULFILLED` orders.
        """
        async with self._lock_for(order_id):
            order = await asyncio.to_thread(self._store.get_order, order_id)
            if order is None:
                raise RefundError(f'Order not found: {order_id}', code='not_found')

            out_refund_no = compute_out_refund_no(order_id, [f'dup:{out_trade_no}'], 'DUPLICATE_PAYMENT')
            await asyncio.to_thread(
                self._store.append_audit,
                order_id,
                'DUPLICATE_PAYMENT_DETECTED',
                actor='payment_gateway',
                detail={
                    'out_trade_no': out_trade_no,
                    'out_refund_no': out_refund_no,
                    'paid_fen': int(paid_fen),
                    'order_status': order['status'],
                },
            )
            await publish_payment_alert(
                'warning',
                f'订单 {order.get("display_code", order_id[-4:])}（当前状态 {order["status"]}）收到重复/延迟支付 '
                f'¥{int(paid_fen) / 100:.2f}（{out_trade_no}），进入自动退款处理',
                {'order_id': order_id, 'out_trade_no': out_trade_no, 'out_refund_no': out_refund_no, 'paid_fen': int(paid_fen)},
            )

            # Enforce Layer 5 per-provider risk limits before executing duplicate auto-refund
            provider = await asyncio.to_thread(self._providers.get_provider, order['provider_id'])
            limits = {**DEFAULT_RISK_LIMITS, **((provider or {}).get('risk_limits') or {})}
            risk_block: str | None = None
            trip_breaker = False
            if not limits.get('auto_refund_enabled', True):
                risk_block = '支付通道已关闭自动退款开关'
            elif int(paid_fen) > int(limits['max_single_auto_refund_fen']):
                risk_block = (
                    f'重复支付退款 ¥{int(paid_fen) / 100:.2f} 超过单笔自动退款上限 '
                    f'¥{int(limits["max_single_auto_refund_fen"]) / 100:.2f}'
                )
                trip_breaker = True
            else:
                stats = await asyncio.to_thread(
                    self._store.auto_refund_stats, order['provider_id'], int(limits['window_seconds']),
                )
                if stats['window_count'] >= int(limits['max_window_auto_refunds']):
                    risk_block = (
                        f'滑动窗口自动退款已达上限 ({stats["window_count"]}/{limits["max_window_auto_refunds"]} 笔)'
                    )
                    trip_breaker = True
                elif stats['daily_fen'] + int(paid_fen) > int(limits['max_daily_auto_refund_fen']):
                    risk_block = (
                        f'24 小时自动退款总额将超上限 ¥{int(limits["max_daily_auto_refund_fen"]) / 100:.2f}'
                    )
                    trip_breaker = True

            # Reserve row in `refunds` ledger (idempotent on out_refund_no, tracked by risk stats & reconciler)
            try:
                created_new, rf_record = await asyncio.to_thread(
                    self._store.reserve_refund,
                    out_refund_no=out_refund_no,
                    order_id=order_id,
                    out_trade_no=out_trade_no,
                    provider_id=order['provider_id'],
                    trigger_source='AUTO',
                    reason_code='DUPLICATE_PAYMENT',
                    reason_detail=reason_detail,
                    item_keys=[],
                    refund_fen=int(paid_fen),
                    is_duplicate_attempt=True,
                )
            except (ValueError, PermissionError) as exc:
                raise RefundError(str(exc), code='refund_rejected') from exc

            if not created_new:
                if rf_record['status'] == 'SUCCEEDED':
                    return {'ok': True, 'duplicate_payment': True, 'idempotent_replay': True, 'status': 'SUCCEEDED', 'refund': rf_record}
                if rf_record['status'] == 'PENDING':
                    return await self._poll_pending_refund_locked(order_id, out_refund_no)

            if risk_block is not None:
                settled_rf = await asyncio.to_thread(
                    self._store.finalize_refund,
                    out_refund_no,
                    status='NEEDS_MANUAL',
                    detail=risk_block,
                    actor='refund_engine',
                )
                if trip_breaker:
                    await asyncio.to_thread(
                        self._store.set_circuit_breaker,
                        order['mcp_id'], order['tool_name'], paused=True,
                        reason=risk_block, provider_id=order['provider_id'],
                    )
                await publish_payment_alert(
                    'critical',
                    f'订单 {order_id} 重复支付 {out_trade_no} 触发风控拦截，请人工原路退款 ¥{int(paid_fen) / 100:.2f}：{risk_block}',
                    {'order_id': order_id, 'out_trade_no': out_trade_no, 'out_refund_no': out_refund_no},
                )
                return {
                    'ok': False, 'duplicate_payment': True, 'escalated_manual': True,
                    'out_refund_no': out_refund_no, 'reason': risk_block, 'refund': settled_rf,
                }

            try:
                adapter = await asyncio.to_thread(
                    self._providers.get_adapter, order['provider_id'], require_enabled=False,
                )
                gw_res = await adapter.refund(
                    out_trade_no=out_trade_no,
                    out_refund_no=out_refund_no,
                    refund_fen=int(paid_fen),
                    total_fen=int(paid_fen),
                    reason=f'DUPLICATE_PAYMENT: {reason_detail}'[:120],
                    metadata={'order_id': order_id, 'duplicate_out_trade_no': out_trade_no},
                )
            except Exception as exc:
                settled_rf = await asyncio.to_thread(
                    self._store.finalize_refund,
                    out_refund_no,
                    status='NEEDS_MANUAL',
                    detail=str(exc),
                    actor='refund_engine',
                )
                await asyncio.to_thread(
                    self._store.append_audit,
                    order_id,
                    'DUPLICATE_PAYMENT_REFUND_FAILED',
                    actor='refund_engine',
                    detail={'out_trade_no': out_trade_no, 'out_refund_no': out_refund_no, 'error': str(exc)},
                )
                await publish_payment_alert(
                    'critical',
                    f'订单 {order_id} 重复支付 {out_trade_no} 自动退款异常，请人工原路退回 ¥{int(paid_fen) / 100:.2f}：{exc}',
                    {'order_id': order_id, 'out_trade_no': out_trade_no, 'out_refund_no': out_refund_no},
                )
                return {'ok': False, 'duplicate_payment': True, 'out_refund_no': out_refund_no, 'error': str(exc), 'refund': settled_rf}

            if gw_res.status == 'PENDING':
                await asyncio.to_thread(self._store.update_attempt, out_trade_no, status='REFUND_PENDING')
                await asyncio.to_thread(
                    self._store.append_audit,
                    order_id,
                    'DUPLICATE_PAYMENT_REFUND_SUBMITTED',
                    actor='refund_engine',
                    detail={'out_trade_no': out_trade_no, 'out_refund_no': out_refund_no, 'gateway_status': 'PENDING'},
                )
                return {
                    'ok': True, 'pending': True, 'duplicate_payment': True,
                    'out_trade_no': out_trade_no, 'out_refund_no': out_refund_no,
                    'status': 'PENDING', 'refund': rf_record,
                }

            final_rf_status = 'SUCCEEDED' if gw_res.status == 'SUCCEEDED' else (
                'REPORTED' if gw_res.status == 'REPORTED' else 'NEEDS_MANUAL'
            )
            settled_rf = await asyncio.to_thread(
                self._store.finalize_refund,
                out_refund_no,
                status=final_rf_status,
                provider_refund_id=gw_res.provider_refund_id,
                detail=gw_res.detail,
                actor='refund_engine',
            )
            await asyncio.to_thread(
                self._store.append_audit,
                order_id,
                'DUPLICATE_PAYMENT_REFUNDED' if gw_res.status == 'SUCCEEDED' else 'DUPLICATE_PAYMENT_REFUND_SUBMITTED',
                actor='refund_engine',
                detail={
                    'out_trade_no': out_trade_no,
                    'out_refund_no': out_refund_no,
                    'gateway_status': gw_res.status,
                    'provider_refund_id': gw_res.provider_refund_id,
                    'detail': gw_res.detail,
                },
            )
            if final_rf_status == 'NEEDS_MANUAL':
                await publish_payment_alert(
                    'critical',
                    f'订单 {order_id} 重复支付 {out_trade_no} 自动退款被网关拒绝，请人工处理：{gw_res.detail}',
                    {'order_id': order_id, 'out_trade_no': out_trade_no, 'out_refund_no': out_refund_no},
                )
            return {
                'ok': gw_res.status in ('SUCCEEDED', 'PENDING', 'REPORTED'),
                'duplicate_payment': True,
                'out_trade_no': out_trade_no,
                'out_refund_no': out_refund_no,
                'status': gw_res.status,
                'provider_refund_id': gw_res.provider_refund_id,
                'refund': settled_rf,
            }


refund_engine = RefundEngine()
