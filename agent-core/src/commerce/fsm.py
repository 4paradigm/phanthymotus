"""Order FSM orchestrator — quote, dynamic QR, cross-turn confirm, Close-Before-Reissue, external OMS."""

from __future__ import annotations

import asyncio
import secrets
import sqlite3
import time
import uuid
from typing import Any, Awaitable, Callable

from commerce.dispatcher import FulfillmentDispatcher, fulfillment_dispatcher
from commerce.display import build_order_view, publish_order_closed, publish_order_update
from commerce.grant import GrantIssuer, compute_quote_hash, grant_issuer
from commerce.pricing import (
    PricingError,
    PricingService,
    pricing_service,
    strip_untrusted_price_fields as _strip_price_fields,
)
from commerce.refund import RefundEngine, refund_engine
from commerce.store import CommerceStore, commerce_store
from payment.adapter import ProviderConfigError, ProviderOperationError
from payment.manager import PaymentManager, payment_manager


# Maximum allowed coupon/promotional discount off Core shelf total for signed external-OMS orders.
EXTERNAL_OMS_MAX_DISCOUNT_PCT = 50


class OrderError(ValueError):
    def __init__(self, message: str, *, code: str = 'order_error', details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


def _fmt_yuan(fen: int) -> str:
    return f'¥{int(fen) / 100:.2f}'


def _items_summary(items: list[dict[str, Any]]) -> str:
    return '、'.join(f'{it["name"]}×{it["qty"]}' for it in items)


def _allocate_paid_fen_with_floor(
    priced_items: list[dict[str, Any]],
    paid_fen: int,
    *,
    error_label: str = 'Order',
    error_code: str = 'price_out_of_bounds',
) -> None:
    """Proportionally allocate `paid_fen` across `priced_items` by `subtotal_fen`,
    guaranteeing every item receives >= 1 fen so partial-item refunds can never round to 0."""
    n_items = len(priced_items)
    if n_items <= 0:
        return
    if paid_fen < n_items:
        raise OrderError(
            f'{error_label} paid_fen ({paid_fen}) cannot allocate at least 1 fen to each of {n_items} items',
            code=error_code,
        )
    base_sum = sum(max(0, int(it.get('subtotal_fen') or 0)) for it in priced_items) or 1
    remaining = paid_fen - n_items
    base_shares = [1] * n_items
    extra_used = 0
    for idx, it in enumerate(priced_items):
        if idx == n_items - 1:
            add = max(0, remaining - extra_used)
        else:
            add = (remaining * max(0, int(it.get('subtotal_fen') or 0))) // base_sum
            add = max(0, min(add, remaining - extra_used))
            extra_used += add
        base_shares[idx] += add
    for it, share in zip(priced_items, base_shares):
        it['allocated_paid_fen'] = share


class OrderEngine:
    """Core order state machine used by payment_cashier tools, webhooks, external OMS, and reconciler."""

    def __init__(
        self,
        *,
        store: CommerceStore | None = None,
        providers: PaymentManager | None = None,
        pricing: PricingService | None = None,
        dispatcher: FulfillmentDispatcher | None = None,
        refunds: RefundEngine | None = None,
        issuer: GrantIssuer | None = None,
        driver_caller: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    ):
        self._store = store or commerce_store
        self._providers = providers or payment_manager
        self._pricing = pricing or pricing_service
        self._dispatcher = dispatcher or fulfillment_dispatcher
        self._refunds = refunds or refund_engine
        self._issuer = issuer or (dispatcher.issuer if dispatcher is not None else grant_issuer)
        self._driver_caller = driver_caller

    def _lock_for(self, order_id: str):
        return self._store.order_lock(order_id)

    async def _call_driver(self, mcp_id: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._driver_caller is not None:
            return await self._driver_caller(mcp_id, tool_name, args)
        import mcp_client
        return await mcp_client.call_tool_direct(mcp_id, tool_name, args, timeout_s=30.0)

    async def _quote_and_price(
        self,
        *,
        mcp_id: str,
        tool_name: str,
        target_action: str,
        params: dict[str, Any],
        quote_action: str = 'quote',
        currency: str = 'CNY',
    ) -> dict[str, Any]:
        clean_params = _strip_price_fields(dict(params or {}))
        quote_res = await self._call_driver(mcp_id, tool_name, {
            'action': quote_action,
            'target_action': target_action,
            'params': clean_params,
        })
        if not isinstance(quote_res, dict):
            raise OrderError('驱动报价返回格式无效', code='bad_quote')
        if quote_res.get('error') or quote_res.get('ok') is False:
            raise OrderError(
                str(quote_res.get('error') or quote_res.get('message') or '商品当前不可制作'),
                code='quote_rejected',
            )
        quoted_items = quote_res.get('items') or []
        canonical_request = quote_res.get('canonical_request')
        if not isinstance(canonical_request, dict):
            raise OrderError('驱动报价缺少 canonical_request', code='bad_quote')

        machine_ref = str(quote_res.get('machine_ref') or f'{mcp_id}:{tool_name}')
        try:
            priced_items, total_fen = await asyncio.to_thread(
                self._pricing.price_quoted_items,
                mcp_id=mcp_id,
                tool_name=tool_name,
                quoted_items=quoted_items,
                currency=currency,
            )
        except PricingError as exc:
            raise OrderError(str(exc), code=exc.code, details=exc.details) from exc

        quote_hash = compute_quote_hash(
            currency=currency,
            machine_ref=machine_ref,
            items_priced=priced_items,
            total_fen=total_fen,
            canonical_request=canonical_request,
        )
        return {
            'machine_ref': machine_ref,
            'priced_items': priced_items,
            'total_fen': total_fen,
            'currency': currency,
            'canonical_request': canonical_request,
            'source_params': dict(clean_params or {}),
            'quote_hash': quote_hash,
            'quote_expires_in_s': int(quote_res.get('expires_in_s') or 180),
            'quoted_at': time.time(),
        }

    @staticmethod
    def _validate_target_action(
        mcp_id: str,
        tool_name: str,
        target_action: str | None = None,
        *,
        allow_default_fallback: bool = False,
    ) -> tuple[dict[str, Any], str]:
        """Fail-closed validation of `target_action` against the tool's declared `x-payable.actions`.

        Returns `(payable_spec, resolved_target_action)`.
        """
        from commerce.gate import get_payable_spec_for_tool
        spec = get_payable_spec_for_tool(mcp_id, tool_name)
        if not spec:
            raise OrderError(
                f'工具 [{mcp_id}/{tool_name}] 缺少有效的 x-payable 协议声明，拒绝创建或修改订单。',
                code='not_payable_tool',
            )
        if spec.get('malformed'):
            raise OrderError(
                f'工具 [{tool_name}] 的 x-payable 协议声明畸形，拒绝创建或修改订单。',
                code='malformed_payable_spec',
            )
        allowed = list(spec.get('actions') or [])
        if not allowed:
            raise OrderError(
                f'工具 [{mcp_id}/{tool_name}] 未声明任何可收费动作，拒绝创建或修改订单。',
                code='not_payable_tool',
            )
        clean_action = str(target_action or '').strip()
        if clean_action:
            if clean_action not in allowed:
                raise OrderError(
                    f'不支持的收费动作 "{clean_action}"，仅允许 x-payable 声明的收费动作：{", ".join(allowed)}',
                    code='invalid_target_action',
                )
            return spec, clean_action
        if allow_default_fallback:
            default_act = str(spec.get('default_action') or '').strip()
            if default_act and default_act in allowed:
                return spec, default_act
            if len(allowed) == 1:
                return spec, allowed[0]
            raise OrderError(
                f'外部订单必须显式指定 target_action（{mcp_id}/{tool_name} 可选：{", ".join(allowed)}）',
                code='target_action_required',
            )
        raise OrderError(
            f'不支持的收费动作 "{clean_action}"，仅允许 x-payable 声明的收费动作：{", ".join(allowed)}',
            code='invalid_target_action',
        )

    async def create_order(
        self,
        *,
        cashier_card_id: str,
        provider_id: str,
        mcp_id: str,
        tool_name: str,
        target_action: str,
        params: dict[str, Any],
        origin_channel: str = 'voice',
        order_timeout_s: int = 180,
        max_queued_paid_orders: int = 5,
        quote_action: str = 'quote',
        currency: str = 'CNY',
        parent_order_id: str | None = None,
        actor: str = 'llm',
        prequoted: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create an unpaid order, generate a dynamic QR code, push to display, and return immediately."""
        # 0. Verify target_action against x-payable allowlist, reconciler liveness, AND grant issuer
        #    readiness upfront so degraded recovery/signing refuses to take customer money.
        await asyncio.to_thread(self._validate_target_action, mcp_id, tool_name, target_action)
        from commerce.gate import is_reconciler_healthy
        rec_ok, rec_err = is_reconciler_healthy()
        if not rec_ok:
            raise OrderError(
                f'后台对账服务未运行，已拒绝开单收款（请恢复对账循环后再试）：{rec_err}',
                code='reconciler_unavailable',
            )
        try:
            await asyncio.to_thread(self._issuer.public_info)
        except Exception as exc:
            raise OrderError(
                f'支付凭证签名器未就绪，已拒绝开单收款（请检查 cryptography 依赖与密钥目录权限）：{exc}',
                code='grant_issuer_unavailable',
            ) from exc

        # 1. Check circuit breaker
        breaker = await asyncio.to_thread(self._store.get_circuit_breaker, mcp_id, tool_name)
        if breaker.get('paused'):
            raise OrderError(
                f'该设备因退款风控熔断已暂停接单：{breaker.get("reason") or "请联系店长检查设备"}',
                code='circuit_breaker_paused',
            )

        # 2. Check queue capacity
        queued_cnt = await asyncio.to_thread(self._store.count_queued_paid_orders, mcp_id, tool_name)
        if queued_cnt >= max(1, int(max_queued_paid_orders)):
            raise OrderError(
                f'当前制作队列已满（{queued_cnt}/{max_queued_paid_orders} 单排队中），请稍后再下单。',
                code='queue_full',
            )

        # 3. Validate provider & adapter
        try:
            adapter = await asyncio.to_thread(self._providers.get_adapter, provider_id, require_enabled=True)
            provider = await asyncio.to_thread(self._providers.get_provider, provider_id)
        except ProviderConfigError as exc:
            raise OrderError(f'支付通道不可用：{exc}', code='provider_unavailable') from exc

        # 4. Quote from driver + authoritative Core pricebook lock.
        #    Reuse preflight quote only if it has not expired (with a 5s safety margin)
        #    AND live pricebook verification still matches the prequoted prices & hash
        #    (guards against operator price edits or SKU disables during confirm_timeout_s).
        use_prequoted = False
        if prequoted is not None:
            quoted_at = float(prequoted.get('quoted_at') or 0.0)
            q_ttl = int(prequoted.get('quote_expires_in_s') or 180)
            clean_req_params = _strip_price_fields(dict(params or {}))
            params_match = (
                'source_params' in prequoted
                and prequoted.get('source_params') == clean_req_params
            )
            if params_match and quoted_at > 0.0 and (time.time() - quoted_at) < max(5.0, float(q_ttl) - 5.0):
                try:
                    live_currency = str(prequoted.get('currency') or currency)
                    live_priced, live_total = await asyncio.to_thread(
                        self._pricing.price_quoted_items,
                        mcp_id=mcp_id,
                        tool_name=tool_name,
                        quoted_items=prequoted.get('priced_items') or [],
                        currency=live_currency,
                    )
                    live_hash = compute_quote_hash(
                        currency=live_currency,
                        machine_ref=str(prequoted.get('machine_ref') or ''),
                        items_priced=live_priced,
                        total_fen=int(live_total),
                        canonical_request=prequoted.get('canonical_request') or {},
                    )
                    if (
                        int(live_total) == int(prequoted.get('total_fen') or -1)
                        and live_hash == prequoted.get('quote_hash')
                    ):
                        use_prequoted = True
                except PricingError as exc:
                    raise OrderError(str(exc), code=exc.code, details=exc.details) from exc
        quoted = prequoted if use_prequoted else await self._quote_and_price(
            mcp_id=mcp_id,
            tool_name=tool_name,
            target_action=target_action,
            params=params,
            quote_action=quote_action,
            currency=currency,
        )

        # 5. Write-ahead persist CREATING intent BEFORE calling the external payment gateway so
        #    a crash or DB failure between gateway QR creation and confirmation can NEVER drop a
        #    live out_trade_no as `order_not_found` (webhooks & OrderReconciler recover it safely).
        order_id = f'ord_{time.strftime("%Y%m%d")}_{uuid.uuid4().hex[:8]}'
        out_trade_no = f'pm_{uuid.uuid4().hex[:20]}'
        attempt_id = f'att_{uuid.uuid4().hex[:12]}'
        ttl_s = max(30, min(int(order_timeout_s), int(quoted['quote_expires_in_s'])))
        description = f'{(provider or {}).get("merchant_display_name") or "PhanthyMotus"} - {_items_summary(quoted["priced_items"])}'

        qr_metadata: dict[str, Any] = {'order_id': order_id, 'mcp_id': mcp_id, 'tool_name': tool_name}
        if adapter.provider_type == 'driver_hosted':
            from commerce.gate import get_payable_spec_for_tool
            payable_spec = await asyncio.to_thread(get_payable_spec_for_tool, mcp_id, tool_name) or {}
            hosted_spec = payable_spec.get('hosted_payment')
            if not (isinstance(hosted_spec, dict) and hosted_spec.get('supported')):
                raise OrderError(
                    f'设备工具 [{mcp_id}/{tool_name}] 不支持厂商托管收银（缺少 x-payable.hosted_payment），'
                    '请切换为自有收款渠道或在驱动中接入 hosted_payment。',
                    code='hosted_payment_unsupported',
                )
            qr_metadata.update({
                'canonical_request': quoted['canonical_request'],
                'priced_items': quoted['priced_items'],
                'machine_ref': quoted['machine_ref'],
                'hosted_spec': hosted_spec,
            })

        display_code = await asyncio.to_thread(self._store.next_display_code)
        provisional_expires_at = time.time() + ttl_s
        initial_item_rows = [
            {'id': f'{order_id}_{it["item_key"]}', **it}
            for it in quoted['priced_items']
        ]
        creating = await asyncio.to_thread(
            self._store.create_order_with_attempt,
            order={
                'id': order_id,
                'status': 'CREATING',
                'cashier_card_id': cashier_card_id,
                'provider_id': provider_id,
                'mcp_id': mcp_id,
                'tool_name': tool_name,
                'target_action': target_action,
                'currency': quoted['currency'],
                'total_fen': int(quoted['total_fen']),
                'paid_fen': 0,
                'quote_hash': quoted['quote_hash'],
                'machine_ref': quoted['machine_ref'],
                'canonical_request': quoted['canonical_request'],
                'display_code': display_code,
                'origin_channel': origin_channel,
                'vendor_order_id': None,
                'auto_fulfills_on_pay': False,
                'parent_order_id': parent_order_id,
                'expires_at': provisional_expires_at,
            },
            items=initial_item_rows,
            attempt={
                'id': attempt_id,
                'out_trade_no': out_trade_no,
                'provider_id': provider_id,
                'amount_fen': int(quoted['total_fen']),
                'qr_code_url': '',
                'qr_render_mode': 'encode_qr',
                'provider_order_id': '',
                'status': 'OPEN',
                'expires_at': provisional_expires_at,
            },
            actor=actor,
        )

        qr = None
        try:
            try:
                qr = await adapter.create_qr_order(
                    out_trade_no=out_trade_no,
                    amount_fen=quoted['total_fen'],
                    currency=quoted['currency'],
                    description=description[:120],
                    expires_in_s=ttl_s,
                    metadata=qr_metadata,
                )
            except ProviderOperationError as exc:
                raise OrderError(f'生成收款码失败：{exc}', code=exc.code) from exc

            # Driver-hosted checkout guards: reject unexpected free orders & verify price alignment
            # so voice quote == big-screen display == vendor WeChat/Alipay checkout amount.
            final_total_fen = int(quoted['total_fen'])
            final_quote_hash = quoted['quote_hash']
            final_priced_items = [dict(it) for it in quoted['priced_items']]
            if adapter.provider_type == 'driver_hosted':
                if bool((qr.raw or {}).get('is_free')) and final_total_fen > 0:
                    raise OrderError(
                        '设备厂商云端返回免费订单（isFree=true），与当前收费模式冲突，已拦截出单；'
                        '请确认厂商后台已开启该设备的微信/在线收款。',
                        code='unexpected_free_order',
                    )
                if qr.vendor_total_fen is not None and int(qr.vendor_total_fen) != final_total_fen:
                    v_total = int(qr.vendor_total_fen)
                    sync_mode = str(((provider or {}).get('config') or {}).get('price_sync_mode') or 'strict_match')
                    if sync_mode != 'follow_vendor_within_bounds':
                        raise OrderError(
                            f'厂商云端实收金额 {_fmt_yuan(v_total)} 与 Core 价目表 {_fmt_yuan(final_total_fen)} 不一致，'
                            '已拦截出码；请先在「设置 → 支付管理」同步商品价格，或调整托管渠道价格策略。',
                            code='vendor_price_mismatch',
                        )
                    policy = await asyncio.to_thread(self._store.get_price_policy, mcp_id, tool_name)
                    total_qty = sum(int(it.get('qty', 1) or 1) for it in final_priced_items)
                    min_bound = max(1, int(policy.get('min_unit_price_fen') or 100) * max(1, total_qty))
                    max_bound = int(policy.get('max_order_total_fen') or 100000)
                    if v_total < min_bound or v_total > max_bound:
                        raise OrderError(
                            f'厂商实时价格 {_fmt_yuan(v_total)} 超出 Core 安全价格护栏 '
                            f'[{_fmt_yuan(min_bound)}, {_fmt_yuan(max_bound)}]，已拒绝出码。',
                            code='vendor_price_out_of_bounds',
                        )
                    # Proportionally allocate vendor_total_fen across items with >= 1 fen floor per item
                    # (matching external-OMS allocation so partial refunds can never round to 0) and
                    # recompute the Ed25519 quote_hash.
                    _allocate_paid_fen_with_floor(
                        final_priced_items,
                        v_total,
                        error_label='Vendor hosted',
                        error_code='vendor_price_out_of_bounds',
                    )
                    final_total_fen = v_total
                    final_quote_hash = compute_quote_hash(
                        currency=quoted['currency'],
                        machine_ref=quoted['machine_ref'],
                        items_priced=[
                            {
                                'item_key': it['item_key'],
                                'sku_id': it['sku_id'],
                                'qty': int(it['qty']),
                                'unit_price_fen': int(it['unit_price_fen']),
                                'subtotal_fen': int(it['subtotal_fen']),
                            }
                            for it in final_priced_items
                        ],
                        total_fen=final_total_fen,
                        canonical_request=quoted['canonical_request'],
                    )

            now = time.time()
            expires_at = qr.expires_at if qr.expires_at > now else (now + ttl_s)
            vendor_item_refs = qr.vendor_item_refs or {}
            item_updates = [
                {
                    'item_key': it['item_key'],
                    'allocated_paid_fen': int(it['allocated_paid_fen']),
                    'vendor_ref': vendor_item_refs.get(it['item_key']) or it.get('vendor_ref'),
                }
                for it in final_priced_items
            ]
            saved = await asyncio.to_thread(
                self._store.finalize_creating_order,
                order_id=creating['id'],
                expected_version=creating['version'],
                attempt_id=attempt_id,
                total_fen=final_total_fen,
                quote_hash=final_quote_hash,
                expires_at=expires_at,
                qr_code_url=qr.qr_code_url,
                qr_render_mode=qr.qr_render_mode,
                provider_order_id=qr.provider_order_id or '',
                vendor_order_id=qr.provider_order_id if adapter.provider_type == 'driver_hosted' else None,
                auto_fulfills_on_pay=bool(qr.auto_fulfills_on_pay) if adapter.provider_type == 'driver_hosted' else False,
                item_updates=item_updates,
                actor=actor,
            )
            if saved is None:
                raise OrderError(
                    '订单在出码期间发生并发状态变更或已关闭，请重新发起下单。',
                    code='order_state_changed',
                )
        except Exception as exc:
            # Transition write-ahead CREATING row to CLOSING (preserving any provider_order_id already
            # returned before a price guard or finalize error) so OrderReconciler closes or late-refunds it.
            try:
                close_updates: dict[str, Any] = {}
                if qr is not None and getattr(qr, 'provider_order_id', ''):
                    await asyncio.to_thread(
                        self._store.update_attempt, out_trade_no, provider_order_id=qr.provider_order_id,
                    )
                    if adapter.provider_type == 'driver_hosted':
                        close_updates['vendor_order_id'] = qr.provider_order_id
                        close_updates['auto_fulfills_on_pay'] = bool(qr.auto_fulfills_on_pay)
                await asyncio.to_thread(
                    self._store.transition_order,
                    creating['id'],
                    expected_version=creating['version'],
                    to_status='CLOSING',
                    expected_from={'CREATING'},
                    updates=close_updates or None,
                    actor=actor,
                    event_type='ORDER_CREATE_ABORTED',
                    detail={'error': str(exc)[:300]},
                )
            except Exception as abort_exc:
                print(f'[commerce/fsm] warning: failed to move aborted CREATING order {order_id} to CLOSING: {abort_exc}')
            raise
        view = await publish_order_update(saved, provider)
        return {
            'ok': True,
            'order_id': saved['id'],
            'display_code': display_code,
            'status': saved['status'],
            'total_fen': saved['total_fen'],
            'total_yuan': _fmt_yuan(saved['total_fen']),
            'merchant_name': view['merchant_name'],
            'items_summary': _items_summary(saved['items']),
            'expires_in_s': max(1, int(expires_at - time.time())),
            'is_mock': view['is_mock'],
            'message': (
                f'已创建订单 {display_code}（{_items_summary(saved["items"])}，共 {_fmt_yuan(saved["total_fen"])}），'
                f'付款二维码已推送至大屏，请提示顾客扫码付款；付款到账后系统将自动开始制作，无需你继续等待。'
            ),
        }

    async def request_cancel(
        self,
        *,
        order_id: str,
        reason: str,
        current_turn_id: str,
        confirm_timeout_s: int = 30,
    ) -> dict[str, Any]:
        """Step 1 of two-step voice cancel: mask QR and wait for explicit confirmation in a LATER turn."""
        if not current_turn_id:
            raise OrderError('Missing turn_id for confirmation tracking', code='missing_turn_id')
        async with self._lock_for(order_id):
            order = await asyncio.to_thread(self._store.get_order, order_id)
            if order is None:
                raise OrderError(f'订单不存在：{order_id}', code='not_found')
            if order['status'] != 'AWAITING_PAYMENT':
                raise OrderError(
                    f'当前订单状态为 {order["status"]}，不支持自助取消。',
                    code='invalid_state',
                )

            token = f'cfm_{secrets.token_hex(8)}'
            summary = f'取消订单 {order.get("display_code", order["id"][-4:])}（{_items_summary(order["items"])}，{_fmt_yuan(order["total_fen"])}）'
            expires_at = time.time() + max(10, int(confirm_timeout_s))

            updated = await asyncio.to_thread(
                self._store.transition_order,
                order['id'],
                expected_version=order['version'],
                to_status='PENDING_CHANGE_CONFIRM',
                expected_from={'AWAITING_PAYMENT'},
                actor=f'llm_turn:{current_turn_id}',
                event_type='CANCEL_REQUESTED',
                detail={'reason': reason, 'confirm_token': token},
            )
            if updated is None:
                raise OrderError('订单状态已变化，请先查询最新状态。', code='state_conflict')

            await asyncio.to_thread(
                self._store.create_pending_change,
                confirm_token=token,
                order_id=order['id'],
                change_type='CANCEL',
                proposal_turn_id=current_turn_id,
                summary_text=summary,
                proposed_params={'reason': reason},
                quoted_preview={'total_fen': 0, 'items': []},
                expires_at=expires_at,
            )
            fresh = await asyncio.to_thread(self._store.get_order, order['id']) or updated
            provider = await asyncio.to_thread(self._providers.get_provider, fresh['provider_id'])
            await publish_order_update(fresh, provider)
        return {
            'ok': True,
            'order_id': fresh['id'],
            'status': 'PENDING_CHANGE_CONFIRM',
            'confirm_token': token,
            'summary_text': summary,
            'expires_in_s': max(1, int(expires_at - time.time())),
            'message': (
                f'已在大屏遮罩原付款码并挂起取消确认（{summary}）。'
                '请先向顾客口头复述确认，等待顾客下一轮明确回答「确认」后再调用 order_confirm_change；'
                '严禁在本轮自行确认。'
            ),
        }

    async def request_modify(
        self,
        *,
        order_id: str,
        new_params: dict[str, Any],
        current_turn_id: str,
        target_action: str | None = None,
        quote_action: str = 'quote',
        confirm_timeout_s: int = 30,
    ) -> dict[str, Any]:
        """Step 1 of two-step voice modify / partial-cancel: dry-run quote, mask QR, record turn_id."""
        if not current_turn_id:
            raise OrderError('Missing turn_id for confirmation tracking', code='missing_turn_id')
        clean_params = _strip_price_fields(dict(new_params or {}))
        order = await asyncio.to_thread(self._store.get_order, order_id)
        if order is None:
            raise OrderError(f'订单不存在：{order_id}', code='not_found')
        if order['status'] != 'AWAITING_PAYMENT':
            raise OrderError(
                f'当前订单状态为 {order["status"]}，仅待付款订单支持改单。',
                code='invalid_state',
            )

        action_to_quote = target_action or order['target_action']
        await asyncio.to_thread(self._validate_target_action, order['mcp_id'], order['tool_name'], action_to_quote)
        preview = await self._quote_and_price(
            mcp_id=order['mcp_id'],
            tool_name=order['tool_name'],
            target_action=action_to_quote,
            params=clean_params,
            quote_action=quote_action,
            currency=order['currency'],
        )
        new_summary = _items_summary(preview['priced_items'])

        async with self._lock_for(order_id):
            order = await asyncio.to_thread(self._store.get_order, order_id)
            if order is None or order['status'] != 'AWAITING_PAYMENT':
                raise OrderError(
                    f'订单状态已变更为 {(order or {}).get("status")}，无法发起改单。',
                    code='state_conflict',
                )
            summary = (
                f'将订单修改为：{new_summary}，修改后应付 {_fmt_yuan(preview["total_fen"])}'
                f'（原 {_fmt_yuan(order["total_fen"])}）'
            )
            token = f'cfm_{secrets.token_hex(8)}'
            expires_at = time.time() + max(10, int(confirm_timeout_s))

            updated = await asyncio.to_thread(
                self._store.transition_order,
                order['id'],
                expected_version=order['version'],
                to_status='PENDING_CHANGE_CONFIRM',
                expected_from={'AWAITING_PAYMENT'},
                actor=f'llm_turn:{current_turn_id}',
                event_type='MODIFY_REQUESTED',
                detail={'confirm_token': token, 'new_total_fen': preview['total_fen']},
            )
            if updated is None:
                raise OrderError('订单状态已变化，请先查询最新状态。', code='state_conflict')

            await asyncio.to_thread(
                self._store.create_pending_change,
                confirm_token=token,
                order_id=order['id'],
                change_type='MODIFY',
                proposal_turn_id=current_turn_id,
                summary_text=summary,
                proposed_params={'target_action': action_to_quote, 'params': clean_params},
                quoted_preview={'total_fen': preview['total_fen'], 'items': preview['priced_items']},
                expires_at=expires_at,
            )
            fresh = await asyncio.to_thread(self._store.get_order, order['id']) or updated
            provider = await asyncio.to_thread(self._providers.get_provider, fresh['provider_id'])
            await publish_order_update(fresh, provider)
        return {
            'ok': True,
            'order_id': fresh['id'],
            'status': 'PENDING_CHANGE_CONFIRM',
            'confirm_token': token,
            'summary_text': summary,
            'new_total_fen': preview['total_fen'],
            'new_total_yuan': _fmt_yuan(preview['total_fen']),
            'expires_in_s': max(1, int(expires_at - time.time())),
            'message': (
                f'已在大屏遮罩原付款码并挂起改单确认（{summary}）。'
                '请向顾客口头复述修改后的明细与金额，等待顾客在下一轮明确回答「确认」后再调用 order_confirm_change。'
            ),
        }

    async def abort_change(
        self,
        *,
        order_id: str,
        confirm_token: str,
        current_turn_id: str = '',
        terminal_status: str = 'ABORTED',
    ) -> dict[str, Any]:
        """Cancel/expire a pending change proposal, lift TV confirmation mask, and restore original QR."""
        async with self._lock_for(order_id):
            order = await asyncio.to_thread(self._store.get_order, order_id)
            if order is None:
                raise OrderError(f'订单不存在：{order_id}', code='not_found')
            pc = await asyncio.to_thread(self._store.get_pending_change, confirm_token)
            if pc is None or pc['order_id'] != order['id']:
                raise OrderError('确认令牌无效或与订单不匹配', code='invalid_confirm_token')
            final_pc_status = 'EXPIRED' if str(terminal_status).upper() == 'EXPIRED' else 'ABORTED'
            await asyncio.to_thread(self._store.update_pending_change_status, confirm_token, final_pc_status)

            if order['status'] == 'PENDING_CHANGE_CONFIRM':
                restored = await asyncio.to_thread(
                    self._store.transition_order,
                    order['id'],
                    expected_version=order['version'],
                    to_status='AWAITING_PAYMENT',
                    expected_from={'PENDING_CHANGE_CONFIRM'},
                    actor=f'llm_turn:{current_turn_id}' if current_turn_id else 'system',
                    event_type='CHANGE_EXPIRED' if final_pc_status == 'EXPIRED' else 'CHANGE_ABORTED',
                    detail={'confirm_token': confirm_token, 'proposal_status': final_pc_status},
                ) or order
                provider = await asyncio.to_thread(self._providers.get_provider, restored['provider_id'])
                await publish_order_update(restored, provider)
                return {
                    'ok': True,
                    'order_id': restored['id'],
                    'status': restored['status'],
                    'message': '已放弃本次改单/取消请求，大屏已恢复原付款码。',
                }
            return {'ok': True, 'order_id': order['id'], 'status': order['status']}

    async def confirm_change(
        self,
        *,
        order_id: str,
        confirm_token: str,
        current_turn_id: str,
        order_timeout_s: int = 180,
        max_queued_paid_orders: int = 5,
        quote_action: str = 'quote',
    ) -> dict[str, Any]:
        """Step 2 of voice confirm: enforce cross-turn guard + Close-Before-Reissue."""
        if not current_turn_id:
            raise OrderError('Missing turn_id for confirmation verification', code='missing_turn_id')

        pc = await asyncio.to_thread(self._store.get_pending_change, confirm_token)
        if pc is None or pc['order_id'] != order_id:
            raise OrderError('确认令牌无效或与订单不匹配', code='invalid_confirm_token')
        if pc['status'] != 'PENDING':
            raise OrderError(f'该确认提案已失效（status={pc["status"]}）', code='proposal_not_pending')
        if time.time() > float(pc['expires_at']):
            await self.abort_change(
                order_id=order_id,
                confirm_token=confirm_token,
                current_turn_id=current_turn_id,
                terminal_status='EXPIRED',
            )
            raise OrderError('确认已超时，原付款码已恢复，如需变更请重新确认。', code='confirm_expired')

        # CRITICAL SECURITY GUARD: LLM cannot self-confirm in the same turn it proposed the change.
        if str(current_turn_id) == str(pc['proposal_turn_id']):
            await asyncio.to_thread(
                self._store.append_audit,
                order_id,
                'SAME_TURN_SELF_CONFIRM_BLOCKED',
                actor=f'llm_turn:{current_turn_id}',
                detail={'confirm_token': confirm_token},
            )
            raise OrderError(
                '安全拦截：不允许在同一对话轮次内自行确认改单/取消。'
                '必须先向顾客口头确认，等待顾客在下一轮明确回复确认后再执行。',
                code='same_turn_confirm_forbidden',
            )

        # Pre-read order and run MODIFY preflight (breaker, queue cap, provider, and up to 30s
        # driver quote RPC) BEFORE acquiring the per-order lock so concurrent WeChat/Alipay
        # payment webhooks on this order are never blocked behind a slow driver quote call.
        order = await asyncio.to_thread(self._store.get_order, order_id)
        if order is None:
            raise OrderError(f'订单不存在：{order_id}', code='not_found')
        if order['status'] not in ('PENDING_CHANGE_CONFIRM', 'CLOSING'):
            raise OrderError(
                f'订单已不在待确认状态（当前为 {order["status"]}），无法执行变更。',
                code='invalid_state',
            )

        # For MODIFY: pre-validate breaker, queue capacity, provider, driver quote, and
        # Core pricebook BEFORE closing the old order at the gateway so an unorderable
        # replacement never cancels the customer's existing valid order.
        preflight_quoted: dict[str, Any] | None = None
        if pc['change_type'] == 'MODIFY':
            proposed = pc.get('proposed_params') or {}
            proposed_action = proposed.get('target_action') or order['target_action']
            proposed_params = proposed.get('params') or {}
            breaker = await asyncio.to_thread(
                self._store.get_circuit_breaker, order['mcp_id'], order['tool_name'],
            )
            if breaker.get('paused'):
                raise OrderError(
                    f'该设备因退款风控熔断已暂停接单：{breaker.get("reason") or "请联系店长检查设备"}',
                    code='circuit_breaker_paused',
                )
            queued_cnt = await asyncio.to_thread(
                self._store.count_queued_paid_orders, order['mcp_id'], order['tool_name'],
            )
            if queued_cnt >= max(1, int(max_queued_paid_orders)):
                raise OrderError(
                    f'当前制作队列已满（{queued_cnt}/{max_queued_paid_orders} 单排队中），暂无法改单，原订单已保留。',
                    code='queue_full',
                )
            try:
                await asyncio.to_thread(self._providers.get_adapter, order['provider_id'], require_enabled=True)
            except ProviderConfigError as exc:
                raise OrderError(f'支付通道不可用，原订单已保留：{exc}', code='provider_unavailable') from exc
            preflight_quoted = await self._quote_and_price(
                mcp_id=order['mcp_id'],
                tool_name=order['tool_name'],
                target_action=proposed_action,
                params=proposed_params,
                quote_action=quote_action,
                currency=order['currency'],
            )

        async with self._lock_for(order_id):
            # Re-verify proposal and order state under the per-order lock in case a concurrent
            # payment webhook paid the order or another call expired/confirmed the proposal while quoting.
            fresh_pc = await asyncio.to_thread(self._store.get_pending_change, confirm_token)
            if fresh_pc is None or fresh_pc['status'] != 'PENDING':
                raise OrderError(
                    f'该确认提案已失效（status={(fresh_pc or {}).get("status", "missing")}）',
                    code='proposal_not_pending',
                )
            order = await asyncio.to_thread(self._store.get_order, order_id)
            if order is None:
                raise OrderError(f'订单不存在：{order_id}', code='not_found')
            if order['status'] not in ('PENDING_CHANGE_CONFIRM', 'CLOSING'):
                raise OrderError(
                    f'订单已不在待确认状态（当前为 {order["status"]}），无法执行变更。',
                    code='invalid_state',
                )

            # Close-Before-Reissue: transition to CLOSING first, then close at gateway.
            # Keep pending_change as PENDING until close actually succeeds so transient gateway
            # errors can be retried cleanly without losing a confirmed MODIFY.
            close_outcome = await self._close_order_at_gateway(
                order,
                terminal_on_closed='CANCELLED',
                actor=f'llm_turn:{current_turn_id}',
                reason=f'confirmed_{pc["change_type"].lower()}',
                abort_pending_changes=False,
            )
            if close_outcome.get('closed'):
                await asyncio.to_thread(self._store.update_pending_change_status, confirm_token, 'CONFIRMED')
                await asyncio.to_thread(self._store.abort_all_pending_changes, order_id)
            elif close_outcome.get('late_paid'):
                await asyncio.to_thread(self._store.update_pending_change_status, confirm_token, 'ABORTED')
                await asyncio.to_thread(self._store.abort_all_pending_changes, order_id)

        if close_outcome.get('late_paid'):
            return {
                'ok': False,
                'late_paid': True,
                'order_id': order_id,
                'status': close_outcome.get('status', 'LATE_PAID'),
                'refund_result': close_outcome.get('refund_result'),
                'message': (
                    '关闭旧付款码时检测到顾客刚才已完成支付！系统已自动触发原路全额退款保护资金安全，'
                    '旧订单不会制作；请告知顾客退款已发起，如仍需购买可重新下单。'
                ),
            }

        if not close_outcome.get('closed'):
            raise OrderError(
                '支付网关关单请求暂未确认，订单已进入 CLOSING 关单确认态，后台对账正在核验结果；'
                f'请告知顾客切勿再扫旧付款码，稍后查询订单状态确认（{close_outcome.get("detail")}）。',
                code='close_failed',
            )

        if pc['change_type'] == 'CANCEL':
            unrevoked_tip = (
                '（提示：厂商云端无主动关单接口，旧码已从大屏撤下，请提醒顾客切勿再扫旧码；如不慎付款系统将自动巡检处理）'
                if close_outcome.get('unrevoked') else ''
            )
            return {
                'ok': True,
                'order_id': order_id,
                'status': 'CANCELLED',
                'unrevoked': bool(close_outcome.get('unrevoked')),
                'message': f'订单 {order.get("display_code", order_id[-4:])} 已关闭取消，原付款码已作废。{unrevoked_tip}',
            }

        if pc['change_type'] == 'MODIFY':
            proposed = pc.get('proposed_params') or {}
            try:
                new_order = await self.create_order(
                    cashier_card_id=order['cashier_card_id'],
                    provider_id=order['provider_id'],
                    mcp_id=order['mcp_id'],
                    tool_name=order['tool_name'],
                    target_action=proposed.get('target_action') or order['target_action'],
                    params=proposed.get('params') or {},
                    origin_channel=order['origin_channel'],
                    order_timeout_s=order_timeout_s,
                    max_queued_paid_orders=max_queued_paid_orders,
                    quote_action=quote_action,
                    currency=order['currency'],
                    parent_order_id=order['id'],
                    actor=f'llm_turn:{current_turn_id}',
                    prequoted=preflight_quoted,
                )
            except Exception as exc:
                err_code = getattr(exc, 'code', 'reissue_failed')
                await asyncio.to_thread(
                    self._store.append_audit,
                    order['id'],
                    'CHANGE_REISSUE_FAILED',
                    actor=f'llm_turn:{current_turn_id}',
                    detail={'error_code': err_code, 'error': str(exc)[:300], 'proposed': proposed},
                )
                return {
                    'ok': False,
                    'status': 'OLD_ORDER_CLOSED_REISSUE_FAILED',
                    'old_order_id': order['id'],
                    'old_order_closed': True,
                    'needs_new_order': True,
                    'error_code': err_code,
                    'error': str(exc),
                    'message': (
                        f'原订单 {order.get("display_code", order["id"][-4:])} 及旧付款码已关闭作废，'
                        f'但新订单创建失败（错误码：{err_code}）。请告知顾客原单已取消、旧码勿再扫，需要重新下单。'
                    ),
                }
            return {
                **new_order,
                'replaced_order_id': order['id'],
                'message': (
                    f'旧单已关闭作废，已生成新订单 {new_order["display_code"]}（{new_order["items_summary"]}，'
                    f'共 {new_order["total_yuan"]}），新付款码已更新到大屏，请顾客扫描新码付款。'
                ),
            }

        raise OrderError(f'Unsupported change_type: {pc["change_type"]}', code='unsupported_change')

    @staticmethod
    def _resolve_verified_paid_fen(
        adapter: Any, order: dict[str, Any], attempt: dict[str, Any], q: Any,
    ) -> tuple[int, bool]:
        """Resolve authoritative paid_fen from gateway query; only infer for driver_hosted when explicitly unreported."""
        paid_fen = int(q.paid_fen or 0)
        if (
            paid_fen <= 0
            and getattr(adapter, 'provider_type', '') == 'driver_hosted'
            and bool((q.raw or {}).get('paid_fen_unreported'))
            and order.get('vendor_order_id')
            and str((q.raw or {}).get('vendor_order_id') or '') == str(order['vendor_order_id'])
        ):
            return int(attempt['amount_fen']), True
        return paid_fen, False

    async def _close_order_at_gateway(
        self,
        order: dict[str, Any],
        *,
        terminal_on_closed: str,
        actor: str,
        reason: str,
        abort_pending_changes: bool = True,
    ) -> dict[str, Any]:
        """Execute atomic Close-Before-Reissue protocol against payment gateway."""
        if order['status'] == 'CLOSING':
            closing = order
        else:
            closing = await asyncio.to_thread(
                self._store.transition_order,
                order['id'],
                expected_version=order['version'],
                to_status='CLOSING',
                expected_from={'CREATING', 'AWAITING_PAYMENT', 'PENDING_CHANGE_CONFIRM'},
                actor=actor,
                event_type='ORDER_CLOSING',
                detail={'reason': reason},
            )
            if closing is None:
                fresh = await asyncio.to_thread(self._store.get_order, order['id'])
                return {'closed': False, 'detail': f'CAS conflict; current status={(fresh or {}).get("status")}'}

        provider = await asyncio.to_thread(self._providers.get_provider, closing['provider_id'])
        await publish_order_update(closing, provider)

        attempt = closing.get('active_attempt')
        if not attempt:
            done = await asyncio.to_thread(
                self._store.transition_order,
                closing['id'],
                expected_version=closing['version'],
                to_status=terminal_on_closed,
                expected_from={'CLOSING'},
                actor=actor,
                event_type='ORDER_CLOSED',
                detail={'reason': reason},
            )
            if done:
                await publish_order_update(done, provider)
                await publish_order_closed(done['id'], terminal_on_closed)
            return {'closed': True, 'status': terminal_on_closed}

        out_trade_no = attempt['out_trade_no']
        await asyncio.to_thread(self._store.update_attempt, out_trade_no, status='CLOSING')
        try:
            adapter = await asyncio.to_thread(
                self._providers.get_adapter, closing['provider_id'], require_enabled=False,
            )
            close_res = await adapter.close_order(out_trade_no)
        except Exception as exc:
            # Stay in CLOSING cautiously so reconciler verifies gateway truth cleanly instead of leaking 500.
            return {'closed': False, 'detail': str(exc)}

        if close_res.outcome == 'ALREADY_PAID':
            # Race! Customer may have paid right as close was sent -> enforce Query-as-Truth:
            # NEVER book paid_fen or trigger auto-refund on an unverified guessed amount.
            try:
                q = await adapter.query_order(out_trade_no)
            except Exception as exc:
                return {
                    'closed': False,
                    'late_paid': False,
                    'detail': f'close_order reported ALREADY_PAID but query_order failed: {exc}; staying in CLOSING for reconciler',
                }
            verified_paid_fen, paid_inferred = self._resolve_verified_paid_fen(adapter, closing, attempt, q)
            if q.state != 'PAID' or verified_paid_fen <= 0:
                return {
                    'closed': False,
                    'late_paid': False,
                    'detail': (
                        f'close_order reported ALREADY_PAID but query_order returned '
                        f'state={q.state!r}, paid_fen={q.paid_fen!r}; staying in CLOSING for reconciler'
                    ),
                }
            paid_at_ts = q.paid_at or time.time()
            await asyncio.to_thread(
                self._store.update_attempt,
                out_trade_no,
                status='PAID',
                provider_txn_id=q.provider_txn_id,
                paid_at=paid_at_ts,
            )
            close_late_updates: dict[str, Any] = {'paid_fen': verified_paid_fen}
            if closing.get('auto_fulfills_on_pay'):
                close_late_updates['driver_accepted_at'] = paid_at_ts
            late = await asyncio.to_thread(
                self._store.transition_order,
                closing['id'],
                expected_version=closing['version'],
                to_status='LATE_PAID',
                expected_from={'CLOSING'},
                updates=close_late_updates,
                actor='payment_gateway',
                event_type='LATE_PAYMENT_DETECTED_ON_CLOSE',
                detail={
                    'out_trade_no': out_trade_no,
                    'paid_fen': verified_paid_fen,
                    **({'paid_fen_inferred_from_order': True} if paid_inferred else {}),
                },
            )
            if late:
                await publish_order_update(late, provider)
            rf = await self._refunds.auto_refund(
                closing['id'],
                reason_code='LATE_PAYMENT_AFTER_CLOSE',
                reason_detail=f'Payment arrived during close ({reason})',
            )
            final_ord = await asyncio.to_thread(self._store.get_order, closing['id'])
            return {
                'closed': False,
                'late_paid': True,
                'status': (final_ord or {}).get('status', 'LATE_PAID'),
                'refund_result': rf,
            }

        if close_res.outcome in ('CLOSED', 'NOT_FOUND', 'CLOSED_UNREVOKED'):
            is_unrevoked = close_res.outcome == 'CLOSED_UNREVOKED'
            await asyncio.to_thread(
                self._store.update_attempt, out_trade_no, status='UNREVOKED' if is_unrevoked else 'CLOSED',
            )
            if abort_pending_changes:
                await asyncio.to_thread(self._store.abort_all_pending_changes, closing['id'])
            done = await asyncio.to_thread(
                self._store.transition_order,
                closing['id'],
                expected_version=closing['version'],
                to_status=terminal_on_closed,
                expected_from={'CLOSING'},
                actor=actor,
                event_type='ORDER_CLOSED_UNREVOKED' if is_unrevoked else 'ORDER_CLOSED',
                detail={'reason': reason, 'gateway_outcome': close_res.outcome, 'detail': close_res.detail},
            )
            if done:
                await publish_order_update(done, provider)
                await publish_order_closed(done['id'], terminal_on_closed)
            return {'closed': True, 'unrevoked': is_unrevoked, 'status': terminal_on_closed}

        return {'closed': False, 'detail': close_res.detail or close_res.outcome}

    async def handle_payment_hint(self, *, provider_id: str, out_trade_no: str, auto_dispatch: bool = True) -> dict[str, Any]:
        """Callback-as-Hint, Query-as-Truth: actively query gateway before crediting payment."""
        order = await asyncio.to_thread(self._store.get_order_by_out_trade_no, out_trade_no)
        if order is None:
            return {'ok': False, 'error': 'order_not_found', 'out_trade_no': out_trade_no}
        if order['provider_id'] != provider_id:
            return {'ok': False, 'error': 'provider_mismatch'}

        async with self._lock_for(order['id']):
            order = await asyncio.to_thread(self._store.get_order, order['id'])
            if order is None:
                return {'ok': False, 'error': 'order_not_found'}
            attempt = next((a for a in (order.get('attempts') or []) if a['out_trade_no'] == out_trade_no), None)
            if attempt is None:
                return {'ok': False, 'error': 'attempt_not_found'}

            # Idempotent short-circuit ONLY when THIS exact attempt was already marked PAID
            # AND the order has already consumed it (moved past unpaid/closing states), or when
            # this attempt was already refunded as a duplicate. Never short-circuit if the order
            # is still in AWAITING_PAYMENT/PENDING_CHANGE_CONFIRM/CLOSING/CANCELLED/EXPIRED/LATE_PAID
            # (e.g. after a CAS conflict or crash) so retries can finish booking or refunding!
            if attempt.get('status') in ('REFUNDED', 'REFUND_PENDING'):
                return {'ok': True, 'already_paid': True, 'idempotent': True, 'order': order}
            if attempt.get('status') == 'PAID':
                if order['status'] == 'LATE_PAID':
                    rf = await self._refunds.auto_refund(
                        order['id'],
                        reason_code='LATE_PAYMENT_AFTER_CLOSE',
                        reason_detail='Idempotent retry for LATE_PAID order refund',
                        out_trade_no=out_trade_no,
                    )
                    return {'ok': True, 'late_paid': True, 'refund_result': rf, 'order': order}
                if order['status'] not in (
                    'CREATING', 'AWAITING_PAYMENT', 'PENDING_CHANGE_CONFIRM', 'CLOSING', 'CANCELLED', 'EXPIRED',
                ):
                    return {'ok': True, 'already_paid': True, 'idempotent': True, 'order': order}

            adapter = await asyncio.to_thread(self._providers.get_adapter, provider_id, require_enabled=False)
            q = await adapter.query_order(out_trade_no)

            if q.state != 'PAID':
                if q.state == 'EXPIRED' and order['status'] == 'AWAITING_PAYMENT':
                    await self._close_order_at_gateway(
                        order, terminal_on_closed='EXPIRED', actor='reconciler', reason='gateway_expired',
                    )
                return {'ok': False, 'state': q.state, 'paid': False}

            # Strict financial assertions
            if q.out_trade_no != out_trade_no:
                raise OrderError('Gateway query out_trade_no mismatch', code='gateway_mismatch')
            verified_paid_fen, paid_fen_inferred = self._resolve_verified_paid_fen(adapter, order, attempt, q)
            if verified_paid_fen != int(attempt['amount_fen']):
                await asyncio.to_thread(
                    self._store.append_audit,
                    order['id'],
                    'PAID_AMOUNT_MISMATCH',
                    actor='security',
                    detail={'expected_fen': attempt['amount_fen'], 'actual_fen': verified_paid_fen},
                )
                raise OrderError(
                    f'实付金额不一致（预期 {attempt["amount_fen"]} 分，网关返回 {verified_paid_fen} 分），拒绝放行！',
                    code='amount_mismatch',
                )
            if str(q.currency or 'CNY').upper() != str(order['currency']).upper():
                raise OrderError('Currency mismatch from gateway query', code='currency_mismatch')

            provider = await asyncio.to_thread(self._providers.get_provider, provider_id)
            paid_at_ts = q.paid_at or time.time()

            # Normal path: order was awaiting payment (or awaiting voice change confirm — payment wins!)
            # Mark attempt PAID ONLY AFTER the order CAS transition succeeds so a lost CAS
            # (state_conflict) never leaves attempt='PAID' to short-circuit gateway retries.
            if order['status'] in ('AWAITING_PAYMENT', 'PENDING_CHANGE_CONFIRM'):
                paid_updates: dict[str, Any] = {'paid_fen': verified_paid_fen}
                # If vendor cloud auto-fulfills immediately on payment, mark driver_accepted_at now
                # so reconciler NEVER blind-refunds on a later `not_found`.
                if order.get('auto_fulfills_on_pay'):
                    paid_updates['driver_accepted_at'] = paid_at_ts
                paid_order = await asyncio.to_thread(
                    self._store.transition_order,
                    order['id'],
                    expected_version=order['version'],
                    to_status='PAID_QUEUED',
                    expected_from={'AWAITING_PAYMENT', 'PENDING_CHANGE_CONFIRM'},
                    updates=paid_updates,
                    actor='payment_gateway',
                    event_type='PAYMENT_VERIFIED',
                    detail={
                        'out_trade_no': out_trade_no,
                        'provider_txn_id': q.provider_txn_id,
                        'paid_fen': verified_paid_fen,
                        **({'paid_fen_inferred_from_order': True} if paid_fen_inferred else {}),
                    },
                )
                if paid_order is not None:
                    # Abort pending voice change proposals ONLY AFTER CAS wins so a lost CAS
                    # never leaves a PENDING_CHANGE_CONFIRM order with a stuck TV mask and no proposal.
                    await asyncio.to_thread(self._store.abort_all_pending_changes, order['id'])
                    await asyncio.to_thread(
                        self._store.update_attempt,
                        out_trade_no,
                        status='PAID',
                        provider_txn_id=q.provider_txn_id,
                        paid_at=paid_at_ts,
                    )
                    paid_order = await asyncio.to_thread(self._store.get_order, paid_order['id']) or paid_order
                    await publish_order_update(paid_order, provider)
                    if auto_dispatch:
                        self._dispatcher.schedule_dispatch(paid_order['id'])
                    return {'ok': True, 'paid': True, 'order': paid_order}
                # CAS conflict: reload fresh state. Only continue into LATE_PAID if a concurrent
                # close/cancel/expire moved the order there; NEVER fall through into
                # refund_duplicate_attempt for the primary attempt that just raced on CAS.
                order = await asyncio.to_thread(self._store.get_order, order['id']) or order
                if order['status'] not in ('CREATING', 'CLOSING', 'CANCELLED', 'EXPIRED'):
                    return {'ok': False, 'state_conflict': True, 'status': order['status'], 'order': order}

            # Race path: payment arrived while CREATING (unconfirmed crash) or AFTER close/cancel/expire
            # -> LATE_PAID + automatic full refund (never drops customer payment, never dispenses unconfirmed QR)
            if order['status'] in ('CREATING', 'CLOSING', 'CANCELLED', 'EXPIRED'):
                late_updates: dict[str, Any] = {'paid_fen': verified_paid_fen}
                if order.get('auto_fulfills_on_pay'):
                    late_updates['driver_accepted_at'] = paid_at_ts
                late = await asyncio.to_thread(
                    self._store.transition_order,
                    order['id'],
                    expected_version=order['version'],
                    to_status='LATE_PAID',
                    expected_from={'CREATING', 'CLOSING', 'CANCELLED', 'EXPIRED'},
                    updates=late_updates,
                    actor='payment_gateway',
                    event_type='LATE_PAYMENT_ARRIVED',
                    detail={
                        'out_trade_no': out_trade_no,
                        'provider_txn_id': q.provider_txn_id,
                        'paid_fen': verified_paid_fen,
                        **({'paid_fen_inferred_from_order': True} if paid_fen_inferred else {}),
                    },
                )
                if late is None:
                    fresh = await asyncio.to_thread(self._store.get_order, order['id']) or order
                    return {'ok': False, 'state_conflict': True, 'status': fresh['status'], 'order': fresh}
                await asyncio.to_thread(
                    self._store.update_attempt,
                    out_trade_no,
                    status='PAID',
                    provider_txn_id=q.provider_txn_id,
                    paid_at=paid_at_ts,
                )
                late = await asyncio.to_thread(self._store.get_order, late['id']) or late
                await publish_order_update(late, provider)
                rf = await self._refunds.auto_refund(
                    late['id'],
                    reason_code='LATE_PAYMENT_AFTER_CLOSE',
                    reason_detail='Payment arrived after order closed/expired',
                    out_trade_no=out_trade_no,
                )
                return {'ok': True, 'late_paid': True, 'refund_result': rf}

            # Guard against ever treating the primary paid attempt as a duplicate payment.
            active_otn = (order.get('active_attempt') or {}).get('out_trade_no')
            if active_otn and out_trade_no == active_otn and int(order.get('paid_fen') or 0) > 0:
                await asyncio.to_thread(
                    self._store.update_attempt,
                    out_trade_no,
                    status='PAID',
                    provider_txn_id=q.provider_txn_id,
                    paid_at=paid_at_ts,
                )
                return {'ok': True, 'idempotent_replay': True, 'order': order}

            # Any other post-payment/unexpected state with a genuinely distinct second out_trade_no:
            # NEVER silently keep a second/late payment — immediately refund THIS specific attempt!
            await asyncio.to_thread(
                self._store.update_attempt,
                out_trade_no,
                status='PAID',
                provider_txn_id=q.provider_txn_id,
                paid_at=paid_at_ts,
            )
            dup_rf = await self._refunds.refund_duplicate_attempt(
                order['id'],
                out_trade_no=out_trade_no,
                paid_fen=verified_paid_fen,
                reason_detail=f'Second/late payment arrived while order was in {order["status"]}',
            )
            return {'ok': True, 'late_paid': True, 'duplicate_payment': True, 'refund_result': dup_rf, 'order': order}

    async def handle_refund_hint(self, *, provider_id: str, out_refund_no: str) -> dict[str, Any]:
        """Callback-as-Hint, Query-as-Truth for refund webhooks."""
        rf = await asyncio.to_thread(self._store.get_refund, out_refund_no)
        if rf is None or rf['provider_id'] != provider_id:
            return {'ok': False, 'error': 'refund_not_found'}
        return await self._refunds.poll_pending_refund(rf['order_id'], out_refund_no)

    async def expire_order(self, order_id: str) -> dict[str, Any]:
        async with self._lock_for(order_id):
            order = await asyncio.to_thread(self._store.get_order, order_id)
            if order is None or order['status'] not in ('AWAITING_PAYMENT', 'PENDING_CHANGE_CONFIRM'):
                return {'closed': False, 'skipped': True}
            return await self._close_order_at_gateway(
                order, terminal_on_closed='EXPIRED', actor='reconciler', reason='ttl_expired',
            )

    async def recover_closing_order(self, order_id: str) -> dict[str, Any]:
        """Recover an order left in CLOSING after crash or transient gateway failure."""
        from commerce.display import publish_payment_alert

        async def _bump_closing_retry(cur_order: dict[str, Any], detail_msg: str) -> dict[str, Any]:
            attempts = int(cur_order.get('reconcile_attempts') or 0) + 1
            if attempts >= 5:
                manual = await asyncio.to_thread(
                    self._store.transition_order,
                    cur_order['id'],
                    expected_version=cur_order['version'],
                    to_status='MANUAL_REVIEW',
                    expected_from={'CLOSING'},
                    updates={'reconcile_attempts': attempts},
                    actor='reconciler',
                    event_type='CLOSING_RECONCILE_EXHAUSTED',
                    detail={'attempts': attempts, 'reason': detail_msg[:300]},
                )
                await publish_payment_alert(
                    'critical',
                    f'订单 {cur_order["id"]} 多次关单对账未收敛（{attempts}次），已转人工复核：{detail_msg[:200]}',
                    {'order_id': cur_order['id'], 'attempts': attempts},
                )
                if manual:
                    await publish_order_update(manual, provider)
                return {'ok': False, 'escalated': 'MANUAL_REVIEW', 'reason': detail_msg}
            await asyncio.to_thread(
                self._store.transition_order,
                cur_order['id'],
                expected_version=cur_order['version'],
                to_status='CLOSING',
                expected_from={'CLOSING'},
                updates={'reconcile_attempts': attempts},
                actor='reconciler',
                event_type='CLOSING_RETRY_PENDING',
                detail={'attempts': attempts, 'reason': detail_msg[:300]},
            )
            return {'ok': False, 'retrying': True, 'attempts': attempts, 'detail': detail_msg}

        async with self._lock_for(order_id):
            order = await asyncio.to_thread(self._store.get_order, order_id)
            if order is None or order['status'] != 'CLOSING':
                return {'ok': True, 'skipped': True}
            provider = await asyncio.to_thread(self._providers.get_provider, order['provider_id'])
            attempt = order.get('active_attempt')
            if not attempt:
                await asyncio.to_thread(self._store.abort_all_pending_changes, order['id'])
                terminal = 'EXPIRED' if time.time() >= float(order['expires_at']) else 'CANCELLED'
                done = await asyncio.to_thread(
                    self._store.transition_order,
                    order['id'], expected_version=order['version'], to_status=terminal,
                    expected_from={'CLOSING'}, actor='reconciler', event_type='CLOSING_RECOVERED',
                )
                if done:
                    await publish_order_update(done, provider)
                return {'ok': True, 'status': terminal}

            out_trade_no = attempt['out_trade_no']
            adapter = await asyncio.to_thread(self._providers.get_adapter, order['provider_id'], require_enabled=False)
            q = await adapter.query_order(out_trade_no)
            if q.state == 'PAID':
                # Enforce the exact same financial assertions as handle_payment_hint (and support
                # driver_hosted `paid_fen_unreported` via `_resolve_verified_paid_fen`).
                verified_paid_fen, paid_inferred = self._resolve_verified_paid_fen(adapter, order, attempt, q)
                q_currency = str(q.currency or 'CNY').upper()
                ord_currency = str(order['currency']).upper()
                mismatch_reason = ''
                if q.out_trade_no != out_trade_no:
                    mismatch_reason = f'out_trade_no mismatch (expected {out_trade_no}, got {q.out_trade_no})'
                elif verified_paid_fen <= 0 or verified_paid_fen != int(attempt['amount_fen']):
                    mismatch_reason = f'amount mismatch (expected {attempt["amount_fen"]} fen, got {verified_paid_fen} fen)'
                elif q_currency != ord_currency:
                    mismatch_reason = f'currency mismatch (expected {ord_currency}, got {q_currency})'
                if mismatch_reason:
                    await asyncio.to_thread(
                        self._store.append_audit,
                        order['id'],
                        'CLOSING_PAYMENT_MISMATCH',
                        actor='security',
                        detail={
                            'out_trade_no': out_trade_no,
                            'expected_fen': attempt['amount_fen'],
                            'actual_fen': verified_paid_fen,
                            'expected_currency': ord_currency,
                            'actual_currency': q_currency,
                            'reason': mismatch_reason,
                        },
                    )
                    manual = await asyncio.to_thread(
                        self._store.transition_order,
                        order['id'],
                        expected_version=order['version'],
                        to_status='MANUAL_REVIEW',
                        expected_from={'CLOSING'},
                        actor='security',
                        event_type='CLOSING_PAYMENT_MISMATCH_ESCALATED',
                        detail={'reason': mismatch_reason},
                    )
                    await publish_payment_alert(
                        'critical',
                        f'关单恢复发现支付核验不一致（订单 {order["id"]}：{mismatch_reason}），已转人工复核',
                        {'order_id': order['id'], 'out_trade_no': out_trade_no, 'reason': mismatch_reason},
                    )
                    if manual:
                        await publish_order_update(manual, provider)
                    return {'ok': False, 'escalated': 'MANUAL_REVIEW', 'reason': mismatch_reason}

                paid_at_ts = q.paid_at or time.time()
                await asyncio.to_thread(self._store.abort_all_pending_changes, order['id'])
                late_updates: dict[str, Any] = {'paid_fen': verified_paid_fen}
                if order.get('auto_fulfills_on_pay'):
                    late_updates['driver_accepted_at'] = paid_at_ts
                late = await asyncio.to_thread(
                    self._store.transition_order,
                    order['id'],
                    expected_version=order['version'],
                    to_status='LATE_PAID',
                    expected_from={'CLOSING'},
                    updates=late_updates,
                    actor='reconciler',
                    event_type='CLOSING_RECOVERED_LATE_PAID',
                    detail={
                        'out_trade_no': out_trade_no,
                        'paid_fen': verified_paid_fen,
                        **({'paid_fen_inferred_from_order': True} if paid_inferred else {}),
                    },
                )
                if late is None:
                    return await _bump_closing_retry(order, 'CAS conflict transitioning CLOSING -> LATE_PAID')
                await asyncio.to_thread(
                    self._store.update_attempt, out_trade_no, status='PAID',
                    provider_txn_id=q.provider_txn_id, paid_at=paid_at_ts,
                )
                late = await asyncio.to_thread(self._store.get_order, late['id']) or late
                await publish_order_update(late, provider)
                rf = await self._refunds.auto_refund(
                    order['id'], reason_code='LATE_PAYMENT_AFTER_CLOSE',
                    reason_detail='Recovered PAID attempt on CLOSING order',
                    out_trade_no=out_trade_no,
                )
                return {'ok': True, 'late_paid': True, 'refund_result': rf}

            if q.state in ('CLOSED', 'EXPIRED', 'NOTPAY', 'NOT_FOUND'):
                await asyncio.to_thread(self._store.update_attempt, out_trade_no, status='CLOSED')
                await asyncio.to_thread(self._store.abort_all_pending_changes, order['id'])
                terminal = 'EXPIRED' if time.time() >= float(order['expires_at']) else 'CANCELLED'
                done = await asyncio.to_thread(
                    self._store.transition_order,
                    order['id'], expected_version=order['version'], to_status=terminal,
                    expected_from={'CLOSING'}, actor='reconciler', event_type='CLOSING_RECOVERED',
                )
                if done:
                    await publish_order_update(done, provider)
                    await publish_order_closed(done['id'], terminal)
                return {'ok': True, 'status': terminal}

            # Still OPEN/UNKNOWN at gateway: retry close_order (bounded by reconcile_attempts)
            close_res = await adapter.close_order(out_trade_no)
            if close_res.outcome in ('CLOSED', 'NOT_FOUND', 'CLOSED_UNREVOKED'):
                is_unrevoked = close_res.outcome == 'CLOSED_UNREVOKED'
                await asyncio.to_thread(
                    self._store.update_attempt,
                    out_trade_no,
                    status='UNREVOKED' if is_unrevoked else 'CLOSED',
                )
                await asyncio.to_thread(self._store.abort_all_pending_changes, order['id'])
                terminal = 'EXPIRED' if time.time() >= float(order['expires_at']) else 'CANCELLED'
                done = await asyncio.to_thread(
                    self._store.transition_order,
                    order['id'], expected_version=order['version'], to_status=terminal,
                    expected_from={'CLOSING'}, actor='reconciler',
                    event_type='CLOSING_RETRY_UNREVOKED' if is_unrevoked else 'CLOSING_RETRY_SUCCEEDED',
                )
                if done:
                    await publish_order_update(done, provider)
                    await publish_order_closed(done['id'], terminal)
                return {'ok': True, 'unrevoked': is_unrevoked, 'status': terminal}
            return await _bump_closing_retry(
                order, f'close_order outcome={close_res.outcome}: {close_res.detail}',
            )

    async def ingest_external_order(
        self,
        *,
        provider_id: str,
        payload: dict[str, Any],
        auto_dispatch: bool = True,
    ) -> dict[str, Any]:
        """Accept a signature-verified externally paid order (mini-program / POS) into shared FIFO queue."""
        ext_id = str(payload.get('external_order_id') or '').strip()
        if not ext_id:
            raise OrderError('external_order_id is required', code='bad_payload')

        # Idempotent deduplication by (provider_id, external_order_id)
        existing = await asyncio.to_thread(self._store.get_order_by_external_id, provider_id, ext_id)
        if existing is not None:
            return {'ok': True, 'idempotent_replay': True, 'order': existing}

        raw_items = payload.get('items') or []
        if not isinstance(raw_items, list) or not raw_items:
            raise OrderError('External order must contain non-empty items', code='bad_payload')

        # Resolve external SKUs -> local (mcp_id, tool_name, sku_id) via sku_mappings
        mapped_target: tuple[str, str] | None = None
        local_items_for_quote: list[dict[str, Any]] = []
        ext_unit_price_by_sku: dict[str, int] = {}
        expected_qty_by_sku: dict[str, int] = {}
        for idx, it in enumerate(raw_items):
            if not isinstance(it, dict):
                raise OrderError(f'Invalid external item at index {idx}', code='bad_payload')
            ext_sku = str(it.get('external_sku') or it.get('sku_id') or '').strip()
            qty = int(it.get('qty') or it.get('count') or 1)
            unit_fen = int(it.get('unit_price_fen') or 0)
            if not ext_sku or qty < 1 or qty > 50 or unit_fen <= 0:
                raise OrderError(f'Invalid external item at index {idx}', code='bad_payload')
            mapping = await asyncio.to_thread(self._store.get_sku_mapping, provider_id, ext_sku)
            if mapping is None:
                raise OrderError(f'Unmapped external SKU: {ext_sku}', code='unmapped_sku')
            tgt = (mapping['mcp_id'], mapping['tool_name'])
            if mapped_target is None:
                mapped_target = tgt
            elif mapped_target != tgt:
                raise OrderError('Single external order cannot span multiple target tools', code='mixed_targets')
            sku_id = str(mapping['sku_id'])
            if sku_id in ext_unit_price_by_sku and ext_unit_price_by_sku[sku_id] != unit_fen:
                raise OrderError(f'Conflicting unit_price_fen for mapped SKU {sku_id}', code='bad_payload')
            ext_unit_price_by_sku[sku_id] = unit_fen
            expected_qty_by_sku[sku_id] = expected_qty_by_sku.get(sku_id, 0) + qty
            local_items_for_quote.append({'sku_id': sku_id, 'qty': qty, 'count': qty})

        if mapped_target is None:
            raise OrderError('External order did not resolve to any mapped target tool', code='bad_payload')
        mcp_id, tool_name = mapped_target

        # Enforce Core circuit breaker, queue cap, and price policy guardrails on external OMS orders!
        breaker = await asyncio.to_thread(self._store.get_circuit_breaker, mcp_id, tool_name)
        if breaker.get('paused'):
            raise OrderError(
                f'Target tool "{tool_name}" paused by refund circuit breaker: {breaker.get("reason")}',
                code='circuit_breaker_paused',
            )
        # Enforce Core-controlled queue cap (strictest / minimum cap across all cashier cards wired
        # to this target, or Core constant; NEVER read queue limit from the inbound request body).
        from commerce.gate import cashier_bindings_from_layout, cashier_card_config

        def _resolve_ext_queue_cap() -> int:
            bound_cids = cashier_bindings_from_layout()['target_to_cashiers'].get((mcp_id, tool_name)) or []
            return (
                min(max(1, int(cashier_card_config(cid).get('max_queued_paid_orders') or 5)) for cid in bound_cids)
                if bound_cids
                else 20
            )

        max_queued = await asyncio.to_thread(_resolve_ext_queue_cap)
        queued_cnt = await asyncio.to_thread(self._store.count_queued_paid_orders, mcp_id, tool_name)
        if queued_cnt >= max_queued:
            raise OrderError('Target fulfillment queue is full', code='queue_full')

        policy = await asyncio.to_thread(self._store.get_price_policy, mcp_id, tool_name)
        for sku_id, unit_fen in ext_unit_price_by_sku.items():
            if unit_fen < int(policy['min_unit_price_fen']) or unit_fen > int(policy['max_unit_price_fen']):
                raise OrderError(
                    f'External SKU {sku_id} unit_price_fen={unit_fen} out of Core policy bounds '
                    f'[{policy["min_unit_price_fen"]}, {policy["max_unit_price_fen"]}]',
                    code='price_out_of_bounds',
                )
            entry = await asyncio.to_thread(self._store.get_price_entry, mcp_id, tool_name, sku_id)
            # Fail-Closed: mirror price_quoted_items — unpriced or disabled SKUs are never dispensed,
            # and external OMS unit_price_fen must match Core's authoritative shelf price (coupon
            # discounts are carried separately in order-level paid_fen, still bounded by min_order_floor).
            if entry is None or entry.get('unit_price_fen') is None:
                raise OrderError(f'Mapped SKU {sku_id} is unpriced in Core pricebook', code='unpriced_sku')
            if not entry.get('enabled', True):
                raise OrderError(f'Mapped SKU {sku_id} is disabled in Core pricebook', code='sku_disabled')
            if int(unit_fen) != int(entry['unit_price_fen']):
                raise OrderError(
                    f'External SKU {sku_id} unit_price_fen={unit_fen} does not match Core shelf price '
                    f'{entry["unit_price_fen"]}',
                    code='price_mismatch',
                )

        payable_spec, target_action = await asyncio.to_thread(
            self._validate_target_action,
            mcp_id,
            tool_name,
            str(payload.get('target_action') or '').strip() or None,
            allow_default_fallback=True,
        )
        quote_action = str(payable_spec.get('quote_action') or 'quote')

        quote_params = {'items': local_items_for_quote}

        # Run driver quote using the tool's declared quote_action
        quote_res = await self._call_driver(mcp_id, tool_name, {
            'action': quote_action,
            'target_action': target_action,
            'params': quote_params,
        })
        if not isinstance(quote_res, dict) or quote_res.get('error') or quote_res.get('ok') is False:
            raise OrderError(str((quote_res or {}).get('error') or 'Target device unavailable'), code='device_unavailable')

        quoted_items = quote_res.get('items') or []
        canonical_request = quote_res.get('canonical_request') or {}
        machine_ref = str(quote_res.get('machine_ref') or f'{mcp_id}:{tool_name}')
        spec_currency = str(payable_spec.get('currency') or 'CNY').strip().upper()
        req_currency = str(payload.get('currency') or '').strip().upper()
        if req_currency and req_currency != spec_currency:
            raise OrderError(
                f'External order currency {req_currency!r} does not match target tool currency {spec_currency!r}',
                code='currency_mismatch',
            )
        currency = spec_currency
        paid_fen = int(payload.get('paid_fen') or 0)

        # Match external prices strictly by sku_id (never list index) and verify exact qty parity!
        quoted_qty_by_sku: dict[str, int] = {}
        priced_items = []
        computed_total = 0
        for idx, qit in enumerate(quoted_items):
            sku_id = str(qit.get('sku_id') or '').strip()
            qty = int(qit.get('qty') or 1)
            if sku_id not in ext_unit_price_by_sku or qty < 1:
                raise OrderError(f'Driver quote returned unexpected SKU {sku_id!r}', code='quote_item_mismatch')
            quoted_qty_by_sku[sku_id] = quoted_qty_by_sku.get(sku_id, 0) + qty
            unit_fen = ext_unit_price_by_sku[sku_id]
            subtotal = unit_fen * qty
            computed_total += subtotal
            priced_items.append({
                'item_key': str(qit.get('item_key') or f'item_{idx}'),
                'sku_id': sku_id,
                'name': str(qit.get('name') or ''),
                'qty': qty,
                'list_price_fen': unit_fen,
                'unit_price_fen': unit_fen,
                'subtotal_fen': subtotal,
                'allocated_paid_fen': subtotal,
                'spec': dict(qit.get('spec') or {}),
            })
        if quoted_qty_by_sku != expected_qty_by_sku:
            raise OrderError(
                f'Driver quote quantities {quoted_qty_by_sku} do not match external order {expected_qty_by_sku}',
                code='quote_item_mismatch',
            )
        if paid_fen <= 0:
            paid_fen = computed_total
        if paid_fen > int(policy['max_order_total_fen']) or computed_total > int(policy['max_order_total_fen']):
            raise OrderError(
                f'External order total ({max(paid_fen, computed_total)} fen) exceeds Core policy '
                f'max_order_total_fen ({policy["max_order_total_fen"]} fen)',
                code='order_total_exceeded',
            )
        unit_floor = sum(int(policy['min_unit_price_fen']) * q for q in quoted_qty_by_sku.values())
        pct_floor = (computed_total * (100 - EXTERNAL_OMS_MAX_DISCOUNT_PCT) + 99) // 100
        min_order_floor = max(unit_floor, pct_floor)
        if paid_fen < min_order_floor:
            raise OrderError(
                f'External order paid_fen ({paid_fen}) is below Core policy minimum floor ({min_order_floor} fen; '
                f'max discount {EXTERNAL_OMS_MAX_DISCOUNT_PCT}% of shelf total {computed_total} fen)',
                code='price_out_of_bounds',
            )
        if paid_fen != computed_total:
            # Proportionally allocate paid_fen across items if external OMS applied coupons/discounts,
            # guaranteeing every item receives >= 1 fen so partial-item refunds can never round to 0.
            _allocate_paid_fen_with_floor(
                priced_items,
                paid_fen,
                error_label='External order',
                error_code='price_out_of_bounds',
            )

        quote_hash = compute_quote_hash(
            currency=currency,
            machine_ref=machine_ref,
            items_priced=priced_items,
            total_fen=paid_fen,
            canonical_request=canonical_request,
        )
        order_id = f'ord_{time.strftime("%Y%m%d")}_{uuid.uuid4().hex[:8]}'
        # Always allocate monotonic display_code from Core's sequence so external OMS pickup codes
        # can never collide with in-flight store pickup numbers; preserve external pickup_code in audit.
        display_code = await asyncio.to_thread(self._store.next_display_code)
        external_pickup_code = str(payload.get('pickup_code') or '').strip()
        now = time.time()

        try:
            saved = await asyncio.to_thread(
                self._store.create_order_with_attempt,
                order={
                    'id': order_id,
                    'status': 'PAID_QUEUED',
                    'cashier_card_id': f'external:{provider_id}',
                    'provider_id': provider_id,
                    'mcp_id': mcp_id,
                    'tool_name': tool_name,
                    'target_action': target_action,
                    'currency': currency,
                    'total_fen': paid_fen,
                    'paid_fen': paid_fen,
                    'quote_hash': quote_hash,
                    'machine_ref': machine_ref,
                    'canonical_request': canonical_request,
                    'display_code': display_code,
                    'origin_channel': f'external_oms:{provider_id}',
                    'external_order_id': ext_id,
                    'expires_at': now + 600,
                },
                items=[{'id': f'{order_id}_{it["item_key"]}', **it} for it in priced_items],
                attempt=None,
                actor=f'external_oms:{provider_id}',
            )
        except sqlite3.IntegrityError:
            # Concurrent retry won the unique (provider_id, external_order_id) index race:
            # return the winner idempotently instead of surfacing a 500.
            existing = await asyncio.to_thread(self._store.get_order_by_external_id, provider_id, ext_id)
            if existing is not None:
                return {'ok': True, 'idempotent': True, 'order': existing}
            raise
        if external_pickup_code:
            await asyncio.to_thread(
                self._store.append_audit,
                saved['id'],
                'EXTERNAL_PICKUP_CODE_RECORDED',
                actor=f'external_oms:{provider_id}',
                detail={'external_pickup_code': external_pickup_code, 'display_code': display_code},
            )
        provider = await asyncio.to_thread(self._providers.get_provider, provider_id)
        await publish_order_update(saved, provider)
        if auto_dispatch:
            self._dispatcher.schedule_dispatch(saved['id'])
        return {'ok': True, 'order': saved}

    async def get_order_status(
        self, order_id: str | None = None, *, cashier_card_id: str | None = None,
    ) -> dict[str, Any]:
        if order_id:
            order = await asyncio.to_thread(self._store.get_order, order_id)
            if order is None:
                return {'ok': False, 'error': f'未找到订单 {order_id}'}
            if cashier_card_id and order.get('cashier_card_id') != cashier_card_id:
                return {'ok': False, 'error': '不允许跨收银台卡片查询其他收银台的订单。'}
            provider = await asyncio.to_thread(self._providers.get_provider, order['provider_id'])
            return {'ok': True, 'order': build_order_view(order, provider)}
        active = await asyncio.to_thread(
            self._store.list_active_orders, 10, cashier_card_id=cashier_card_id,
        )
        views = []
        for o in active:
            p = await asyncio.to_thread(self._providers.get_provider, o['provider_id'])
            views.append(build_order_view(o, p))
        return {'ok': True, 'active_count': len(views), 'orders': views}


order_engine = OrderEngine()
