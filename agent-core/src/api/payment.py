"""REST API for payment providers, unified pricing, orders, refunds, webhooks, and external OMS.

All mutating operator endpoints enforce `require_browser` (ACCESS_TOKEN fail-closed).
All synchronous SQLite calls are dispatched off the event loop via `asyncio.to_thread`.
"""

from __future__ import annotations

import asyncio
from typing import Any

import fastapi
from pydantic import BaseModel, Field

from api.skill_execution import require_browser
from commerce.display import build_order_view
from commerce.fsm import OrderError, order_engine
from commerce.gate import parse_payable_spec
from commerce.grant import grant_issuer
from commerce.pricing import PricingError, pricing_service
from commerce.reconciler import order_reconciler
from commerce.refund import RefundError, refund_engine
from commerce.store import commerce_store
from payment.adapter import ProviderConfigError, ProviderOperationError, is_mock_payment_allowed
from payment.adapters.external_oms import ExternalOmsAdapter
from payment.adapters.mock import MockPaymentAdapter
from payment.manager import payment_manager

router = fastapi.APIRouter(tags=['payment'])


# ── Models ───────────────────────────────────────────────────────────────────

class AddProviderReq(BaseModel):
    id: str
    provider_type: str
    display_name: str
    merchant_display_name: str
    config: dict[str, Any] = Field(default_factory=dict)
    secrets: dict[str, str] = Field(default_factory=dict)
    risk_limits: dict[str, Any] | None = None
    enabled: bool = True
    is_default: bool = False


class UpdateProviderReq(BaseModel):
    display_name: str | None = None
    merchant_display_name: str | None = None
    config: dict[str, Any] | None = None
    secrets: dict[str, str] | None = None
    risk_limits: dict[str, Any] | None = None
    enabled: bool | None = None
    is_default: bool | None = None


class ToggleProviderReq(BaseModel):
    enabled: bool


class SetPriceReq(BaseModel):
    unit_price_fen: int
    display_name: str | None = None
    currency: str = 'CNY'
    enabled: bool | None = None
    reason: str = ''
    confirm_large_drop: bool = False


class SetPolicyReq(BaseModel):
    payment_mode: str = 'required'
    min_unit_price_fen: int = 100
    max_unit_price_fen: int = 50000
    max_order_total_fen: int = 100000


class SkuMappingReq(BaseModel):
    external_sku: str
    mcp_id: str
    tool_name: str
    sku_id: str
    display_name: str = ''


class ManualRefundReq(BaseModel):
    reason: str
    item_keys: list[str] | None = None
    amount_fen: int | None = None
    operator_note: str = ''
    out_refund_no: str | None = None


# ── Providers ────────────────────────────────────────────────────────────────

@router.get('/payment/providers/schemas')
async def get_provider_schemas():
    return {
        'schemas': payment_manager.list_schemas(),
        'mock_allowed': is_mock_payment_allowed(),
    }


@router.get('/payment/grant-info')
async def get_grant_info():
    info = await asyncio.to_thread(grant_issuer.public_info)
    out: dict[str, Any] = {'alg': info.get('alg', 'ed25519')}
    if 'public_key_b64' in info:
        out['public_key_b64'] = info['public_key_b64']
    if 'hmac_key_configured' in info:
        out['hmac_key_configured'] = bool(info['hmac_key_configured'])
    return out


@router.get('/payment/providers')
async def list_providers():
    providers = await asyncio.to_thread(payment_manager.list_providers)
    return {'providers': providers, 'mock_allowed': is_mock_payment_allowed()}


@router.post('/payment/providers')
async def add_provider(req: AddProviderReq, request: fastapi.Request):
    require_browser(request)
    try:
        item = await asyncio.to_thread(
            payment_manager.add_provider,
            provider_id=req.id,
            provider_type=req.provider_type,
            display_name=req.display_name,
            merchant_display_name=req.merchant_display_name,
            config=req.config,
            secrets=req.secrets,
            risk_limits=req.risk_limits,
            enabled=req.enabled,
            is_default=req.is_default,
        )
    except ProviderConfigError as exc:
        raise fastapi.HTTPException(400, str(exc)) from exc
    return {'provider': item}


@router.put('/payment/providers/{provider_id}')
async def update_provider(provider_id: str, req: UpdateProviderReq, request: fastapi.Request):
    require_browser(request)
    try:
        item = await asyncio.to_thread(
            payment_manager.update_provider,
            provider_id,
            display_name=req.display_name,
            merchant_display_name=req.merchant_display_name,
            config=req.config,
            secrets=req.secrets,
            risk_limits=req.risk_limits,
            enabled=req.enabled,
            is_default=req.is_default,
        )
    except KeyError as exc:
        raise fastapi.HTTPException(404, str(exc)) from exc
    except ProviderConfigError as exc:
        raise fastapi.HTTPException(400, str(exc)) from exc
    return {'provider': item}


@router.delete('/payment/providers/{provider_id}')
async def delete_provider(provider_id: str, request: fastapi.Request):
    require_browser(request)
    try:
        await asyncio.to_thread(payment_manager.delete_provider, provider_id)
    except KeyError as exc:
        raise fastapi.HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise fastapi.HTTPException(409, str(exc)) from exc
    return {'deleted': provider_id}


@router.post('/payment/providers/{provider_id}/test')
async def test_provider(provider_id: str, request: fastapi.Request):
    require_browser(request)
    try:
        res = await payment_manager.test_provider(provider_id)
    except ProviderConfigError as exc:
        raise fastapi.HTTPException(400, str(exc)) from exc
    return {'ok': res.ok, 'message': res.message, 'details': res.details}


@router.post('/payment/providers/{provider_id}/toggle')
async def toggle_provider(provider_id: str, req: ToggleProviderReq, request: fastapi.Request):
    require_browser(request)
    try:
        item = await asyncio.to_thread(payment_manager.update_provider, provider_id, enabled=req.enabled)
    except KeyError as exc:
        raise fastapi.HTTPException(404, str(exc)) from exc
    except ProviderConfigError as exc:
        raise fastapi.HTTPException(400, str(exc)) from exc
    return {'provider': item}


# ── Unified Pricing ──────────────────────────────────────────────────────────

def _discover_payable_tools_sync(policies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sync helper run off the event loop to inspect persisted MCP configs + live registry."""
    import config
    import mcp_client
    from commerce.gate import get_payable_spec_for_tool

    policy_by_key = {(p['mcp_id'], p['tool_name']): p for p in policies}
    payable_tools: list[dict[str, Any]] = []
    for m in config.main.get('services', {}).get('mcp', []) or []:
        mid = m.get('id', '')
        for t in m.get('tools', []) or []:
            if not isinstance(t, dict):
                continue
            tname = t.get('name', '')
            spec = get_payable_spec_for_tool(mid, tname, registry=mcp_client.registry) or parse_payable_spec(t.get('inputSchema'))
            if spec and not spec.get('malformed'):
                pol = policy_by_key.get((mid, tname)) or commerce_store.default_price_policy(mid, tname)
                payable_tools.append({
                    'mcp_id': mid,
                    'mcp_name': m.get('name', mid),
                    'tool_name': tname,
                    'currency': spec.get('currency', 'CNY'),
                    'actions': spec.get('actions', []),
                    'policy': pol,
                })
    return payable_tools


def _collect_online_payable_sync_targets() -> list[tuple[str, str, str]]:
    """Sync helper run off the event loop to list online payable tools for catalog sync."""
    import config
    import mcp_client
    from commerce.gate import get_payable_spec_for_tool

    targets: list[tuple[str, str, str]] = []
    for m in config.main.get('services', {}).get('mcp', []) or []:
        mid = m.get('id', '')
        if not (mcp_client.registry.get(mid) or {}).get('online'):
            continue
        for t in m.get('tools', []) or []:
            if not isinstance(t, dict):
                continue
            tname = t.get('name', '')
            spec = get_payable_spec_for_tool(mid, tname, registry=mcp_client.registry) or parse_payable_spec(t.get('inputSchema'))
            if not spec or spec.get('malformed'):
                continue
            targets.append((mid, tname, str(spec.get('catalog_action') or 'catalog')))
    return targets


@router.get('/payment/prices')
async def list_prices(mcp_id: str | None = None, tool_name: str | None = None):
    prices = await asyncio.to_thread(commerce_store.list_prices, mcp_id, tool_name)
    policies = await asyncio.to_thread(commerce_store.list_price_policies)
    audit = await asyncio.to_thread(commerce_store.list_price_audit, 30)
    payable_tools = await asyncio.to_thread(_discover_payable_tools_sync, policies)

    return {
        'prices': prices,
        'policies': policies,
        'payable_tools': payable_tools,
        'audit': audit,
    }


@router.post('/payment/prices/sync')
async def sync_prices(request: fastapi.Request):
    require_browser(request)
    targets = await asyncio.to_thread(_collect_online_payable_sync_targets)
    synced: list[dict[str, Any]] = []
    for mid, tname, catalog_action in targets:
        items = await pricing_service.sync_catalog_for_tool(
            mid, tname, catalog_action=catalog_action,
        )
        synced.append({'mcp_id': mid, 'tool_name': tname, 'count': len(items)})
    return {'synced': synced}


@router.put('/payment/prices/{mcp_id}/{tool_name}/{sku_id}')
async def set_sku_price(
    mcp_id: str, tool_name: str, sku_id: str, req: SetPriceReq, request: fastapi.Request
):
    require_browser(request)
    try:
        entry = await asyncio.to_thread(
            pricing_service.set_price,
            mcp_id=mcp_id,
            tool_name=tool_name,
            sku_id=sku_id,
            unit_price_fen=req.unit_price_fen,
            display_name=req.display_name,
            currency=req.currency,
            enabled=req.enabled,
            actor='operator',
            reason=req.reason,
            confirm_large_drop=req.confirm_large_drop,
        )
    except PricingError as exc:
        status = 409 if exc.code == 'confirm_large_drop_required' else 400
        raise fastapi.HTTPException(status, {'code': exc.code, 'message': str(exc), **exc.details}) from exc
    return {'price': entry}


@router.put('/payment/prices/policy/{mcp_id}/{tool_name}')
async def set_price_policy(mcp_id: str, tool_name: str, req: SetPolicyReq, request: fastapi.Request):
    require_browser(request)
    try:
        policy = await asyncio.to_thread(
            pricing_service.set_policy,
            mcp_id=mcp_id,
            tool_name=tool_name,
            payment_mode=req.payment_mode,
            min_unit_price_fen=req.min_unit_price_fen,
            max_unit_price_fen=req.max_unit_price_fen,
            max_order_total_fen=req.max_order_total_fen,
        )
    except PricingError as exc:
        raise fastapi.HTTPException(400, str(exc)) from exc
    return {'policy': policy}


@router.get('/payment/sku-mappings/{provider_id}')
async def list_sku_mappings(provider_id: str):
    rows = await asyncio.to_thread(commerce_store.list_sku_mappings, provider_id)
    return {'mappings': rows}


@router.put('/payment/sku-mappings/{provider_id}')
async def upsert_sku_mapping(provider_id: str, req: SkuMappingReq, request: fastapi.Request):
    require_browser(request)
    row = await asyncio.to_thread(
        commerce_store.upsert_sku_mapping,
        provider_id=provider_id,
        external_sku=req.external_sku,
        mcp_id=req.mcp_id,
        tool_name=req.tool_name,
        sku_id=req.sku_id,
        display_name=req.display_name,
    )
    return {'mapping': row}


# ── Webhooks & External OMS Inbound (Signature-Authenticated) ────────────────

# Bounded counter for repeated state_conflict webhook retries per out_trade_no so a
# permanently conflicted order (e.g. NEEDS_RECONCILIATION) promotes to alert+ACK instead of infinite 503s.
_webhook_conflict_counts: dict[str, int] = {}
_MAX_WEBHOOK_CONFLICT_RETRIES = 5


@router.post('/payment/webhook/{provider_id}')
async def payment_webhook(provider_id: str, request: fastapi.Request):
    raw_body = await request.body()
    headers = dict(request.headers)
    try:
        # Intentionally pass require_enabled=False: disabling a provider stops NEW checkouts,
        # but already-issued QRs can still settle at WeChat/Alipay moments later — dropping signed
        # callbacks for existing orders would silently lose customer payments instead of fulfilling
        # or refunding them. (By contrast, /api/commerce/external/*/orders creates NEW orders and
        # rejects disabled providers.)
        adapter = await asyncio.to_thread(payment_manager.get_adapter, provider_id, require_enabled=False)
    except ProviderConfigError as exc:
        # Flat 403 before signature verification so unauthenticated callers cannot enumerate provider IDs.
        raise fastapi.HTTPException(403, 'Webhook authentication failed') from exc
    # Never let the signature-authenticated webhook auth exemption cover unsigned dev Mock providers.
    if adapter.provider_type == 'mock':
        require_browser(request)
    try:
        ev = await adapter.verify_webhook(headers=headers, raw_body=raw_body)
    except ProviderOperationError as exc:
        raise fastapi.HTTPException(403, str(exc)) from exc

    res: dict[str, Any] | None = None
    retryable_unresolved = False
    _PERMANENT_UNMATCHED_ERRORS = frozenset({
        'order_not_found', 'provider_mismatch', 'attempt_not_found', 'refund_not_found',
    })
    if ev.event_type == 'PAYMENT' and ev.out_trade_no:
        try:
            res = await order_engine.handle_payment_hint(provider_id=provider_id, out_trade_no=ev.out_trade_no)
        except OrderError as exc:
            if exc.code in ('amount_mismatch', 'currency_mismatch', 'gateway_mismatch'):
                # Permanent financial mismatch: alert operators immediately and ACK so the
                # gateway does not spin in a silent retry loop forever.
                from commerce.display import publish_payment_alert
                await publish_payment_alert(
                    'critical',
                    f'支付回调触发资金校验异常（{exc.code}, provider={provider_id}, out_trade_no={ev.out_trade_no}）：{exc}',
                    {'provider_id': provider_id, 'out_trade_no': ev.out_trade_no, 'code': exc.code, 'error': str(exc)},
                )
                res = {'ok': False, 'mismatch': True, 'code': exc.code, 'error': str(exc)}
            else:
                raise fastapi.HTTPException(400, str(exc)) from exc
        except (ProviderOperationError, ProviderConfigError, RefundError) as exc:
            # Gateway query hiccup or refund-side error: never escape as an opaque 500 that breaks
            # WeChat/Alipay retry protocol; alert and return protocol-exact 503 non-ACK.
            from commerce.display import publish_payment_alert
            await publish_payment_alert(
                'warning',
                f'支付回调处理异常将由网关重试（provider={provider_id}, out_trade_no={ev.out_trade_no}）：{exc}',
                {'provider_id': provider_id, 'out_trade_no': ev.out_trade_no, 'error': str(exc)},
            )
            res = {'ok': False, 'error': type(exc).__name__, 'detail': str(exc)}
            retryable_unresolved = True
        else:
            if bool((res or {}).get('ok')):
                _webhook_conflict_counts.pop(ev.out_trade_no, None)
            else:
                err_code = str((res or {}).get('error') or '')
                if err_code in _PERMANENT_UNMATCHED_ERRORS:
                    # Permanent unmatched notification (Core has no record of this out_trade_no):
                    # alert operators and ACK so the gateway does not retry indefinitely.
                    from commerce.display import publish_payment_alert
                    await publish_payment_alert(
                        'warning',
                        f'收到未匹配本地订单的支付回调（provider={provider_id}, out_trade_no={ev.out_trade_no}, reason={err_code}）',
                        {'provider_id': provider_id, 'out_trade_no': ev.out_trade_no, 'error': err_code},
                    )
                elif bool((res or {}).get('state_conflict')):
                    # Refresh insertion order on hit (LRU) so the 512-entry cap always evicts
                    # the stalest out_trade_no rather than an actively retrying order.
                    cnt = _webhook_conflict_counts.pop(ev.out_trade_no, 0) + 1
                    _webhook_conflict_counts[ev.out_trade_no] = cnt
                    while len(_webhook_conflict_counts) > 512:
                        _webhook_conflict_counts.pop(next(iter(_webhook_conflict_counts)), None)
                    if cnt > _MAX_WEBHOOK_CONFLICT_RETRIES:
                        _webhook_conflict_counts.pop(ev.out_trade_no, None)
                        from commerce.display import publish_payment_alert
                        await publish_payment_alert(
                            'warning',
                            f'支付回调持续状态冲突已转人工关注（out_trade_no={ev.out_trade_no}, status={(res or {}).get("status")}）',
                            {'provider_id': provider_id, 'out_trade_no': ev.out_trade_no, 'status': (res or {}).get('status')},
                        )
                    else:
                        retryable_unresolved = True
                else:
                    # Transient / eventual-consistency outcome (NOTPAY): return 503 non-ACK so gateway retries cleanly.
                    retryable_unresolved = True
    elif ev.event_type == 'REFUND' and ev.out_refund_no:
        try:
            res = await order_engine.handle_refund_hint(provider_id=provider_id, out_refund_no=ev.out_refund_no)
        except OrderError as exc:
            raise fastapi.HTTPException(400, str(exc)) from exc
        except (ProviderOperationError, ProviderConfigError, RefundError) as exc:
            from commerce.display import publish_payment_alert
            await publish_payment_alert(
                'warning',
                f'退款回调处理异常将由网关重试（provider={provider_id}, out_refund_no={ev.out_refund_no}）：{exc}',
                {'provider_id': provider_id, 'out_refund_no': ev.out_refund_no, 'error': str(exc)},
            )
            res = {'ok': False, 'error': type(exc).__name__, 'detail': str(exc)}
            retryable_unresolved = True
        else:
            if not bool((res or {}).get('ok')) and not bool((res or {}).get('escalated_manual')):
                err_code = str((res or {}).get('error') or '')
                if err_code in _PERMANENT_UNMATCHED_ERRORS:
                    from commerce.display import publish_payment_alert
                    await publish_payment_alert(
                        'warning',
                        f'收到未匹配本地记录的退款回调（provider={provider_id}, out_refund_no={ev.out_refund_no}, reason={err_code}）',
                        {'provider_id': provider_id, 'out_refund_no': ev.out_refund_no, 'error': err_code},
                    )
                else:
                    retryable_unresolved = True

    if retryable_unresolved:
        reason = str((res or {}).get('error') or (res or {}).get('state') or 'unresolved')
        if adapter.provider_type == 'alipay_f2f':
            return fastapi.responses.PlainTextResponse('fail', status_code=503)
        if adapter.provider_type == 'wechat_native':
            return fastapi.responses.JSONResponse({'code': 'FAIL', 'message': reason}, status_code=503)
        return fastapi.responses.JSONResponse({'ok': False, 'retry': True, 'result': res}, status_code=503)

    # Return protocol-exact acknowledgement for official gateways once resolved.
    if adapter.provider_type == 'alipay_f2f':
        return fastapi.responses.PlainTextResponse('success')
    if adapter.provider_type == 'wechat_native':
        return fastapi.responses.JSONResponse({'code': 'SUCCESS', 'message': '成功'})
    if res is not None:
        return {'ok': True, 'result': res}
    return {'ok': True, 'event_type': ev.event_type}


@router.post('/commerce/external/{provider_id}/orders')
async def external_oms_inbound_order(provider_id: str, request: fastapi.Request):
    raw_body = await request.body()
    headers = dict(request.headers)
    try:
        # Look up adapter with require_enabled=False so disabled/missing providers return a flat 403
        # after signature verification (preventing unauthenticated provider-ID enumeration); disabled
        # providers are explicitly rejected right below before creating any new order.
        adapter = await asyncio.to_thread(payment_manager.get_adapter, provider_id, require_enabled=False)
        if not isinstance(adapter, ExternalOmsAdapter):
            raise fastapi.HTTPException(403, 'External OMS authentication failed')
        payload = adapter.verify_inbound_signature(headers=headers, raw_body=raw_body)
    except (ProviderConfigError, ProviderOperationError) as exc:
        # Flat 403 before signature verification so unauthenticated callers cannot enumerate provider IDs.
        raise fastapi.HTTPException(403, 'External OMS authentication failed') from exc

    provider = await asyncio.to_thread(payment_manager.get_provider, provider_id)
    if not provider or not provider.get('enabled'):
        raise fastapi.HTTPException(403, 'External OMS provider is disabled')

    try:
        res = await order_engine.ingest_external_order(provider_id=provider_id, payload=payload)
    except OrderError as exc:
        raise fastapi.HTTPException(400, str(exc)) from exc
    return res


# ── Dev/Test Mock Simulation Endpoint (ALLOW_MOCK_PAYMENT=1 + require_browser) ─

@router.post('/payment/mock/{provider_id}/orders/{out_trade_no}/{action}')
async def mock_simulate(provider_id: str, out_trade_no: str, action: str, request: fastapi.Request):
    require_browser(request)
    if not is_mock_payment_allowed():
        raise fastapi.HTTPException(403, 'Mock payment simulation requires ALLOW_MOCK_PAYMENT=1')
    provider = await asyncio.to_thread(payment_manager.get_provider, provider_id)
    if not provider or provider.get('provider_type') != 'mock':
        raise fastapi.HTTPException(404, f'Mock provider not found: {provider_id}')
    try:
        if action == 'pay':
            MockPaymentAdapter.simulate_pay(provider_id, out_trade_no)
            res = await order_engine.handle_payment_hint(provider_id=provider_id, out_trade_no=out_trade_no)
            return {'ok': True, 'simulated': 'pay', 'result': res}
        if action == 'late_pay':
            MockPaymentAdapter.simulate_pay(provider_id, out_trade_no, allow_after_close=True)
            res = await order_engine.handle_payment_hint(provider_id=provider_id, out_trade_no=out_trade_no)
            return {'ok': True, 'simulated': 'late_pay', 'result': res}
        if action == 'expire':
            MockPaymentAdapter.simulate_expire(provider_id, out_trade_no)
            ord_obj = await asyncio.to_thread(commerce_store.get_order_by_out_trade_no, out_trade_no)
            res = await order_engine.expire_order(ord_obj['id']) if ord_obj else {'closed': False}
            return {'ok': True, 'simulated': 'expire', 'result': res}
    except (ProviderOperationError, OrderError) as exc:
        raise fastapi.HTTPException(400, str(exc)) from exc
    raise fastapi.HTTPException(400, f'Unknown mock action: {action}')


# ── Orders & After-Sales ─────────────────────────────────────────────────────

async def _build_active_order_views(limit: int = 20) -> list[dict[str, Any]]:
    orders = await asyncio.to_thread(commerce_store.list_active_orders, limit)
    views: list[dict[str, Any]] = []
    for o in orders:
        p = await asyncio.to_thread(payment_manager.get_provider, o['provider_id'])
        views.append(build_order_view(o, p))
    return views


def _avatar_screen_connected() -> bool:
    try:
        import hooks
        return hooks.has_bindings('on_order_updated')
    except Exception:
        return False


@router.get('/orders/active')
async def get_active_orders():
    views = await _build_active_order_views(20)
    breakers = await asyncio.to_thread(commerce_store.list_paused_breakers)
    return {
        'orders': views,
        'paused_breakers': breakers,
        'avatar_screen_connected': _avatar_screen_connected(),
    }


def _sanitize_order_for_api(order: dict[str, Any]) -> dict[str, Any]:
    """Strip internal confirm_token capability from HTTP order read responses."""
    out = dict(order)
    pc = out.get('pending_change')
    if isinstance(pc, dict) and 'confirm_token' in pc:
        out['pending_change'] = {k: v for k, v in pc.items() if k != 'confirm_token'}
    return out


@router.get('/orders')
async def list_orders(status: str | None = None, limit: int = 50):
    orders = await asyncio.to_thread(commerce_store.list_orders, status=status, limit=max(1, min(200, limit)))
    breakers = await asyncio.to_thread(commerce_store.list_paused_breakers)
    return {
        'orders': [_sanitize_order_for_api(o) for o in orders],
        'paused_breakers': breakers,
        'avatar_screen_connected': _avatar_screen_connected(),
    }


@router.get('/orders/{order_id}')
async def get_order_detail(order_id: str):
    order = await asyncio.to_thread(commerce_store.get_order, order_id)
    if order is None:
        raise fastapi.HTTPException(404, f'Order not found: {order_id}')
    audit = await asyncio.to_thread(commerce_store.list_audit_log, order_id)
    return {'order': _sanitize_order_for_api(order), 'audit_log': audit}


@router.post('/orders/{order_id}/manual-refund')
async def manual_refund_order(order_id: str, req: ManualRefundReq, request: fastapi.Request):
    require_browser(request)
    try:
        res = await refund_engine.manual_refund(
            order_id,
            reason=req.reason,
            item_keys=req.item_keys,
            amount_fen=req.amount_fen,
            operator_note=req.operator_note,
            out_refund_no=req.out_refund_no,
        )
    except RefundError as exc:
        raise fastapi.HTTPException(400, str(exc)) from exc
    return res


@router.post('/orders/{order_id}/reconcile')
async def reconcile_order_now(order_id: str, request: fastapi.Request):
    require_browser(request)
    res = await order_reconciler.reconcile_order(order_id)
    return res


@router.post('/orders/circuit-breaker/{mcp_id}/{tool_name}/reset')
async def reset_circuit_breaker(mcp_id: str, tool_name: str, request: fastapi.Request):
    require_browser(request)
    breaker = await asyncio.to_thread(
        commerce_store.set_circuit_breaker, mcp_id, tool_name, paused=False, reason='reset by operator',
    )
    return {'breaker': breaker}
