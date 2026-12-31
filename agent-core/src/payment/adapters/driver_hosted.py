"""DriverHostedAdapter — generic adapter for hardware/vendor-hosted checkout (motus.payable/1).

Supports payable drivers whose own vendor cloud generates dynamic payment QRs on order
creation and settles payment/fulfillment directly (e.g. QarmBot/inCafe WeChat checkout,
vending-machine clouds, kiosk backends) WITHOUT putting any device-specific code in Core.

All vendor calls go through standardized `x-payable.hosted_payment` framework actions
on the target MCP driver (`hosted_create_order`, `hosted_query_payment`,
`hosted_close_order`, `hosted_refund`), which Core's Double-Gate hides from the LLM.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

from commerce.gate import get_payable_spec_for_tool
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
)


class DriverHostedAdapter(PaymentAdapter):
    """Generic payment adapter delegating checkout to a `motus.payable/1` driver's hosted_payment hooks."""

    provider_type = 'driver_hosted'

    def __init__(
        self,
        provider_id: str,
        config: dict[str, Any],
        secrets: dict[str, str],
        *,
        store: Any = None,
        driver_caller: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    ):
        super().__init__(provider_id, config, secrets)
        self._store = store
        self._driver_caller = driver_caller

    def _get_store(self):
        if self._store is None:
            from commerce.store import commerce_store
            self._store = commerce_store
        return self._store

    async def _call_driver(self, mcp_id: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._driver_caller is not None:
            return await self._driver_caller(mcp_id, tool_name, args)
        import mcp_client
        return await mcp_client.call_tool_direct(mcp_id, tool_name, args, timeout_s=20.0)

    @staticmethod
    async def _resolve_hosted_spec(
        mcp_id: str,
        tool_name: str,
        fallback: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payable = await asyncio.to_thread(get_payable_spec_for_tool, mcp_id, tool_name)
        hosted = (payable or {}).get('hosted_payment') if isinstance(payable, dict) else None
        if isinstance(hosted, dict) and hosted.get('supported'):
            return hosted
        if isinstance(fallback, dict) and fallback.get('supported'):
            return fallback
        raise ProviderOperationError(
            f'设备工具 [{mcp_id}/{tool_name}] 未声明 x-payable.hosted_payment 托管收银能力',
            code='hosted_payment_unsupported',
        )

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
        meta = dict(metadata or {})
        mcp_id = str(meta.get('mcp_id') or '').strip()
        tool_name = str(meta.get('tool_name') or '').strip()
        order_id = str(meta.get('order_id') or '').strip()
        if not mcp_id or not tool_name:
            raise ProviderConfigError('driver_hosted requires mcp_id and tool_name in metadata')

        hosted = await self._resolve_hosted_spec(mcp_id, tool_name, fallback=meta.get('hosted_spec'))
        create_action = str(hosted.get('create_order_action') or 'hosted_create_order')
        res = await self._call_driver(mcp_id, tool_name, {
            'action': create_action,
            'order_id': order_id,
            'out_trade_no': out_trade_no,
            'canonical_request': meta.get('canonical_request') or {},
            'priced_items': meta.get('priced_items') or [],
            'total_fen': int(amount_fen),
            'currency': currency,
            'expires_in_s': int(expires_in_s),
        })
        if not isinstance(res, dict):
            raise ProviderOperationError('Driver hosted_create_order returned non-object payload', code='bad_response')
        if res.get('error'):
            raise ProviderOperationError(
                str(res['error']),
                code=str(res.get('error_code') or 'driver_create_failed'),
            )

        is_free = bool(res.get('is_free', False))
        vendor_order_id = str(res.get('vendor_order_id') or '').strip()
        qr_url = str(res.get('qr_code_url') or '').strip()
        if not vendor_order_id:
            raise ProviderOperationError('Driver hosted_create_order missing vendor_order_id', code='missing_vendor_order_id')
        if not is_free and not qr_url:
            raise ProviderOperationError('Driver hosted_create_order missing qr_code_url', code='missing_qr')

        raw_refs = res.get('vendor_item_refs') or {}
        vendor_item_refs = (
            {str(k): str(v) for k, v in raw_refs.items() if k and v}
            if isinstance(raw_refs, dict) else {}
        )
        vendor_total_fen: int | None = None
        if res.get('vendor_total_fen') is not None:
            vendor_total_fen = int(res['vendor_total_fen'])

        dur = int(res.get('expires_in_s') or expires_in_s or 180)
        auto_fulfills = bool(res.get('auto_fulfills_on_pay', hosted.get('auto_fulfills_on_pay', True)))
        raw_render_mode = str(res.get('qr_render_mode') or '').strip().lower()
        if raw_render_mode in ('image_url', 'encode_qr'):
            qr_render_mode = raw_render_mode
        else:
            parsed_qr = urlparse(qr_url)
            qr_path = (parsed_qr.path or '').lower()
            qr_render_mode = (
                'image_url'
                if parsed_qr.scheme == 'https' and qr_path.endswith(('.png', '.jpg', '.jpeg', '.webp', '.svg'))
                else 'encode_qr'
            )
        return QrOrderResult(
            out_trade_no=out_trade_no,
            qr_code_url=qr_url,
            provider_order_id=vendor_order_id,
            expires_at=time.time() + max(30, dur),
            raw={**res, 'is_free': is_free, 'vendor_order_id': vendor_order_id},
            vendor_item_refs=vendor_item_refs,
            vendor_total_fen=vendor_total_fen,
            auto_fulfills_on_pay=auto_fulfills,
            qr_render_mode=qr_render_mode,
        )

    async def query_order(self, out_trade_no: str) -> QueryOrderResult:
        order = await asyncio.to_thread(self._get_store().get_order_by_out_trade_no, out_trade_no)
        if order is None:
            return QueryOrderResult(out_trade_no=out_trade_no, state='NOT_FOUND')

        attempt = next((a for a in (order.get('attempts') or []) if a.get('out_trade_no') == out_trade_no), None)
        vendor_order_id = str(
            (attempt or {}).get('provider_order_id') or order.get('vendor_order_id') or ''
        ).strip()
        if not vendor_order_id:
            return QueryOrderResult(out_trade_no=out_trade_no, state='UNKNOWN')

        hosted = await self._resolve_hosted_spec(order['mcp_id'], order['tool_name'])
        query_action = str(hosted.get('query_payment_action') or 'hosted_query_payment')
        try:
            res = await self._call_driver(order['mcp_id'], order['tool_name'], {
                'action': query_action,
                'order_id': order['id'],
                'out_trade_no': out_trade_no,
                'vendor_order_id': vendor_order_id,
            })
        except Exception as exc:
            raise ProviderOperationError(f'driver_hosted query_payment failed: {exc}', retryable=True) from exc

        if not isinstance(res, dict):
            raise ProviderOperationError('driver_hosted query_payment returned non-object', retryable=True)
        if res.get('error'):
            raise ProviderOperationError(
                str(res['error']),
                code=str(res.get('error_code') or 'driver_query_failed'),
                retryable=True,
            )

        state = str(res.get('state') or 'UNKNOWN').upper()
        if state not in ('OPEN', 'PAID', 'CLOSED', 'EXPIRED', 'REFUNDED', 'NOTPAY', 'NOT_FOUND', 'UNKNOWN'):
            state = 'UNKNOWN'
        paid_fen = int(res.get('paid_fen') or 0)
        paid_fen_unreported = bool(res.get('paid_fen_unreported', False))
        return QueryOrderResult(
            out_trade_no=out_trade_no,
            state=state,
            paid_fen=paid_fen,
            currency=str(res.get('currency') or order.get('currency') or 'CNY'),
            provider_txn_id=str(res.get('provider_txn_id') or vendor_order_id),
            merchant_id=f'{order["mcp_id"]}/{order["tool_name"]}',
            paid_at=float(res['paid_at']) if res.get('paid_at') is not None else None,
            raw={**res, 'vendor_order_id': vendor_order_id, 'paid_fen_unreported': paid_fen_unreported},
        )

    async def close_order(self, out_trade_no: str) -> CloseOrderResult:
        order = await asyncio.to_thread(self._get_store().get_order_by_out_trade_no, out_trade_no)
        if order is None:
            return CloseOrderResult(out_trade_no=out_trade_no, outcome='NOT_FOUND')

        attempt = next((a for a in (order.get('attempts') or []) if a.get('out_trade_no') == out_trade_no), None)
        vendor_order_id = str(
            (attempt or {}).get('provider_order_id') or order.get('vendor_order_id') or ''
        ).strip()
        hosted = await self._resolve_hosted_spec(order['mcp_id'], order['tool_name'])
        allow_unrevoked = str(self.config.get('allow_unrevoked_close') or 'allow_with_late_poll')

        if vendor_order_id and hosted.get('supports_close'):
            close_action = str(hosted.get('close_order_action') or 'hosted_close_order')
            res = await self._call_driver(order['mcp_id'], order['tool_name'], {
                'action': close_action,
                'order_id': order['id'],
                'out_trade_no': out_trade_no,
                'vendor_order_id': vendor_order_id,
            })
            if not isinstance(res, dict) or res.get('error'):
                return CloseOrderResult(
                    out_trade_no=out_trade_no,
                    outcome='ERROR',
                    detail=str((res or {}).get('error') if isinstance(res, dict) else 'close_order failed'),
                )
            outcome = str(res.get('outcome') or 'CLOSED').upper()
            if outcome == 'CLOSED_UNREVOKED' and allow_unrevoked == 'reject_without_close':
                return CloseOrderResult(
                    out_trade_no=out_trade_no,
                    outcome='ERROR',
                    detail='Vendor does not revoke unpaid QRs and allow_unrevoked_close=reject_without_close',
                    raw=res,
                )
            if outcome not in ('CLOSED', 'ALREADY_PAID', 'NOT_FOUND', 'CLOSED_UNREVOKED', 'ERROR'):
                outcome = 'ERROR'
            return CloseOrderResult(
                out_trade_no=out_trade_no,
                outcome=outcome,
                detail=str(res.get('detail') or ''),
                raw=res,
            )

        # Vendor has no unpaid close API: check authoritative payment status first so we never
        # discard an already-paid order, then honestly report CLOSED_UNREVOKED (or reject).
        q = await self.query_order(out_trade_no)
        if q.state == 'PAID':
            return CloseOrderResult(
                out_trade_no=out_trade_no,
                outcome='ALREADY_PAID',
                detail='Vendor payment already settled before close',
                raw=q.raw,
            )
        if q.state in ('CLOSED', 'EXPIRED', 'NOT_FOUND'):
            return CloseOrderResult(
                out_trade_no=out_trade_no,
                outcome='CLOSED',
                detail=f'Vendor order already in state {q.state}',
                raw=q.raw,
            )
        if allow_unrevoked == 'reject_without_close':
            return CloseOrderResult(
                out_trade_no=out_trade_no,
                outcome='ERROR',
                detail='厂商未提供未支付关单接口，按策略拒绝改单/取消以防双付',
                raw=q.raw,
            )
        return CloseOrderResult(
            out_trade_no=out_trade_no,
            outcome='CLOSED_UNREVOKED',
            detail='厂商未提供未支付关单接口；已从大屏撤下旧码并将持续轮询防迟付',
            raw=q.raw,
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
        meta = dict(metadata or {})
        order = await asyncio.to_thread(self._get_store().get_order_by_out_trade_no, out_trade_no)
        if order is None:
            return RefundResult(out_refund_no=out_refund_no, status='FAILED', detail='Order not found for hosted refund')

        hosted = await self._resolve_hosted_spec(order['mcp_id'], order['tool_name'])
        is_manual = str(meta.get('trigger_source') or '').upper() == 'MANUAL'
        auto_enabled = str(self.config.get('auto_refund_via_driver') or 'disabled') == 'enabled'
        if not hosted.get('supports_refund'):
            return RefundResult(
                out_refund_no=out_refund_no,
                status='FAILED',
                detail='设备驱动未声明 hosted_refund 能力，已转人工售后处理',
            )
        if not is_manual and not auto_enabled:
            return RefundResult(
                out_refund_no=out_refund_no,
                status='FAILED',
                detail='driver_hosted 自动经驱动退款默认关闭（请在确认厂商支持真原路退款后启用），已转人工处理',
            )

        attempt = next((a for a in (order.get('attempts') or []) if a.get('out_trade_no') == out_trade_no), None)
        vendor_order_id = str(
            (attempt or {}).get('provider_order_id') or order.get('vendor_order_id') or ''
        ).strip()
        item_keys = list(meta.get('item_keys') or [])
        vendor_item_refs = {
            it['item_key']: it['vendor_ref']
            for it in (order.get('items') or [])
            if it.get('vendor_ref') and (not item_keys or it['item_key'] in item_keys)
        }
        refund_action = str(hosted.get('refund_action') or 'hosted_refund')
        res = await self._call_driver(order['mcp_id'], order['tool_name'], {
            'action': refund_action,
            'order_id': order['id'],
            'out_trade_no': out_trade_no,
            'out_refund_no': out_refund_no,
            'vendor_order_id': vendor_order_id,
            'item_keys': item_keys,
            'vendor_item_refs': vendor_item_refs,
            'refund_fen': int(refund_fen),
            'total_fen': int(total_fen),
            'reason': reason,
        })
        if not isinstance(res, dict) or res.get('error'):
            return RefundResult(
                out_refund_no=out_refund_no,
                status='FAILED',
                detail=str((res or {}).get('error') if isinstance(res, dict) else 'hosted_refund failed'),
                raw=res if isinstance(res, dict) else {},
            )
        status = str(res.get('status') or 'PENDING').upper()
        if status not in ('PENDING', 'SUCCEEDED', 'FAILED', 'REPORTED'):
            status = 'PENDING'
        return RefundResult(
            out_refund_no=out_refund_no,
            status=status,
            provider_refund_id=str(res.get('provider_refund_id') or ''),
            detail=str(res.get('detail') or ''),
            raw=res,
        )

    async def query_refund(self, *, out_trade_no: str, out_refund_no: str) -> RefundResult:
        order = await asyncio.to_thread(self._get_store().get_order_by_out_trade_no, out_trade_no)
        if order is None:
            return RefundResult(out_refund_no=out_refund_no, status='FAILED', detail='Order not found')
        hosted = await self._resolve_hosted_spec(order['mcp_id'], order['tool_name'])
        query_rf_action = hosted.get('query_refund_action')
        if query_rf_action:
            res = await self._call_driver(order['mcp_id'], order['tool_name'], {
                'action': str(query_rf_action),
                'order_id': order['id'],
                'out_trade_no': out_trade_no,
                'out_refund_no': out_refund_no,
                'vendor_order_id': order.get('vendor_order_id') or '',
            })
            if isinstance(res, dict) and not res.get('error'):
                st = str(res.get('status') or 'PENDING').upper()
                if st in ('PENDING', 'SUCCEEDED', 'FAILED', 'REPORTED'):
                    return RefundResult(
                        out_refund_no=out_refund_no,
                        status=st,
                        provider_refund_id=str(res.get('provider_refund_id') or ''),
                        detail=str(res.get('detail') or ''),
                        raw=res,
                    )
        # Fallback: check vendor order status for terminal REFUNDED confirmation
        q = await self.query_order(out_trade_no)
        if q.state == 'REFUNDED':
            return RefundResult(
                out_refund_no=out_refund_no,
                status='SUCCEEDED',
                provider_refund_id=q.provider_txn_id,
                detail='Confirmed REFUNDED via vendor payment status',
                raw=q.raw,
            )
        return RefundResult(out_refund_no=out_refund_no, status='PENDING', detail=f'vendor_state={q.state}', raw=q.raw)

    async def verify_webhook(self, *, headers: dict[str, str], raw_body: bytes) -> WebhookEvent:
        raise ProviderOperationError(
            'driver_hosted uses active polling and does not accept inbound webhooks',
            code='webhook_not_supported',
        )

    async def health_check(self) -> HealthCheckResult:
        import config
        import mcp_client

        def _scan_hosted_tools_sync() -> list[str]:
            found_local: list[str] = []
            seen: set[tuple[str, str]] = set()
            for mcp_id, info in (mcp_client.registry or {}).items():
                for meta in (info.get('tool_meta') or {}).values():
                    if not isinstance(meta, dict):
                        continue
                    payable = meta.get('payable') or {}
                    hosted = payable.get('hosted_payment') if isinstance(payable, dict) else None
                    tname = str(meta.get('tool_name') or '')
                    if tname and isinstance(hosted, dict) and hosted.get('supported'):
                        if (mcp_id, tname) not in seen:
                            seen.add((mcp_id, tname))
                            found_local.append(f'{mcp_id}/{tname}')
            for m in config.main.get('services', {}).get('mcp', []) or []:
                mcp_id = str(m.get('id') or '')
                for td in m.get('tools') or []:
                    if not isinstance(td, dict):
                        continue
                    tname = str(td.get('name') or '')
                    if not tname or (mcp_id, tname) in seen:
                        continue
                    spec = get_payable_spec_for_tool(mcp_id, tname)
                    hosted = (spec or {}).get('hosted_payment') if isinstance(spec, dict) else None
                    if isinstance(hosted, dict) and hosted.get('supported'):
                        seen.add((mcp_id, tname))
                        found_local.append(f'{mcp_id}/{tname}')
            return found_local

        found = await asyncio.to_thread(_scan_hosted_tools_sync)

        if found:
            return HealthCheckResult(
                ok=True,
                message=f'就绪：已发现 {len(found)} 个支持托管收银的设备工具（{", ".join(found)}）',
                details={'hosted_tools': found},
            )
        return HealthCheckResult(
            ok=False,
            message='当前未发现声明 x-payable.hosted_payment 的设备工具；请确认目标驱动已连接并支持厂商托管收银。',
            details={'hosted_tools': []},
        )
