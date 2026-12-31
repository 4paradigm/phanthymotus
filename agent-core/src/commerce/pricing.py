"""Unified pricing service — Agent Core is the single source of truth for commercial pricing.

All money arithmetic uses integer fen (1 yuan = 100 fen). Missing or out-of-bounds
prices always fail closed (never default to 0 fen).
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from commerce.store import CommerceStore, commerce_store

_MONEY_STRING_RE = re.compile(r'^\s*[¥￥$€£]?\s*-?\d+(?:\.\d+)?\s*(?:元|分|CNY|USD|RMB)?\s*$', re.IGNORECASE)

# Single source of truth for monetary key detection across BOTH vendor menu stripping
# (`strip_vendor_prices`) and untrusted LLM order parameter stripping (`strip_untrusted_price_fields`).
_VENDOR_EXACT_MONEY_KEYS = frozenset({
    'cost', 'unit_cost', 'fee', 'amount', 'value_fen', 'total_fen', 'subtotal_fen', 'amount_fen',
})
_LLM_EXTRA_PRICE_KEYS = frozenset({'total', 'sum', 'paid_fen'})


def _is_vendor_money_key(key: str) -> bool:
    """Return True if `key` looks like a vendor-supplied monetary field (without matching words like 'coffee')."""
    kl = str(key).lower()
    return (
        'price' in kl
        or 'discount' in kl
        or kl in _VENDOR_EXACT_MONEY_KEYS
        or kl.endswith(('_cost', '_fee', '_fen', '_cents', '_amount'))
        or kl.startswith(('fee_', 'cost_'))
    )


def strip_untrusted_price_fields(obj: Any) -> Any:
    """Defensively strip any monetary or `_`-prefixed internal keys LLM might attempt to inject into order params.

    Shares `_is_vendor_money_key` with `strip_vendor_prices` so both price-leak defenses stay in sync,
    and recursively drops all `_`-prefixed keys reserved by Core (`_payment_grant`, `_priced_items`, etc.).
    """
    if isinstance(obj, dict):
        return {
            k: strip_untrusted_price_fields(v)
            for k, v in obj.items()
            if not str(k).startswith('_')
            and not _is_vendor_money_key(k)
            and str(k).lower() not in _LLM_EXTRA_PRICE_KEYS
        }
    if isinstance(obj, list):
        return [strip_untrusted_price_fields(v) for v in obj]
    return obj


def _is_monetary_value(val: Any) -> bool:
    """Return True if `val` is numeric, a currency string, or a nested price container (preserves bool flags & labels).

    Deliberately over-strips nested dicts/lists under money-named keys (e.g. `price_map`, `price_rule`)
    to guarantee no raw vendor pricing structure can leak through to the LLM.
    """
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float, dict, list)):
        return True
    if isinstance(val, str):
        return bool(_MONEY_STRING_RE.match(val))
    return False


def strip_vendor_prices(obj: Any) -> Any:
    """Recursively null out vendor-supplied monetary price/cost/fee/discount values so raw device prices never reach the LLM."""
    if isinstance(obj, list):
        return [strip_vendor_prices(v) for v in obj]
    if isinstance(obj, dict):
        out_d: dict[str, Any] = {}
        for k, v in obj.items():
            if _is_vendor_money_key(k) and _is_monetary_value(v):
                out_d[k] = None
            else:
                out_d[k] = strip_vendor_prices(v)
        return out_d
    return obj


class PricingError(ValueError):
    """Raised when pricing configuration or order pricing fails validation."""

    def __init__(self, message: str, *, code: str = 'pricing_error', details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


class PricingService:
    def __init__(self, store: CommerceStore | None = None):
        self._store = store or commerce_store

    def get_policy(self, mcp_id: str, tool_name: str) -> dict[str, Any]:
        return self._store.get_price_policy(mcp_id, tool_name)

    def set_policy(
        self,
        *,
        mcp_id: str,
        tool_name: str,
        payment_mode: str = 'required',
        min_unit_price_fen: int = 100,
        max_unit_price_fen: int = 50000,
        max_order_total_fen: int = 100000,
    ) -> dict[str, Any]:
        if payment_mode not in ('required', 'optional', 'disabled'):
            raise PricingError('payment_mode must be "required", "optional", or "disabled"')
        min_p = int(min_unit_price_fen)
        max_p = int(max_unit_price_fen)
        max_tot = int(max_order_total_fen)
        if min_p < 1:
            raise PricingError('min_unit_price_fen must be >= 1 (0 fen items cannot use paid checkout)')
        if max_p < min_p:
            raise PricingError('max_unit_price_fen must be >= min_unit_price_fen')
        if max_tot < min_p:
            raise PricingError('max_order_total_fen must be >= min_unit_price_fen')
        return self._store.upsert_price_policy(
            mcp_id=mcp_id,
            tool_name=tool_name,
            payment_mode=payment_mode,
            min_unit_price_fen=min_p,
            max_unit_price_fen=max_p,
            max_order_total_fen=max_tot,
        )

    def set_price(
        self,
        *,
        mcp_id: str,
        tool_name: str,
        sku_id: str,
        unit_price_fen: int,
        display_name: str | None = None,
        currency: str = 'CNY',
        enabled: bool | None = None,
        actor: str = 'operator',
        reason: str = '',
        confirm_large_drop: bool = False,
    ) -> dict[str, Any]:
        if isinstance(unit_price_fen, bool) or not isinstance(unit_price_fen, int):
            raise PricingError('unit_price_fen must be a positive integer (fen)')
        policy = self._store.get_price_policy(mcp_id, tool_name)
        if unit_price_fen < policy['min_unit_price_fen'] or unit_price_fen > policy['max_unit_price_fen']:
            raise PricingError(
                f'unit_price_fen={unit_price_fen} out of policy bounds '
                f'[{policy["min_unit_price_fen"]}, {policy["max_unit_price_fen"]}]',
                code='out_of_bounds',
            )
        existing = self._store.get_price_entry(mcp_id, tool_name, str(sku_id))
        if existing and existing.get('unit_price_fen'):
            old_fen = int(existing['unit_price_fen'])
            if old_fen > 0 and unit_price_fen * 2 < old_fen and not confirm_large_drop:
                raise PricingError(
                    f'Price drop exceeds 50% ({old_fen} -> {unit_price_fen} fen); '
                    're-submit with confirm_large_drop=true to confirm.',
                    code='confirm_large_drop_required',
                    details={'old_price_fen': old_fen, 'new_price_fen': unit_price_fen},
                )
        return self._store.set_sku_price(
            mcp_id=mcp_id,
            tool_name=tool_name,
            sku_id=str(sku_id),
            unit_price_fen=unit_price_fen,
            display_name=display_name,
            currency=currency,
            enabled=enabled,
            actor=actor,
            reason=reason,
        )

    def sync_catalog_items(
        self,
        *,
        mcp_id: str,
        tool_name: str,
        catalog_items: list[dict[str, Any]],
        currency: str = 'CNY',
    ) -> list[dict[str, Any]]:
        """Sync driver catalog SKUs into pricebook without overwriting operator-set prices."""
        synced = []
        for item in catalog_items or []:
            if not isinstance(item, dict):
                continue
            sku_id = str(item.get('sku_id') or '').strip()
            if not sku_id:
                continue
            name = str(item.get('name') or sku_id).strip()
            ref_raw = item.get('ref_price_fen')
            ref_fen: int | None = None
            if ref_raw is not None and not isinstance(ref_raw, bool):
                try:
                    val = int(ref_raw)
                    if val > 0:
                        ref_fen = val
                except (TypeError, ValueError):
                    ref_fen = None
            avail = bool(item.get('available', True))
            synced.append(
                self._store.upsert_catalog_sku(
                    mcp_id=mcp_id,
                    tool_name=tool_name,
                    sku_id=sku_id,
                    display_name=name,
                    currency=currency,
                    ref_price_fen=ref_fen,
                    available=avail,
                )
            )
        return synced

    async def sync_catalog_for_tool(self, mcp_id: str, tool_name: str, catalog_action: str = 'catalog') -> list[dict[str, Any]]:
        """Call a connected driver's catalog_action and sync SKUs into Core pricebook."""
        import mcp_client
        res = await mcp_client.call_tool_direct(mcp_id, tool_name, {'action': catalog_action}, timeout_s=20.0)
        if not isinstance(res, dict) or res.get('error'):
            return []
        items = res.get('items') or []
        currency = str(res.get('currency') or 'CNY')
        return await asyncio.to_thread(
            self.sync_catalog_items,
            mcp_id=mcp_id,
            tool_name=tool_name,
            catalog_items=items,
            currency=currency,
        )

    def price_quoted_items(
        self,
        *,
        mcp_id: str,
        tool_name: str,
        quoted_items: list[dict[str, Any]],
        currency: str = 'CNY',
    ) -> tuple[list[dict[str, Any]], int]:
        """Authoritatively price quoted items from Core pricebook (fail-closed)."""
        if not quoted_items:
            raise PricingError('Quote returned no items', code='empty_items')

        policy = self._store.get_price_policy(mcp_id, tool_name)
        target_currency = str(currency or 'CNY').strip().upper()
        priced_items: list[dict[str, Any]] = []
        total_fen = 0

        for idx, it in enumerate(quoted_items):
            sku_id = str(it.get('sku_id') or '').strip()
            item_key = str(it.get('item_key') or f'item_{idx}').strip()
            name = str(it.get('name') or sku_id).strip()
            qty = int(it.get('qty') or 1)
            if not sku_id or qty < 1:
                raise PricingError(f'Invalid quoted item at index {idx}', code='invalid_item')

            entry = self._store.get_price_entry(mcp_id, tool_name, sku_id)
            if entry is None or entry.get('unit_price_fen') is None:
                raise PricingError(
                    f'商品 "{name}" (SKU:{sku_id}) 尚未在后台定价，已拒绝下单。'
                    '请管理员先在「设置 → 支付管理 → 商品与定价」中配置售价。',
                    code='unpriced_sku',
                    details={'sku_id': sku_id, 'name': name},
                )
            if not entry.get('enabled', True):
                raise PricingError(f'商品 "{name}" (SKU:{sku_id}) 已在价目表中停售。', code='sku_disabled')
            entry_currency = str(entry.get('currency') or 'CNY').strip().upper()
            if entry_currency != target_currency:
                raise PricingError(
                    f'商品 "{name}" (SKU:{sku_id}) 价目表币种 {entry_currency} 与订单币种 {target_currency} 不一致，已拒绝下单。',
                    code='currency_mismatch',
                    details={'sku_id': sku_id, 'entry_currency': entry_currency, 'order_currency': target_currency},
                )

            unit_fen = int(entry['unit_price_fen'])
            if unit_fen < policy['min_unit_price_fen'] or unit_fen > policy['max_unit_price_fen']:
                raise PricingError(
                    f'商品 "{name}" 售价 {unit_fen} 分超出安全护栏 '
                    f'[{policy["min_unit_price_fen"]}, {policy["max_unit_price_fen"]}]。',
                    code='price_out_of_bounds',
                )

            subtotal_fen = unit_fen * qty
            total_fen += subtotal_fen
            priced_items.append({
                'item_key': item_key,
                'sku_id': sku_id,
                'name': entry.get('display_name') or name,
                'qty': qty,
                'list_price_fen': unit_fen,
                'unit_price_fen': unit_fen,
                'subtotal_fen': subtotal_fen,
                'allocated_paid_fen': subtotal_fen,
                'spec': dict(it.get('spec') or {}),
            })

        if total_fen <= 0:
            raise PricingError('Order total must be > 0 fen', code='invalid_total')
        if total_fen > policy['max_order_total_fen']:
            raise PricingError(
                f'订单总额 {total_fen / 100:.2f} 元超过单笔上限 '
                f'{policy["max_order_total_fen"] / 100:.2f} 元。',
                code='order_total_exceeded',
            )
        return priced_items, total_fen

    def overlay_menu_prices(
        self,
        mcp_id: str,
        tool_name: str,
        menu_payload: dict[str, Any],
        *,
        sku_field: str = 'sku_id',
    ) -> dict[str, Any]:
        """Overlay Core authoritative pricebook prices onto a driver's `menu` result.

        Performs synchronous SQLite reads against `orders.db`; callers on the asyncio
        event loop MUST invoke this via `asyncio.to_thread(...)`.

        Ensures fail-closed three-way price consistency: when payment_mode='required',
        unpriced SKUs never leak raw vendor prices to the LLM. Reads `sku_field` from
        the tool's `x-payable.menu_sku_field` contract (default `sku_id`), keeping Core
        completely device-agnostic.
        """
        if not isinstance(menu_payload, dict) or not isinstance(menu_payload.get('menu'), list):
            return menu_payload
        policy = self._store.get_price_policy(mcp_id, tool_name)
        if policy.get('payment_mode') == 'disabled':
            return menu_payload
        entries = self._store.list_prices(mcp_id=mcp_id, tool_name=tool_name)
        by_sku = {str(e['sku_id']): e for e in entries}
        updated_menu = []
        for item in menu_payload['menu']:
            if not isinstance(item, dict):
                updated_menu.append(item)
                continue
            sku_raw = item.get(sku_field)
            if sku_raw is None:
                sku_raw = item.get('sku_id', item.get('id'))
            entry = by_sku.get(str(sku_raw)) if sku_raw is not None else None
            # Strip ALL vendor money keys (price_yuan, cost, list_price, original_price, ...)
            # BEFORE overlaying Core's authoritative price so no raw vendor price leaks on either path.
            copied = strip_vendor_prices(item)
            if entry is not None and entry.get('unit_price_fen') is not None:
                copied['price'] = round(entry['unit_price_fen'] / 100.0, 2)
                copied['price_fen'] = entry['unit_price_fen']
                copied['price_source'] = 'agent_core_pricebook'
                copied['priced'] = True
                if not entry['enabled']:
                    copied['availability'] = 'unavailable'
            else:
                copied['price'] = None
                copied['price_fen'] = None
                copied['price_source'] = 'unpriced'
                copied['priced'] = False
            updated_menu.append(copied)
        return {**strip_vendor_prices(menu_payload), 'menu': updated_menu}


pricing_service = PricingService()
