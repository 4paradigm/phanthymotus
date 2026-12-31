"""Canvas payment wiring, x-payable security gate, and LLM turn context propagation.

Authoritative cross-repo `motus.payable/1` contract spec:
`phanthymotus-driver/README_dev.md` § "Payable Devices (motus.payable/1)".

Enforces the Core half of the Double-Gate architecture:
  1. Parses `canvas_layout.payableConnections` (`payment_cashier` -> `x-payable` cards).
  2. Hides raw `x-payable.actions` AND internal framework actions (`catalog`, `quote`,
     `fulfill_status`) from the LLM while preserving read-only actions (`menu`, `status`).
  3. Blocks direct `mcp_client.call_tool` / peer / manual execution of gated paid actions
     unconditionally when payment is enforced (internal `_payment_grant` args are stripped
     so prompt-injected LLM/manual calls cannot spoof grants; only `FulfillmentDispatcher`
     calling `mcp_client.call_tool_direct` dispatches paid actions with Core-minted grants).
"""

from __future__ import annotations

import asyncio
import contextvars
from typing import Any

import config
from commerce.store import commerce_store


# Propagated by event/llm.py per turn so order_request_*/order_confirm_change
# enforce strict cross-turn confirmation (current_turn_id != proposal_turn_id).
current_turn_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    'commerce_current_turn_id', default=''
)
current_origin_channel_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    'commerce_current_origin_channel', default='voice'
)
# Propagated by event/llm.py when invoking payment_cashier so model-supplied
# arguments['instance_id'] can never spoof a sibling cashier card's bindings/provider.
current_cashier_card_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    'commerce_current_cashier_card_id', default=''
)


def _malformed_payable_spec(reason: str) -> dict[str, Any]:
    """Fail-Closed sentinel returned whenever a tool declares `x-payable` with invalid syntax."""
    print(f'[commerce/gate] WARNING: malformed x-payable schema ({reason}); failing closed')
    return {
        'protocol': 'motus.payable/1',
        'malformed': True,
        'malformed_reason': reason,
        'actions': ['*'],
        'catalog_action': 'catalog',
        'quote_action': 'quote',
        'fulfill_status_action': 'fulfill_status',
        'menu_action': 'menu',
        'menu_sku_field': 'sku_id',
        'cancel_item_action': None,
        'currency': 'CNY',
        'cancellable_after_fulfill_start': False,
        'supports_partial_fulfill': False,
        'require_grant': True,
        'hosted_payment': None,
    }


def parse_payable_spec(raw_input_schema: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return normalized `x-payable` spec if present; malformed declarations Fail-Closed."""
    if not isinstance(raw_input_schema, dict):
        return None
    if 'x-payable' not in raw_input_schema or raw_input_schema['x-payable'] is None:
        return None
    spec = raw_input_schema['x-payable']
    if not isinstance(spec, dict):
        return _malformed_payable_spec(f'x-payable must be an object, got {type(spec).__name__}')
    if spec.get('malformed'):
        return _malformed_payable_spec(str(spec.get('malformed_reason') or 'propagated malformed x-payable'))
    if spec.get('protocol') != 'motus.payable/1':
        return _malformed_payable_spec(f'unsupported protocol {spec.get("protocol")!r}')
    raw_actions = spec.get('actions')
    if not isinstance(raw_actions, list):
        return _malformed_payable_spec(f'actions must be a non-empty list, got {type(raw_actions).__name__}')
    actions = [str(a) for a in raw_actions if isinstance(a, str) and a]
    if not actions:
        return _malformed_payable_spec('actions list is empty')
    raw_hosted = spec.get('hosted_payment')
    hosted_payment: dict[str, Any] | None = None
    if raw_hosted is not None:
        if not isinstance(raw_hosted, dict):
            return _malformed_payable_spec(f'hosted_payment must be an object, got {type(raw_hosted).__name__}')
        if raw_hosted.get('supported'):
            hosted_payment = {
                'supported': True,
                'create_order_action': str(raw_hosted.get('create_order_action') or 'hosted_create_order'),
                'query_payment_action': str(raw_hosted.get('query_payment_action') or 'hosted_query_payment'),
                'close_order_action': str(raw_hosted.get('close_order_action') or 'hosted_close_order'),
                'refund_action': str(raw_hosted.get('refund_action') or 'hosted_refund'),
                'query_refund_action': str(raw_hosted.get('query_refund_action') or '').strip() or None,
                'auto_fulfills_on_pay': bool(raw_hosted.get('auto_fulfills_on_pay', True)),
                'supports_close': bool(raw_hosted.get('supports_close', False)),
                'supports_refund': bool(raw_hosted.get('supports_refund', False)),
            }
    return {
        'protocol': 'motus.payable/1',
        'actions': actions,
        'default_action': str(spec.get('default_action') or '').strip() or None,
        'catalog_action': str(spec.get('catalog_action') or 'catalog'),
        'quote_action': str(spec.get('quote_action') or 'quote'),
        'fulfill_status_action': str(spec.get('fulfill_status_action') or 'fulfill_status'),
        'menu_action': str(spec.get('menu_action') or 'menu'),
        'menu_sku_field': str(spec.get('menu_sku_field') or 'sku_id'),
        'cancel_item_action': spec.get('cancel_item_action'),
        'currency': str(spec.get('currency') or 'CNY'),
        # Reserved motus.payable/1 driver capability metadata preserved on the normalized spec
        # (documented in phanthymotus-driver/README_dev.md § "Payable Devices (motus.payable/1)").
        'cancellable_after_fulfill_start': bool(spec.get('cancellable_after_fulfill_start', False)),
        'supports_partial_fulfill': bool(spec.get('supports_partial_fulfill', False)),
        'require_grant': bool(spec.get('require_grant', True)),
        'hosted_payment': hosted_payment,
    }


def hidden_payable_framework_actions(payable_spec: dict[str, Any] | None) -> set[str]:
    """Actions reserved for Core framework orchestration — never exposed to LLM."""
    if not payable_spec:
        return set()
    out = {
        payable_spec.get('catalog_action') or 'catalog',
        payable_spec.get('quote_action') or 'quote',
        payable_spec.get('fulfill_status_action') or 'fulfill_status',
    }
    if payable_spec.get('cancel_item_action'):
        out.add(str(payable_spec['cancel_item_action']))
    hosted = payable_spec.get('hosted_payment')
    if isinstance(hosted, dict) and hosted.get('supported'):
        for key in ('create_order_action', 'query_payment_action', 'close_order_action', 'refund_action', 'query_refund_action'):
            if hosted.get(key):
                out.add(str(hosted[key]))
    return {a for a in out if a}


def cashier_bindings_from_layout(layout: dict[str, Any] | None = None) -> dict[str, Any]:
    """Inspect canvas_layout and return active cashier chains:
       decision_core --(execConnections)--> payment_cashier --(payableConnections)--> x-payable card.
    """
    if layout is None:
        layout = config.main.get('canvas_layout', {}) or {}
    cards = layout.get('cards', []) or []
    exec_conns = layout.get('execConnections', []) or []
    payable_conns = layout.get('payableConnections', []) or []

    card_by_id = {c.get('id'): c for c in cards if isinstance(c, dict) and c.get('id')}
    # Match decision_core consistently with event/llm.py, canvas_binding.py, and web/js/workbench.js
    core_card_ids = {
        c['id'] for c in cards
        if isinstance(c, dict) and c.get('mcpId') == 'agentcore' and c.get('toolName') in (None, '', 'decision_core')
    }

    wired_cashiers: set[str] = set()
    for ec in exec_conns:
        if ec.get('fromCardId') not in core_card_ids:
            continue
        if ec.get('toMcpId') == 'agentcore' and ec.get('toToolName') == 'payment_cashier':
            cid = ec.get('toCardId')
            if cid:
                wired_cashiers.add(cid)

    cashier_to_targets: dict[str, list[dict[str, str]]] = {cid: [] for cid in wired_cashiers}
    target_to_cashier: dict[tuple[str, str], str] = {}
    target_to_cashiers: dict[tuple[str, str], list[str]] = {}

    for pc in payable_conns:
        from_id = pc.get('fromCardId')
        to_id = pc.get('toCardId')
        to_card = card_by_id.get(to_id) or {}
        mcp_id = pc.get('toMcpId') or to_card.get('mcpId') or ''
        tool_name = pc.get('toToolName') or to_card.get('toolName') or ''
        if not from_id or not mcp_id or not tool_name:
            continue
        if from_id in wired_cashiers:
            entry = {'card_id': to_id or '', 'mcp_id': mcp_id, 'tool_name': tool_name}
            if entry not in cashier_to_targets[from_id]:
                cashier_to_targets[from_id].append(entry)
            target_to_cashier[(mcp_id, tool_name)] = from_id
            cids = target_to_cashiers.setdefault((mcp_id, tool_name), [])
            if from_id not in cids:
                cids.append(from_id)

    return {
        'wired_cashiers': wired_cashiers,
        'cashier_to_targets': cashier_to_targets,
        'target_to_cashier': target_to_cashier,
        'target_to_cashiers': target_to_cashiers,
    }


def cashier_card_config(card_id: str) -> dict[str, Any]:
    """Read local instance config for a placed payment_cashier card."""
    saved = config.main.get(f'tool_config:agentcore:payment_cashier:{card_id}', None) or {}
    return {
        'payment_provider_id': str(saved.get('payment_provider_id') or '').strip(),
        'order_timeout_s': int(saved.get('order_timeout_s') or 180),
        'confirm_timeout_s': int(saved.get('confirm_timeout_s') or 30),
        'max_queued_paid_orders': int(saved.get('max_queued_paid_orders') or 5),
    }


def is_payment_enforced(
    mcp_id: str,
    tool_name: str,
    payable_spec: dict[str, Any] | None,
    *,
    use_cache: bool = True,
) -> bool:
    """True if paid actions on (mcp_id, tool_name) MUST go through payment_cashier.

    Defaults to zero-SQLite in-memory policy lookup (`use_cache=True`) so calling this
    from synchronous `present_to_llm` on the async event loop never blocks on SQLite.
    """
    if not payable_spec:
        return False
    policy = (
        commerce_store.get_price_policy_cached(mcp_id, tool_name)
        if use_cache
        else commerce_store.get_price_policy(mcp_id, tool_name)
    )
    mode = policy.get('payment_mode')
    if mode == 'disabled':
        return False
    # Enforced if wired under a payment_cashier; in 'optional' mode only enforce when wired;
    # in default 'required' mode fail closed whenever driver declares require_grant.
    bindings = cashier_bindings_from_layout()
    if (mcp_id, tool_name) in bindings['target_to_cashier']:
        return True
    if mode == 'optional':
        return False
    return bool(payable_spec.get('require_grant', True))


# Grant/payment payload keys that ONLY FulfillmentDispatcher may attach via call_tool_direct.
INTERNAL_GRANT_ARG_KEYS = frozenset({
    '_payment_grant',
    '_priced_items',
    '_total_fen',
    '_currency',
    '_machine_ref',
    '_vendor_order_ref',
})
# Hook-auth keys that ONLY hooks.py may attach (never untrusted LLM/HTTP calls).
INTERNAL_HOOK_ARG_KEYS = frozenset({
    '_hook_token',
    '_core_hook',
})
# Full set stripped on untrusted LLM / HTTP / peer entry points.
INTERNAL_COMMERCE_ARG_KEYS = INTERNAL_GRANT_ARG_KEYS | INTERNAL_HOOK_ARG_KEYS


def strip_internal_commerce_args(args: dict[str, Any], *, keep_hook_keys: bool = False) -> None:
    """Defense-in-depth: strip spoofable Core-only commerce args from untrusted calls."""
    keys = INTERNAL_GRANT_ARG_KEYS if keep_hook_keys else INTERNAL_COMMERCE_ARG_KEYS
    for key in keys:
        args.pop(key, None)


async def enforce_tool_call_payment_gate(
    mcp_id: str,
    tool_name: str,
    args: dict[str, Any] | None,
    *,
    registry: dict[str, Any] | None = None,
    fallback_payable_spec: dict[str, Any] | None = None,
    fallback_input_schema: dict[str, Any] | None = None,
    fallback_action: str | None = None,
    keep_hook_keys: bool = False,
) -> tuple[dict[str, Any], bool, str]:
    """Single source of truth for Core's payment gate across LLM, HTTP, and hook entry points.

    Returns `(sanitized_args, blocked, reason)`:
      1. Shallow-copies `args` and strips spoofable Core-only commerce keys.
      2. Resolves the authoritative `x-payable` spec (live registry first, then fallback).
      3. Runs `is_action_payment_blocked` off the async event loop (`asyncio.to_thread`).
    """
    sanitized = dict(args or {})
    strip_internal_commerce_args(sanitized, keep_hook_keys=keep_hook_keys)
    payable_spec = (
        get_payable_spec_for_tool(mcp_id, tool_name, registry=registry)
        or fallback_payable_spec
        or parse_payable_spec(fallback_input_schema)
    )
    if not payable_spec:
        return sanitized, False, ''
    effective_action = sanitized.get('action') or fallback_action
    blocked, reason = await asyncio.to_thread(
        is_action_payment_blocked,
        mcp_id,
        tool_name,
        effective_action,
        payable_spec,
    )
    return sanitized, blocked, reason


def is_action_payment_blocked(
    mcp_id: str,
    tool_name: str,
    action: str | None,
    payable_spec: dict[str, Any] | None,
) -> tuple[bool, str]:
    """Check whether a direct LLM/manual call to (mcp_id, tool_name, action) must be blocked.

    Paid actions are ALWAYS blocked on untrusted entry points (`call_tool`, `/api/mcp/.../call`)
    whenever payment is enforced — callers cannot spoof `_payment_grant` to lift this gate.
    Legitimate post-payment dispatch goes exclusively through `FulfillmentDispatcher` ->
    `mcp_client.call_tool_direct`.
    """
    if not payable_spec:
        return False, ''
    if payable_spec.get('malformed'):
        return (
            True,
            f'[{tool_name}] 的 x-payable 协议声明格式无效（{payable_spec.get("malformed_reason", "malformed")}），'
            '安全起见已 Fail-Closed 拒绝直接调用。',
        )
    if not action:
        if is_payment_enforced(mcp_id, tool_name, payable_spec, use_cache=False):
            return (
                True,
                f'[{tool_name}] 为收费设备工具，缺少合法 action 参数时默认拒绝直调。'
                '请使用 payment_cashier 的 order_create 工具发起订单与收款。',
            )
        return False, ''
    if action in hidden_payable_framework_actions(payable_spec):
        return True, f'[{tool_name}] 动作 "{action}" 为框架内部报价/对账接口，禁止模型直接调用。'
    if action in payable_spec.get('actions', []):
        if is_payment_enforced(mcp_id, tool_name, payable_spec, use_cache=False):
            return (
                True,
                f'[{tool_name}] 动作 "{action}" 为收费动作，禁止绕过收银台直调。'
                '请使用 payment_cashier 的 order_create 工具发起订单与收款。',
            )
    return False, ''


def get_payable_spec_for_tool(
    mcp_id: str,
    tool_name: str,
    *,
    registry: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve the authoritative normalized `x-payable` spec for (mcp_id, tool_name).

    Reads live `mcp_client.registry` first so freshly connected/updated tools cannot
    diverge from persisted `config.main['services']['mcp']`, falling back to persisted
    tool schemas only when the device is not yet in the live registry.
    """
    if registry is None:
        try:
            import mcp_client
            registry = mcp_client.registry
        except ImportError:
            registry = {}
    info = (registry or {}).get(mcp_id) or {}
    full = f'mcp__{mcp_id}__{tool_name}'
    meta = (info.get('tool_meta') or {}).get(full)
    if isinstance(meta, dict) and meta.get('payable'):
        return dict(meta['payable'])
    for m in (info.get('tool_meta') or {}).values():
        if isinstance(m, dict) and m.get('payable') and m.get('tool_name') == tool_name:
            return dict(m['payable'])
    raw_schema = (info.get('input_schemas') or {}).get(full)
    parsed = parse_payable_spec(raw_schema)
    if parsed:
        return parsed
    for m in config.main.get('services', {}).get('mcp', []) or []:
        if m.get('id') != mcp_id:
            continue
        for td in m.get('tools') or []:
            if isinstance(td, dict) and td.get('name') == tool_name:
                parsed = parse_payable_spec(td.get('inputSchema'))
                if parsed:
                    return parsed
    return None


def find_payable_target_for_cashier(
    cashier_card_id: str,
    target_tool: str,
    *,
    registry: dict[str, Any],
    layout: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, Any]] | None:
    """Resolve `target_tool` (short name or `mcp__id__tool`) wired under `cashier_card_id`.

    Fail-Closed: only returns targets explicitly wired to THIS cashier card (never reaches
    across other cashiers' bindings when unwired) and rejects malformed `x-payable` specs.
    """
    if not cashier_card_id:
        return None
    bindings = cashier_bindings_from_layout(layout)
    targets = bindings['cashier_to_targets'].get(cashier_card_id, [])

    clean = str(target_tool or '').strip()
    for t in targets:
        mcp_id = t['mcp_id']
        tool_name = t['tool_name']
        full = f'mcp__{mcp_id}__{tool_name}'
        if clean in (tool_name, full):
            payable = get_payable_spec_for_tool(mcp_id, tool_name, registry=registry)
            if payable and not payable.get('malformed'):
                return mcp_id, tool_name, payable
    return None
