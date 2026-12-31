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
import threading
from typing import Any

import config
from commerce.store import commerce_store


_cashier_bindings_lock = threading.Lock()
_cashier_bindings_cache: dict[str, Any] | None = None

_reconciler_health_lock = threading.Lock()
_reconciler_degraded_reason: str | None = None
_reconciler_task: asyncio.Task[Any] | None = None


def mark_reconciler_degraded(reason: str) -> None:
    """Record that background OrderReconciler is unavailable so checkout fails closed."""
    with _reconciler_health_lock:
        global _reconciler_degraded_reason
        _reconciler_degraded_reason = str(reason or 'order_reconciler unavailable')


def attach_reconciler_task(task: asyncio.Task[Any]) -> None:
    """Bind the live OrderReconciler asyncio.Task so crashes immediately pause checkout."""
    with _reconciler_health_lock:
        global _reconciler_task, _reconciler_degraded_reason
        _reconciler_task = task
        _reconciler_degraded_reason = None

    def _on_done(t: asyncio.Task[Any]) -> None:
        if t.cancelled():
            return
        exc = t.exception()
        reason = (
            f'order_reconciler crashed: {type(exc).__name__}: {exc}'
            if exc is not None
            else 'order_reconciler exited unexpectedly'
        )
        mark_reconciler_degraded(reason)
        print(f'[commerce/reconciler] CRITICAL: {reason}; checkout paused fail-closed')

    task.add_done_callback(_on_done)


def reset_reconciler_health() -> None:
    """Clear degraded/task tracking state (for clean restarts and unit tests)."""
    with _reconciler_health_lock:
        global _reconciler_degraded_reason, _reconciler_task
        _reconciler_degraded_reason = None
        _reconciler_task = None


def is_reconciler_healthy() -> tuple[bool, str]:
    """Fail-closed liveness check used by payment_cashier start/info and OrderEngine.create_order."""
    with _reconciler_health_lock:
        if _reconciler_degraded_reason:
            return False, _reconciler_degraded_reason
        task = _reconciler_task
    if task is not None and task.done():
        if task.cancelled():
            return False, 'order_reconciler task cancelled'
        exc = task.exception()
        if exc is not None:
            return False, f'order_reconciler crashed: {type(exc).__name__}: {exc}'
        return False, 'order_reconciler task is not running'
    return True, ''


def _empty_cashier_bindings() -> dict[str, Any]:
    return {
        'wired_cashiers': set(),
        'cashier_to_targets': {},
        'target_to_cashier': {},
        'target_to_cashiers': {},
    }


def _copy_cashier_bindings(b: dict[str, Any]) -> dict[str, Any]:
    return {
        'wired_cashiers': set(b.get('wired_cashiers') or ()),
        'cashier_to_targets': {k: [dict(it) for it in v] for k, v in (b.get('cashier_to_targets') or {}).items()},
        'target_to_cashier': dict(b.get('target_to_cashier') or {}),
        'target_to_cashiers': {k: list(v) for k, v in (b.get('target_to_cashiers') or {}).items()},
    }


def warm_cashier_bindings_cache(layout: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute and cache canvas cashier bindings in memory (call off event loop when layout is None)."""
    bindings = cashier_bindings_from_layout(layout)
    with _cashier_bindings_lock:
        global _cashier_bindings_cache
        _cashier_bindings_cache = _copy_cashier_bindings(bindings)
    return bindings


def get_cashier_bindings_cached() -> dict[str, Any]:
    """Zero-SQLite in-memory lookup of canvas cashier bindings safe for synchronous prompt presentation."""
    with _cashier_bindings_lock:
        if _cashier_bindings_cache is None:
            return _empty_cashier_bindings()
        return _copy_cashier_bindings(_cashier_bindings_cache)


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
        'require_grant': bool(spec.get('require_grant', True)),
        'hosted_payment': hosted_payment,
    }


def bump_throttled_count(counter: dict[Any, int], key: Any, *, max_entries: int = 256) -> int:
    """Increment a bounded LRU-evicting throttle counter so active keys never reset on cap."""
    prev = counter.pop(key, 0)
    cnt = prev + 1
    while len(counter) >= max_entries:
        counter.pop(next(iter(counter)))
    counter[key] = cnt
    return cnt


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
    from_db = layout is None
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

    result = {
        'wired_cashiers': wired_cashiers,
        'cashier_to_targets': cashier_to_targets,
        'target_to_cashier': target_to_cashier,
        'target_to_cashiers': target_to_cashiers,
    }
    if from_db:
        with _cashier_bindings_lock:
            global _cashier_bindings_cache
            _cashier_bindings_cache = _copy_cashier_bindings(result)
    return result


def cashier_card_config(card_id: str) -> dict[str, Any]:
    """Read local instance config for a placed payment_cashier card (call off event loop).

    Defaults (`order_timeout_s=180`, `confirm_timeout_s=30`) are provisional/unmeasured pending
    physical QarmBot ArmCafe end-to-end calibration before enabling `ARMCAFE_PAYMENT_REQUIRED=1`.
    """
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

    Defaults to strictly zero-SQLite in-memory policy AND layout-binding lookup (`use_cache=True`)
    so calling this from synchronous `present_to_llm` or menu-overlay on the async event loop
    never blocks on SQLite. Runtime call gates pass `use_cache=False` inside `asyncio.to_thread`.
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
    bindings = (
        get_cashier_bindings_cached()
        if use_cache
        else cashier_bindings_from_layout()
    )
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
    authoritative_action: str | None = None,
    keep_hook_keys: bool = False,
) -> tuple[dict[str, Any], bool, str]:
    """Single source of truth for Core's payment gate across LLM, HTTP, and hook entry points.

    Returns `(sanitized_args, blocked, reason)`:
      1. Shallow-copies `args` and strips spoofable Core-only commerce keys.
      2. When `authoritative_action` is provided (e.g. a declared `HookBinding.action`), checks
         both any supplied `args['action']` and `authoritative_action` and binds `sanitized['action']`
         to `authoritative_action` so a driver hook's `params` can never mask its declared action.
      3. Resolves the authoritative `x-payable` spec (live registry first, then fallback).
      4. Runs `is_action_payment_blocked` off the async event loop (`asyncio.to_thread`).
    """
    sanitized = dict(args or {})
    strip_internal_commerce_args(sanitized, keep_hook_keys=keep_hook_keys)
    supplied_action = sanitized.get('action')
    if authoritative_action:
        sanitized['action'] = authoritative_action

    def _resolve_and_check() -> tuple[bool, str]:
        payable_spec = (
            get_payable_spec_for_tool(mcp_id, tool_name, registry=registry)
            or fallback_payable_spec
            or parse_payable_spec(fallback_input_schema)
        )
        if not payable_spec:
            return False, ''
        if authoritative_action:
            blk_auth, rsn_auth = is_action_payment_blocked(
                mcp_id, tool_name, authoritative_action, payable_spec,
            )
            if blk_auth:
                return True, rsn_auth
            if supplied_action and supplied_action != authoritative_action:
                blk_sup, rsn_sup = is_action_payment_blocked(
                    mcp_id, tool_name, supplied_action, payable_spec,
                )
                if blk_sup:
                    return True, rsn_sup
            return False, ''
        effective_action = supplied_action or fallback_action
        return is_action_payment_blocked(
            mcp_id,
            tool_name,
            effective_action,
            payable_spec,
        )

    blocked, reason = await asyncio.to_thread(_resolve_and_check)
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


def resolve_cashier_instance(
    bound_cashier_ids: list[str],
    *,
    action: str = '',
    target_tool: str = '',
    order_id: str = '',
    layout: dict[str, Any] | None = None,
    store: Any = None,
) -> tuple[str, str]:
    """Deterministically route an LLM `payment_cashier` call across N wired cashier cards.

    Returns `(resolved_card_id, error_message)`. Fail-Closed: NEVER returns a card_id
    outside `bound_cashier_ids`, and never guesses silently across ambiguous cashiers.
    """
    valid_ids = [cid for cid in bound_cashier_ids if cid]
    if not valid_ids:
        return '', '当前画布未连接任何 payment_cashier 收银阀门卡片。'
    if len(valid_ids) == 1:
        return valid_ids[0], ''

    st = store or commerce_store
    clean_action = str(action or '').strip()
    clean_order_id = str(order_id or '').strip()
    if clean_order_id:
        ord_obj = st.get_order(clean_order_id)
        if ord_obj is None:
            return '', f'未找到订单 {clean_order_id}。'
        owner = str(ord_obj.get('cashier_card_id') or '')
        if owner in valid_ids:
            return owner, ''
        return '', '不允许跨收银台卡片操作未绑定到当前决策核心的订单。'

    if clean_action == 'order_create':
        bindings = cashier_bindings_from_layout(layout)
        clean_target = str(target_tool or '').strip()
        if clean_target:
            matches = [
                cid for cid in valid_ids
                if any(
                    clean_target in (t['tool_name'], f'mcp__{t["mcp_id"]}__{t["tool_name"]}')
                    for t in bindings['cashier_to_targets'].get(cid, [])
                )
            ]
            if len(matches) == 1:
                return matches[0], ''
            if len(matches) > 1:
                return '', f'付费工具 "{clean_target}" 同时连在多个收银阀门下，请在画布中保留唯一收银连接。'
            return '', f'未找到连在已绑定收银阀门下的付费工具 "{clean_target}"。'
        all_targets = [
            (cid, t['tool_name'])
            for cid in valid_ids
            for t in bindings['cashier_to_targets'].get(cid, [])
        ]
        if len(all_targets) == 1:
            return all_targets[0][0], ''
        names = ', '.join(sorted({t for _, t in all_targets}))
        return '', f'当前绑定了多个收银阀门/付费设备，请显式指定 target_tool：{names or "（请先连接付费设备）"}'

    if clean_action == 'order_status':
        for cid in valid_ids:
            if st.list_active_orders(1, cashier_card_id=cid):
                return cid, ''
        return valid_ids[0], ''

    return '', '当前绑定了多个收银阀门，请提供 order_id 以确定目标收银台。'
