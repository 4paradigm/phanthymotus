"""
mcp_client.py — MCP HTTP transport 客户端。

每个配置的 MCP（transport='http'）在启动时：
  1. initialize — 握手
  2. tools/list — 获取工具列表并注册到 tool_dict
  3. (可选) 订阅 SSE 通知流，把 notifications/message 推到 event_bus

工具调用：
  call_tool(mcp_id, tool_name, args) → 返回 MCP result 内容

注册表格式（module-level dict，供 prompt.py / event/llm.py 读取）：
    registry[mcp_id] = {
        'name':        str,
        'url':         str,
        'online':      bool,
        'tools':       [tool_name, ...],
        'render_hint': str,
        'schemas':     { tool_name: openai_function_schema },
    }
"""

import asyncio
import collections
import contextvars
import json
import math
import time
import uuid

import aiohttp
import jsonschema

import config
import event_bus

# ── 全局注册表 ─────────────────────────────────────────────────────────────────
registry: dict[str, dict] = {}   # mcp_id → info

# ── ACP: 异步动作完成协议 ──────────────────────────────────────────────────────
_pending_actions: dict[str, asyncio.Event] = {}   # action_id → Event (set on completion)
# action_id → 注册时刻。加它只为一件事：主动播报要说「已经等了多久」。
#
# 先前没有任何地方记这个，而播报的 prompt 里也没有「现在几点」—— 模型只能拿过程
# 记录里几条历史时间戳凑，凑出来的「大约等了 25 秒」必然是错的。数要么给对的，
# 要么不给，不能让它自己算。
_pending_started: dict[str, float] = {}
_pending_results: dict[str, dict] = {}            # action_id → completion payload
_pending_timeouts: dict[str, float] = {}          # action_id → dynamic timeout (seconds)
_pending_tools: dict[str, str] = {}               # action_id → tool_name (资源冲突检测用)
_pending_resources: dict[str, frozenset | None] = {}  # action_id → 占用的物理通道
_pending_owner: dict[str, str] = {}               # action_id → 发起它的 agent 上下文

# action_id → 这个动作是不是「后台的」。后台动作仍然**占用**它申报的通道（
# resource_actually_busy 照样算它忙），但任何人都不**等**它：一首四分钟的歌不该把
# finish、把同一个 agent 的下一次调用、把 peer_call 全堵住四分钟。
# 见 pendings_to_wait_for / await_pending。
_pending_background: dict[str, bool] = {}
# action_id → 完成通知要不要进 LLM。播放类动作的「播完了」是个回执，不是新消息；
# 原先靠 collector 里 action_id 以 'speak-'/'tts-' 开头的字符串判断，驱动一改命名就失效。
_pending_silent: dict[str, bool] = {}

# 所有按 action_id 分表的 pending side table。_forget_pending 和测试夹具都遍历它，
# 这样新增一张表不必在七个地方各补一行 —— 漏掉一处就泄漏到进程结束，而漏在测试夹具
# 里则是上一个用例的值串到下一个用例。
# 存名字而不是存 dict 对象，并在调用时解析：测试会 monkeypatch 掉其中某一张表
# （`monkeypatch.setattr(mcp_client, '_pending_actions', {})`），而一个在 import 时
# 就抓住了原对象的元组会继续清理那个**没人再看**的旧 dict —— 清理看起来跑了，实际
# 一条也没清掉。
_PENDING_TABLE_NAMES: tuple[str, ...] = (
    '_pending_actions', '_pending_started', '_pending_results', '_pending_timeouts',
    '_pending_tools', '_pending_resources', '_pending_owner',
    '_pending_background', '_pending_silent',
)


def pending_tables() -> tuple[dict, ...]:
    """当前所有按 action_id 分表的 pending side table。"""
    return tuple(globals()[name] for name in _PENDING_TABLE_NAMES)

# 动作"有结局了"的订阅者。原本没有单一观察点：完成回调分散在 start.py 的
# /api/acp/complete 和下面 WS 分支两处，各自直接 .set() 那个 Event；而超时/取消走的是
# _forget_pending，跟前两者毫无关系。想知道"嘴什么时候空出来"只能去轮询。
#
# 沉默计时需要精确的"说完了"时刻（从**开始**播算的话，一段 134 秒的播报刚说完就会立刻
# 判超时），所以三条路统一在这里发通知：完成走 mark_action_complete，超时/取消走
# _forget_pending。订阅者自己再判一次资源是否真空了 —— 通知可能早于实际空闲，多个嘴
# 同时在播时第一个完成也不等于说完了。
_settle_listeners: list = []


def on_action_settled(fn) -> None:
    """注册"某个动作有结局了"的回调（完成 / 超时 / 取消都会触发）。

    回调签名 fn(action_id, resource)。异常会被吞掉并打日志 —— 一个订阅者出问题不该
    影响 ACP 本身的解锁。
    """
    _settle_listeners.append(fn)


_register_listeners: list = []


def on_action_registered(fn) -> None:
    """注册"一个异步动作开始了"的回调。签名 `fn(action_id, tool, args, resource)`。

    和 `on_action_settled` 对称，存在的理由是**结算时已经查不到这些了**：
    `_forget_pending` 必须先拆表再通知（见那里的注释），所以超时 / 取消路径上的订阅者
    拿不到工具名和派发参数。订阅者想知道"这个动作是什么"，只能在它开始的时候记下来。

    参数原样交出去，不做解释。基准测试要从里面认出一段路的目标是哪一站，而参数名
    各家不同（天轶 `tag_name`、仿真器 `label`）—— 在这里挑一个名字出来，等于把某一家
    驱动的 schema 焊进 ACP 层。
    """
    _register_listeners.append(fn)


def _notify_registered(action_id: str, tool: str, args: dict, resource) -> None:
    for fn in _register_listeners:
        try:
            fn(action_id, tool, args, resource)
        except Exception as e:
            print(f'[acp] register listener failed: {e}')


def pending_result(action_id: str) -> dict | None:
    """完成回调带回来的 payload。超时 / 取消路径上是 None —— 那条路查 `action_outcome`。"""
    return _pending_results.get(action_id)


def _notify_settled(action_id: str, resource=None) -> None:
    """`resource` 显式传入，因为 _forget_pending 是先拆表再通知的（见那里的注释），
    这时候已经查不到这个 action 占用过什么了。"""
    if resource is None:
        resource = _pending_resources.get(action_id)
    for fn in _settle_listeners:
        try:
            fn(action_id, resource)
        except Exception as e:
            print(f'[acp] settle listener failed: {e}')


def mark_action_complete(action_id: str, payload: dict) -> bool:
    """把一个 pending 标记为完成：记结果、解锁等待者、通知订阅者。

    两处完成入口（HTTP 回调 / WS action_complete 事件）都必须走这里，否则订阅者会漏掉
    其中一条路上的完成事件。注意**不删** _pending_actions 那一项 —— 晚到的 waiter 还要
    读 _pending_results，回收是 barrier 的事（见 resource_actually_busy）。
    """
    if action_id not in _pending_actions:
        return False
    _pending_results[action_id] = payload
    _pending_actions[action_id].set()
    _notify_settled(action_id)
    return True


# ── 次序：谁发起的动作 ────────────────────────────────────────────────────────
#
# Resource exclusion answers "may these two run at once"; it cannot answer "must
# this one finish first". Those are different questions and only the second one
# knows about intent.
#
# "先说'我要起来了'再起身" is an *ordering* requirement. mouth and leg are different
# channels, so exclusion permits the overlap — and before the barrier was scoped by
# resource, the global barrier forbade it by accident. Neither is a real answer: the
# same pair of tools must overlap when it is a gesture accompanying speech and must
# not when it is a warning preceding motion. The tools are identical; only the intent
# differs, and the intent lives in whoever emitted the calls.
#
# So ordering is enforced *within one agent's own sequence of calls* — the LLM emitted
# them in an order and that order is the script — and NOT across independent agents,
# which share no intent and whose unrelated actions must not block each other.
# `PARALLEL_PARAM` lets the emitter opt a single call out of its own ordering.
CONTEXT_MAIN = 'main'
current_agent_context: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    'acp_current_agent_context', default=CONTEXT_MAIN
)

# Parameter the harness injects into every acting tool's schema. Not declared by
# drivers: it is a property of *this call*, not of the hardware, so asking 14 drivers
# to carry it would be putting caller intent in the wrong layer. Stripped before the
# call leaves for the device.
#
# Default false, deliberately. A model does not reason about concurrency unless made
# to; left to itself it writes calls as if they were sequential, because that is how
# the text reads. So sequential is what it gets unless it says otherwise, and the
# unsafe direction — a warning overlapping the motion it warns about — is the one that
# requires an explicit request.
PARALLEL_PARAM = 'concurrent'

# ── ACP: 物理资源互斥 ─────────────────────────────────────────────────────────
#
# The barrier used to be global: any pending action blocked any acting tool. That
# conflates two unrelated things — "I need X's result before Y" (causality) and "X
# and Y both need the mouth" (exclusion) — and implements neither, arriving instead
# at "everyone waits for everyone". Speaking blocked navigating; one subagent
# speaking blocked every other subagent's every actuator call, on unrelated
# hardware. With subagents newly honouring the barrier at all, that would have
# collapsed N concurrent agents into an effective 1.
#
# What is genuinely mutually exclusive on a robot is a *physical channel* — one
# mouth, one chassis, one left arm — not "all actuators". Drivers declare theirs as
# `x-resource` next to `x-completion`; robotera/q5_bundle already splits base, arm,
# leg and waist into separate tools, which the global barrier serialised for no
# reason.
#
# Undeclared (`None`) means exclusive against everything. That is the conservative
# reading and it is deliberate: every driver that has not declared keeps exactly its
# old behaviour, so this can land without touching all fourteen of them at once.


def parse_resources(raw) -> frozenset | None:
    """Normalise a tool's `x-resource` into a set of channel names.

    Accepts a bare string (`"mouth"`) or a list (`["base", "arm_l"]`). Returns None
    for anything undeclared, empty or malformed — all of which mean "assume this
    conflicts with everything" rather than "conflicts with nothing", because a
    typo in a driver schema must not silently unlock parallel actuation.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        names = [raw]
    elif isinstance(raw, (list, tuple, set, frozenset)):
        names = list(raw)
    else:
        return None
    clean = {n.strip() for n in names if isinstance(n, str) and n.strip()}
    return frozenset(clean) or None


def resources_conflict(want: frozenset | None, held: frozenset | None) -> bool:
    """Whether a call wanting `want` must wait for a pending action holding `held`."""
    if want is None or held is None:
        return True          # 任一侧未声明 → 保守当作互斥
    return bool(want & held)


def conflicting_pending(want: frozenset | None) -> list[str]:
    """Pending action_ids whose resources clash with `want`, in registration order."""
    return [
        aid for aid in _pending_actions
        if resources_conflict(want, _pending_resources.get(aid))
    ]


def resource_actually_busy(want: frozenset | None) -> bool:
    """这些资源**此刻**是不是真被占着 —— 用于「现在能不能说话」这类即时判断。

    与 `conflicting_pending` 的区别很关键：完成回调（/api/acp/complete 或 WS 的
    action_complete）只做 `_pending_actions[aid].set()`，**故意不删**这一项，好让晚到的
    waiter 还能读到结果；真正的删除发生在某个 barrier 等到它的时候。所以一个早就播完的
    action 会一直留在 `_pending_actions` 里，直到下一次 barrier 顺手回收它。

    对 barrier 本身没问题（它 await 一个已经 set 的 Event，瞬间返回并完成回收），但对
    「嘴现在空不空」就是错的。Orin5 上实测：一句播报 17:03:19 发出、17:03:24 完成回调就
    到了，可那一项直到 17:05:58 才被回收 —— 中间 2 分 34 秒里嘴明明是空的，却一直被判成
    忙，期间所有自动播报被静默跳过。

    因此这里要跳过 Event 已经 set 的那些：它们已经完成，只是还没被回收。
    """
    for aid in conflicting_pending(want):
        ev = _pending_actions.get(aid)
        if ev is not None and not ev.is_set():
            return True
    return False


def cancellable_by(scope: frozenset | None) -> list[str]:
    """一次打断**有权**取消哪些 pending。

    原先打断根本没有范围：两处都是 `for aid in list(_pending_actions.keys())` 全杀。
    于是「别说了」会把正在播的音乐的 pending 也标成 cancelled —— 播放器还在放，而
    agent-core 已经认为这条通道空了，后面没有任何东西知道音乐还在响。

    * `scope=None`（整体打断 / 急停）→ 除后台动作外的全部。后台动作不是执行危险，
      急停不该连歌一起掐；要停歌有 on_interrupt_music。
    * 否则 → 资源与 scope 有交集的，**加上**没申报资源的那些。后者是为了让没申报
      `x-resource` 的驱动保持今天的行为：它们本来就被当作与一切互斥，如果打断反而
      碰不到它们，就会留下一个谁也清不掉的 pending。
    """
    out = []
    for aid in _pending_actions:
        if _pending_background.get(aid):
            continue
        if scope is None:
            out.append(aid)
            continue
        held = _pending_resources.get(aid)
        if held is None or (held & scope):
            out.append(aid)
    return out


def pendings_to_wait_for(want: frozenset | None, *, owner: str,
                         concurrent: bool) -> list[str]:
    """Everything a call must wait for, in registration order.

    Two independent reasons to wait, and they answer different questions:

    * **resource conflict** — the hardware cannot do both. Always enforced; a caller
      cannot opt out, because `concurrent=True` is a statement about intent, not a
      claim that one chassis can drive two ways at once.
    * **own ordering** — this agent already started something and has not asked for
      overlap, so the order it emitted its calls in is honoured. Skipped for actions
      started by a *different* context: independent agents share no script, and
      making them wait on each other is what collapsed N subagents into one.
    """
    out = []
    for aid in _pending_actions:
        # 后台动作在**两条**理由之前就被放过。资源那条好理解；真正要紧的是下面
        # 「自己的顺序」那条 —— 它跟通道无关，只看是不是同一个 agent 起的，所以一首
        # 在播的歌会把主 agent 的**下一次任意调用**（说话、移动、什么都算）堵到歌放完。
        # 这比堵住 finish 严重得多，也是 background 这个标志存在的真正原因。
        if _pending_background.get(aid):
            continue
        if resources_conflict(want, _pending_resources.get(aid)):
            out.append(aid)
        elif not concurrent and _pending_owner.get(aid, CONTEXT_MAIN) == owner:
            out.append(aid)
    return out


def take_parallel_flag(args: dict) -> bool:
    """Pop `concurrent` out of a call's arguments and return it.

    Popped, not read: the parameter is injected by the harness and means nothing to
    the device, so forwarding it would show up as an unexpected field in a driver's
    schema validation.
    """
    if not isinstance(args, dict):
        return False
    return bool(args.pop(PARALLEL_PARAM, False))


def _forget_pending(aids, outcome: str | None = None) -> None:
    """Drop every per-action side table for `aids`, recording how each ended.

    One helper rather than the same four pops repeated at each exit: the pending
    bookkeeping is spread over five dicts now, and a cleanup path that forgets one
    of them leaks it for the lifetime of the process.

    `outcome` ('completed' | 'timeout' | 'cancelled' | 'barge_in') is remembered in
    `_action_outcomes` after the pending itself is gone. Without that the two
    outcomes are indistinguishable a moment later: the timeout path clears pending
    and lets the caller proceed exactly as success does, so an action whose
    completion callback never arrived looks, downstream, like one that played. That
    is what lets a delegation report a line as spoken when nothing was heard.
    """
    settled = []
    for aid in aids:
        if outcome:
            _record_outcome(aid, outcome)
        settled.append((aid, _pending_resources.get(aid)))
        for table in pending_tables():
            table.pop(aid, None)

    # 超时 / 取消也是"这个动作有结局了" —— 不在这里通知的话，一次超时的播报之后再没有
    # 任何事件会让沉默计时重新开始，播报就永久静音了。
    #
    # **必须在上面那些 pop 之后通知**：订阅者会去判"资源现在真空了吗"，而超时的 Event
    # 从来没有被 set 过，只要这一项还挂在 _pending_actions 里就仍然算占用 —— 在 pop
    # 之前通知，订阅者看到的是"还在说话"，于是什么都不做。
    for aid, res in settled:
        _notify_settled(aid, res)


# Terminal state of recently finished actions, so a caller can still ask "did that
# actually play?" after the pending is gone. Bounded — this is a diagnostic tail,
# not a ledger, and an agent that never asks must not grow it without limit.
_ACTION_OUTCOME_CAP = 512
_action_outcomes: "collections.OrderedDict[str, dict]" = collections.OrderedDict()


def _record_outcome(action_id: str, status: str) -> None:
    entry = {'status': status, 'tool': _pending_tools.get(action_id, '')}
    _action_outcomes.pop(action_id, None)
    _action_outcomes[action_id] = entry
    while len(_action_outcomes) > _ACTION_OUTCOME_CAP:
        _action_outcomes.popitem(last=False)


def action_outcome(action_id: str) -> dict | None:
    """Terminal state of a finished action, or None if still pending / evicted."""
    return _action_outcomes.get(action_id)


# ── 内部 JSON-RPC 助手 ─────────────────────────────────────────────────────────

# Key under which _jrpc reports a JSON-RPC `error` object. Callers that only look
# for their own keys (`content`, `tools`, ...) behave exactly as before — they see
# a dict without those keys, which is what `{}` gave them. Callers that care read
# this key.
JRPC_ERROR_KEY = '_jrpc_error'


async def _jrpc(session: aiohttp.ClientSession, url: str, method: str, params: dict, req_id: int = 1) -> dict:
    """Send one JSON-RPC request. On an `error` response, report it, don't drop it.

    This used to be `return data.get('result', {})`, which discarded the `error`
    object outright — so a driver that correctly answered
    `-32601 Unknown tool: move` came back as `{}`, and `call_tool` handed the
    model `"{}"`: indistinguishable from a successful call returning nothing.
    Observed on R1 with locomotion: the robot never moved, the model announced
    "好的，我要转身了", and when told it had not moved it retried the identical
    bad call, because nothing in the transcript said anything had failed.
    """
    payload = {'jsonrpc': '2.0', 'id': req_id, 'method': method, 'params': params}
    async with session.post(url, json=payload) as resp:
        data = await resp.json(content_type=None)
    if isinstance(data, dict) and data.get('error') is not None and 'result' not in data:
        return {JRPC_ERROR_KEY: data['error']}
    return data.get('result', {})


def _to_openai_schema(mcp_id: str, tool: dict) -> list[dict]:
    """把 MCP tool 定义转成 OpenAI function calling schema。

    如果 inputSchema 包含 x-action-params，则拆分为每个 action 一个独立 schema。
    返回 list[dict]，无拆分时为单元素 list。
    """
    input_schema = tool.get('inputSchema') or {'type': 'object', 'properties': {}}
    action_params = input_schema.get('x-action-params')

    if not action_params:
        # Strip framework-only `x-hooks` (which may carry per-process `_hook_token` secrets)
        # from the LLM-facing parameters copy while leaving raw `tool['inputSchema']` untouched
        # for `hooks.register()`.
        llm_params = (
            {k: v for k, v in input_schema.items() if k != 'x-hooks'}
            if isinstance(input_schema, dict) else input_schema
        )
        name = f'mcp__{mcp_id}__{tool["name"]}'
        return [{
            'name':        name,
            'description': tool.get('description', ''),
            'parameters':  llm_params,
        }]

    # 按 action 拆分：每个 action 生成独立的 function schema
    all_props = input_schema.get('properties', {})
    all_required = set(input_schema.get('required', []))
    tool_desc = tool.get('description', '')
    schemas = []

    for action_name, action_def in action_params.items():
        param_keys = action_def.get('params', [])
        action_desc = action_def.get('description', action_name)

        # 只保留该 action 对应的参数（不含 action 字段本身）
        props = {k: all_props[k] for k in param_keys if k in all_props}
        # An action can require parameters that sibling actions do not take.
        # Keep the legacy tool-wide requirements when no override is declared.
        action_required = action_def.get('required', all_required)
        required = [k for k in param_keys if k in action_required]

        schemas.append({
            'name':        f'mcp__{mcp_id}__{tool["name"]}__{action_name}',
            'description': f'{tool_desc} — {action_desc}',
            'parameters':  {
                'type': 'object',
                'properties': props,
                'required': required,
            },
        })

    return schemas


def declared_read_only(tool: dict, action: str | None = None) -> bool | None:
    """Whether a tool (or one of its split actions) declares that it only reads.

    `True`/`False` when declared, `None` when not — the caller then falls back on
    its own rule. An action's `readOnly` in `x-action-params` wins over the
    tool-wide MCP annotation `annotations.readOnlyHint`.

    The layer rule in `peer/tools.py` takes the whole perception layer as
    read-only, which stopped being true once a perception card could also delete
    data: `table_db`'s `drop_table` and `delete` sit beside `select` on one card.
    """
    if action is not None:
        action_def = ((tool.get('inputSchema') or {}).get('x-action-params') or {}).get(action) or {}
        if isinstance(action_def.get('readOnly'), bool):
            return action_def['readOnly']
    hint = (tool.get('annotations') or {}).get('readOnlyHint')
    return hint if isinstance(hint, bool) else None


# ── 连接单个 MCP ───────────────────────────────────────────────────────────────

async def _connect_one(mcp_id: str, name: str, url: str, render_hint: str) -> None:
    timeout = aiohttp.ClientTimeout(total=8)
    schemas: dict[str, dict] = {}
    tools:   list[str]       = []
    tool_meta: dict[str, dict] = {}   # schema_name → {type, action_enum}
    split_map:  dict[str, dict] = {}  # split_schema_name → {tool, action}
    tool_groups: dict[str, list] = {} # original_tool_name → [split_schema_names]
    input_schemas: dict[str, dict] = {}  # schema_name → 原始 MCP inputSchema（用于参数校验）

    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            # 1. initialize
            await _jrpc(session, url, 'initialize', {
                'protocolVersion': '2024-11-05',
                'capabilities':    {},
                'clientInfo':      {'name': 'phanthy-motus', 'version': '1.0'},
            })

            # 2. tools/list
            result = await _jrpc(session, url, 'tools/list', {})
            from commerce.gate import parse_payable_spec
            for tool in result.get('tools', []):
                tool_schemas = _to_openai_schema(mcp_id, tool)
                tools.append(tool['name'])
                raw_input_schema = tool.get('inputSchema') or {'type': 'object', 'properties': {}}
                payable_spec = parse_payable_spec(raw_input_schema)

                if len(tool_schemas) == 1:
                    # 未拆分：保持原有行为
                    schema = tool_schemas[0]
                    schemas[schema['name']] = schema
                    input_schemas[schema['name']] = raw_input_schema
                    action_enum = raw_input_schema.get('properties', {}).get('action', {}).get('enum')
                    tool_meta[schema['name']] = {
                        'type': tool.get('type'),
                        'action_enum': action_enum,
                        'has_config_schema': bool(tool.get('configSchema')),
                        'completion': raw_input_schema.get('x-completion'),
                        'resource': parse_resources(raw_input_schema.get('x-resource')),
                        'read_only': declared_read_only(tool),
                        'payable': payable_spec,
                        'mcp_id': mcp_id,
                        'tool_name': tool['name'],
                    }
                else:
                    # 拆分：多个 sub-schemas
                    group = []
                    for schema in tool_schemas:
                        schemas[schema['name']] = schema
                        # 拆分后用 schema 中的 parameters 作为 inputSchema
                        input_schemas[schema['name']] = schema.get('parameters', {'type': 'object', 'properties': {}})
                        tool_meta[schema['name']] = {
                            'type': tool.get('type'),
                            'action_enum': None,
                            'has_config_schema': bool(tool.get('configSchema')),
                            'completion': raw_input_schema.get('x-completion'),
                            'resource': parse_resources(raw_input_schema.get('x-resource')),
                            'payable': payable_spec,
                            'mcp_id': mcp_id,
                            'tool_name': tool['name'],
                        }
                        # 解析 action name（最后一段 __）
                        action_name = schema['name'].split('__')[-1]
                        tool_meta[schema['name']]['read_only'] = declared_read_only(tool, action_name)
                        split_map[schema['name']] = {
                            'tool': tool['name'],
                            'action': action_name,
                        }
                        group.append(schema['name'])
                    tool_groups[tool['name']] = group

            online = True
        except Exception as e:
            online = False

    registry[mcp_id] = {
        'name':          name,
        'url':           url,
        'online':        online,
        'tools':         tools,
        'render_hint':   render_hint,
        'schemas':       schemas,
        'tool_meta':     tool_meta,
        'split_map':     split_map,
        'tool_groups':   tool_groups,
        'input_schemas': input_schemas,
        # "A full connect has happened for this device." The heartbeat in
        # api/mcp_manage.py reads this to decide whether to call us, because it
        # is the *connect* that matters, not any one key it leaves behind —
        # notably the SSE subscription started just below, which nothing else
        # sets up. Only set when the connect actually reached the device:
        # a failed attempt must be retried on the next heartbeat.
        'connected':     online,
    }

    # 3. 后台订阅 SSE 事件流（非阻塞）
    if online:
        _start_sse(mcp_id, url)


# mcp_id → 该设备当前的 SSE 订阅 task。
#
# 必须有人记着它：`_connect_one` 不止在启动时跑一次，`api/mcp_manage.py` 的心跳
# 分支在 registry 缺 input_schemas 时也会再调一次。原来每调一次就 create_task 一个
# 新的订阅循环，而旧的谁也不认识、永远不退出，于是每次心跳泄漏一个 task。
#
# 天轶实测：驱动日志里 `GET /mcp/sse → 404` 的速率逐小时递增 39k → 52k → 60k →
# 67k → 74k 每小时（约 20 req/s），agent-core 一重启立刻归零再重新爬。心跳 30s 一次
# ⇒ 每小时多 120 个 task，每个退避到 60s 上限 ⇒ 每小时多约 2 req/s，和实测吻合。
# 这些 404 占了那台机器驱动日志的 98.5%（310262 / 315088 行）。
_sse_tasks: dict[str, asyncio.Task] = {}

# mcp_id → the sse url we already reported as absent, so "this server has no SSE
# endpoint" is said once per device rather than once per reconnect. Keyed by url
# too: a device that moves to a new port deserves to be reported again.
_sse_absent: dict[str, str] = {}


def _start_sse(mcp_id: str, url: str) -> None:
    """(重)启动一个设备的 SSE 订阅，先取消上一个。"""
    old = _sse_tasks.pop(mcp_id, None)
    if old is not None and not old.done():
        old.cancel()
    _sse_tasks[mcp_id] = asyncio.create_task(
        _subscribe_sse(mcp_id, url), name=f'sse:{mcp_id}')


def stop_sse(mcp_id: str | None = None) -> None:
    """取消 SSE 订阅：给 mcp_id 就取消那一个，不给就全部。"""
    ids = [mcp_id] if mcp_id else list(_sse_tasks)
    for i in ids:
        task = _sse_tasks.pop(i, None)
        if task is not None and not task.done():
            task.cancel()


async def _subscribe_sse(mcp_id: str, url: str) -> None:
    """长连接订阅 MCP 的 SSE 事件流，推到 event_bus。重连策略：指数退避最多 60s。"""
    sse_url   = url.rstrip('/') + '/sse'
    delay     = 2.0
    timeout   = aiohttp.ClientTimeout(total=None, sock_read=60)
    # 404 = 这个 server 根本没有 SSE 端点。15 个驱动里只有 4 个实现了 `/mcp/sse`，
    # 所以这是常态而不是故障，重试多少次都不会变成 200。连着两次就收工，等下一次
    # `_connect_one`（重连、重新注册）再决定要不要重新订阅。
    #
    # 5xx 之类不在此列：那是「现在不行」，退避重试是对的。
    missing = 0

    while True:
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(sse_url) as resp:
                    if resp.status == 404:
                        missing += 1
                        if missing >= 2:
                            # Once per device, not once per reconnect. This line
                            # was the second-biggest source of noise in
                            # agent-core's own log (206 lines in 1642) because
                            # `_connect_one` re-ran every 30s — the churn is
                            # fixed separately, but "this server has no SSE" is
                            # a standing fact either way and does not improve by
                            # being repeated.
                            if _sse_absent.get(mcp_id) != sse_url:
                                _sse_absent[mcp_id] = sse_url
                                print(f'[mcp] {mcp_id}: no SSE endpoint at {sse_url} '
                                      f'(404) — not subscribing')
                            return
                        await asyncio.sleep(delay)
                        continue
                    if resp.status >= 400:
                        await asyncio.sleep(delay)
                        delay = min(delay * 2, 60)
                        continue
                    delay = 2.0
                    missing = 0
                    async for line in resp.content:
                        line = line.decode().strip()
                        if not line.startswith('data:'):
                            continue
                        raw = line[5:].strip()
                        try:
                            msg = json.loads(raw)
                            text    = msg.get('text') or msg.get('message') or raw
                            payload = msg.get('payload', {})
                        except json.JSONDecodeError:
                            text    = raw
                            payload = {}

                        # ACP: action_complete 事件 → 解锁 sync() 等待
                        msg_type = msg.get('type') if isinstance(msg, dict) else None
                        if msg_type == 'action_complete':
                            action_id = msg.get('action_id') or payload.get('action_id')
                            if action_id:
                                # 和 /api/acp/complete 一样：先问静默，再标记完成。
                                if completion_is_silent(action_id):
                                    if isinstance(msg, dict):
                                        msg['silent'] = True
                                    if isinstance(payload, dict):
                                        payload['silent'] = True
                                mark_action_complete(action_id, msg)

                        await event_bus.enqueue(
                            source  = f'mcp:{mcp_id}',
                            text    = text,
                            payload = payload,
                        )
        except asyncio.CancelledError:
            return
        except Exception:
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)


# ── 初始化所有配置的 MCP ───────────────────────────────────────────────────────

async def init_all() -> None:
    """在启动时并行连接所有 services.mcp 配置项。"""
    mcp_list = config.main.get('services', {}).get('mcp', [])
    tasks = [
        _connect_one(
            mcp_id      = m['id'],
            name        = m.get('name', m['id']),
            url         = m.get('url', ''),
            render_hint = m.get('render_hint', ''),
        )
        for m in mcp_list
        if m.get('transport', 'http') == 'http' and m.get('url')
    ]
    if tasks:
        await asyncio.gather(*tasks)

    # Register internal MCPs (transport='internal') into registry for tool schema lookup
    _register_internal_mcps()


def _register_internal_mcps():
    """Register internal MCPs (agentcore, channel) into registry so their
    tool schemas are available for _get_bound_tool_schemas() in llm.py."""
    from commerce.gate import parse_payable_spec
    mcp_list = config.main.get('services', {}).get('mcp', [])
    for m in mcp_list:
        if m.get('transport') != 'internal':
            continue
        mcp_id = m.get('id', '')
        if not mcp_id or mcp_id in registry:
            continue
        tools = m.get('tools', [])
        tool_names = []
        schemas = {}
        input_schemas = {}
        tool_meta = {}
        split_map = {}
        tool_groups = {}
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            tool_name = tool.get('name', '')
            if tool_name:
                tool_names.append(tool_name)
            full_name = f'mcp__{mcp_id}__{tool_name}'
            raw_input = tool.get('inputSchema', {'type': 'object', 'properties': {}})
            # Always keep raw inputSchema under the base full_name so model_actions() can inspect action.enum
            input_schemas[full_name] = raw_input
            if isinstance(raw_input, dict) and raw_input.get('x-action-params'):
                group = []
                for sub_schema in _to_openai_schema(mcp_id, tool):
                    sname = sub_schema['name']
                    act = sname.split('__')[-1]
                    schemas[sname] = sub_schema
                    input_schemas[sname] = sub_schema.get('parameters', {'type': 'object', 'properties': {}})
                    tool_meta[sname] = {
                        'type': tool.get('type'),
                        'action_enum': None,
                        'has_config_schema': bool(tool.get('configSchema')),
                        'read_only': declared_read_only(tool, act),
                        'mcp_id': mcp_id,
                        'tool_name': tool_name,
                        'payable': parse_payable_spec(raw_input),
                    }
                    split_map[sname] = {'tool': tool_name, 'action': act}
                    group.append(sname)
                tool_groups[tool_name] = group
            else:
                schema = {
                    'name': full_name,
                    'description': tool.get('description', ''),
                    'parameters': raw_input,
                }
                schemas[full_name] = schema
        registry[mcp_id] = {
            'online': True,
            'transport': 'internal',
            'tools': tool_names,
            'schemas': schemas,
            'input_schemas': input_schemas,
            'tool_meta': tool_meta,
            'tool_groups': tool_groups,
            'split_map': split_map,
        }


# ── 工具调用 ────────────────────────────────────────────────────────────────────

def _get_tool_config(mcp_id: str, tool_name: str) -> dict | None:
    """查找 per-tool 持久化 config（由前端 sidebar 保存）。"""
    return config.main.get(f'tool_config:{mcp_id}:{tool_name}', None)


async def _transfer_file_args(
    mcp_id: str, url: str, input_schema: dict, args: dict
) -> tuple[dict, str | None]:
    """Send any `format: file` argument to the target service; rewrite the path.

    Returns `(args, error)`. `error` is a message for the model when the file
    cannot be handed over — it must not fall through to the tool, or the tool
    reports "cannot read <path>" and the model retries with another path it
    invented, which is the loop this exists to break.

    Already-remote values are left alone: an operator who used the canvas picker
    has a path in the *target's* namespace, and re-sending it would fail (it does
    not exist here). The test is simply whether the file exists locally.
    """
    properties = (input_schema.get('properties') or {})
    file_keys = [
        key for key, spec in properties.items()
        if isinstance(spec, dict) and spec.get('format') == 'file'
    ]
    if not file_keys:
        return args, None

    import os

    updated = dict(args)
    for key in file_keys:
        local_path = updated.get(key)
        if not local_path or not isinstance(local_path, str):
            continue
        if not os.path.isfile(local_path):
            # Not a local file. Either it is already the target's path (the
            # canvas picker's output, or a second call reusing an earlier
            # result), or the model invented it. Let the tool answer — it knows
            # its own filesystem, and its error names the upload mechanism.
            continue
        try:
            remote_path = await _push_file(mcp_id, url, local_path)
        except Exception as error:  # noqa: BLE001 - reported to the model
            return updated, (
                f'Error: could not send {local_path!r} to {mcp_id}: {error}. '
                f'The service may be running an image without the /file/upload '
                f'endpoint; check its version, or pass a URL if the tool takes one.'
            )
        print(f'[mcp] {key}: sent {local_path} → {mcp_id}:{remote_path}')
        updated[key] = remote_path
    return updated, None


async def _push_file(mcp_id: str, url: str, local_path: str) -> str:
    """Upload one local file to a service's /file/upload; return its path there.

    Streams from disk rather than reading the file in: a photo can be tens of
    megabytes and this process runs on a 7.4 GB robot alongside everything else.
    """
    import os

    base = url.rsplit('/mcp', 1)[0] if url.endswith('/mcp') else url.rstrip('/')
    endpoint = f'{base}/file/upload'

    import auth
    token = auth.get_token()
    headers = {'X-Access-Token': token} if token else {}

    form = aiohttp.FormData()
    with open(local_path, 'rb') as handle:
        form.add_field('file', handle, filename=os.path.basename(local_path))
        timeout = aiohttp.ClientTimeout(total=180)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(endpoint, data=form, headers=headers) as resp:
                text = await resp.text()
                if resp.status != 200:
                    raise RuntimeError(f'HTTP {resp.status}: {text[:300]}')
                payload = json.loads(text)
    if not payload.get('ok') or not payload.get('path'):
        raise RuntimeError(payload.get('error') or 'upload rejected')
    return payload['path']


def canonical_tool_name(full_name: str) -> str:
    """Normalize a doubled MCP-id tool name back to its canonical form.

    Observed on U1: the model called `mcp__channel__channel__channel_reply`
    instead of `mcp__channel__channel_reply`. Keep this conservative — only
    strip the repeated `<mcp_id>__` prefix when `full_name` is not already in
    `split_map` or declared as a bare tool, and the remainder after the last
    `__` is a declared tool of `mcp_id`.

    Do not call this from a consumer. `normalize_tool_call_names()` below is the
    single place a model-written name is repaired; everything downstream of the
    LLM boundary — `call_tool`, `offered_name`, `_needs_barrier`, `_is_sensor`,
    `resolve_tool_binding`, the recorded history — is entitled to assume the name
    it holds is already canonical.
    """
    if not isinstance(full_name, str) or not full_name.startswith('mcp__'):
        return full_name
    parts = full_name.split('__', 2)
    if len(parts) != 3:
        return full_name
    _, mcp_id, tool_name = parts
    info = registry.get(mcp_id) or {}
    if full_name in (info.get('split_map') or {}):
        return full_name
    declared_tools = info.get('tools') or []
    if tool_name in declared_tools or '__' not in tool_name:
        return full_name
    candidate_tool, _, candidate_action = tool_name.rpartition('__')
    if candidate_tool == mcp_id and candidate_action in declared_tools:
        return f'mcp__{mcp_id}__{candidate_action}'
    return full_name


def normalize_tool_call_names(tool_calls: list) -> dict:
    """Repair the model's tool-call names **in place**, once, at the LLM boundary.

    Returns `{tool_call_id: name_the_model_actually_wrote}` for every call that was
    repaired, so the dispatcher can tell the model what it got wrong.

    Two reasons this lives at the boundary rather than inside each consumer.

    **One repair site, not N.** The consumers of a tool name are `call_tool`,
    `offered_name`, `resolve_tool_binding`, `_needs_barrier`, `_is_utterance`,
    `_is_sensor`, the activity stream and the recorded history — and normalizing in
    each makes every future consumer responsible for remembering. `offered_name`
    already shows how that ends: its docstring promises "认的写法和 call_tool 的纠错
    一致" and it had silently stopped matching one of them, so a name call_tool
    would have recovered was refused as "本轮不可用 —— 设备离线" instead.

    **The model has to see the correction.** The names are rewritten on the same
    dicts that go into `turn_messages`, so the assistant message the model reads
    back next round carries the corrected spelling rather than the one it invented.
    Repairing silently, and leaving the bad name in history beside a successful
    result, teaches the model that the bad name works — on U1 it reused it for the
    rest of the conversation.
    """
    repaired = {}
    for call in tool_calls or []:
        fn = (call or {}).get('function') or {}
        raw = fn.get('name')
        if not isinstance(raw, str):
            continue
        canonical = canonical_tool_name(raw)
        if canonical != raw:
            fn['name'] = canonical
            repaired[call.get('id', '')] = raw
    return repaired


def renamed_note(bad: str, good: str) -> str:
    """What to append to the tool result of a call whose name had to be repaired.

    Lives here, beside the repair itself, because both agent loops append it and a
    second copy of the wording is exactly the kind of duplication that lets the two
    paths drift.
    """
    return (f'[note] You called it `{bad}` — that is not a tool name, you repeated '
            f'the MCP id. The tool is `{good}`, and this call was dispatched to it. '
            f'Use the correct name from the tool list.')


def offered_name(full_name: str, offered: set) -> bool:
    """模型写出的工具名，是不是这一轮真的给了它的某个工具。

    给模型的工具表只含「接到决策核心、且设备在线」的工具（event/llm.py
    `_get_bound_tool_schemas`），但执行时以前不核对：模型照着历史里的旧调用写出
    一个离线设备、或画布上根本没接的工具名，call_tool 照样发出去。离线的结果是一个
    连接错误；没接的结果是画布这道闸被绕过 —— 包括没接到决策核心的执行器。

    认的写法和 call_tool 的纠错一致，但只在 `offered` 里找：
      - 原样就在表里；
      - `mcp__<id>__<tool>__<action>`，而表里给的是没拆的 `mcp__<id>__<tool>`；
      - `mcp__<id>__<action>`（模型漏了工具那一段），表里恰好只有一个以它结尾的拆分名。

    `full_name` 到这里已经是规范名 —— 重复 mcp_id 之类的错拼在 LLM 边界上由
    `normalize_tool_call_names()` 统一修过了，这里不再认第二套写法。
    """
    if full_name in offered:
        return True
    parts = full_name.split('__', 2)
    if len(parts) != 3 or parts[0] != 'mcp':
        return False
    _, mcp_id, rest = parts
    prefix = f'mcp__{mcp_id}__'
    if '__' in rest and prefix + rest.split('__', 1)[0] in offered:
        return True
    dropped = [n for n in offered if n.startswith(prefix) and n.endswith(f'__{rest}')
               and n.count('__') == 3]
    return len(dropped) == 1


class ToolCallError(str):
    """A `str` subclass marking a failed `call_tool` result.

    Preserves full `str` compatibility for all existing callers (LLM tool-role
    messages, JSON serialization, string comparisons) while letting callers
    distinguish tool failures structurally without guessing from localized text.
    """


async def call_tool(full_name: str, args: dict) -> str:
    """
    调用 MCP 工具。full_name 格式: 'mcp__<mcp_id>__<tool_name>'
    或拆分后的格式: 'mcp__<mcp_id>__<tool_name>__<action>'

    返回工具结果的文本表示（用于填入 tool role 消息）。
    图片内容返回 OpenAI multi-modal list。
    """
    # `full_name` 是规范名：模型写的名字在 LLM 边界上就由
    # `normalize_tool_call_names()` 修过了，其余调用方（peer/delegation、
    # api/mcp_manage、canvas）都是自己拼出来的。这里再修一遍只会让"哪里负责纠错"
    # 这件事散到第二个地方去。
    # 优先查找 split_map（拆分工具的反向解析）
    mcp_id = None
    tool_name = None
    for mid, info in registry.items():
        split = info.get('split_map', {}).get(full_name)
        if split:
            mcp_id = mid
            tool_name = split['tool']
            args = {**args, 'action': split['action']}
            break

    if mcp_id is None:
        # 原有逻辑：3-part split
        parts = full_name.split('__', 2)
        if len(parts) != 3:
            return ToolCallError(f'工具名格式错误: {full_name}')
        _, mcp_id, tool_name = parts

        # A split tool's real name has four segments
        # (`mcp__<id>__loco__move`), and models sometimes emit the action
        # without the tool segment (`mcp__<id>__move`). That used to fall
        # through here as tool_name='move' with no `action` injected, so the
        # driver got a tool it does not have and the call silently did nothing.
        # Recover when the action name is unambiguous, and say so rather than
        # guessing quietly.
        info_probe = registry.get(mcp_id) or {}
        if tool_name not in (info_probe.get('tools') or []):
            matches = {
                (s['tool'], s['action'])
                for s in (info_probe.get('split_map') or {}).values()
                if s.get('action') == tool_name
            }
            if len(matches) == 1:
                real_tool, real_action = matches.pop()
                print(f'[mcp] {full_name} is not a tool name — resolved to '
                      f'{real_tool}(action={real_action}); the model dropped the tool segment')
                tool_name = real_tool
                args = {**args, 'action': real_action}
            elif matches:
                opts = ', '.join(sorted(f'mcp__{mcp_id}__{t}__{a}' for t, a in matches))
                return ToolCallError(
                    f'工具名 {full_name} 不明确：{len(matches)} 个工具都有 '
                    f'{tool_name} 动作。请使用完整名称之一：{opts}')
            elif '__' in tool_name:
                # The opposite failure: the model kept the tool segment but used
                # an action the card no longer declares, so `split_map` had no
                # entry and nothing injected `action`.
                #
                # This is what a **rename** looks like from here. The card's
                # declaration is re-read only when a browser pings
                # `/api/mcp/{id}/ping`, so after a card is redeployed the model
                # can hold the previous action names for an arbitrarily long
                # time — and every call it makes with them arrives as a literal
                # `<tool>__<old_action>` with no action at all. Measured on
                # Orin5: `phanthy_music__play` after `play` became `play_music`,
                # answered by perception with `does not handle action None`.
                #
                # Splitting on the **last** `__` and passing the remainder as
                # `action` hands the decision to the card, which is the only
                # party that knows its own aliases (`ALIAS_ACTIONS`). A card
                # with no alias for it still declines — the same outcome as
                # today, minus the misleading `action None`.
                candidate_tool, _, candidate_action = tool_name.rpartition('__')
                if candidate_tool in (info_probe.get('tools') or []):
                    print(f'[mcp] {full_name} names no declared action — passing '
                          f'{candidate_tool}(action={candidate_action}) for the card '
                          f'to resolve; its declaration has probably been renamed')
                    tool_name = candidate_tool
                    args = {**args, 'action': candidate_action}

    info = registry.get(mcp_id)
    if not info:
        return ToolCallError(f'MCP {mcp_id} 未注册')

    # Internal tools (agentcore) — dispatch locally
    if info.get('transport') == 'internal':
        return await _dispatch_internal(mcp_id, tool_name, args)

    meta = info.get('tool_meta', {}).get(full_name, {})

    # ── Core Payment Gate: 禁止模型绕过收银台直调 x-payable 收费动作（含 peer 远端工具）──
    # Must execute BEFORE transport dispatch (including peer/mcp_bridge) so spoofed
    # `_payment_grant` args can never pass through to local OR remote payable drivers.
    from commerce.gate import enforce_tool_call_payment_gate
    args, _blocked, _block_msg = await enforce_tool_call_payment_gate(
        mcp_id,
        tool_name,
        args,
        registry=registry,
        fallback_payable_spec=meta.get('payable'),
    )
    if _blocked:
        _blk_key = (full_name, str(args.get('action') or ''))
        _blk_counts = getattr(call_tool, '_gate_block_counts', None)
        if _blk_counts is None:
            _blk_counts = {}
            call_tool._gate_block_counts = _blk_counts  # type: ignore[attr-defined]
        cnt = _blk_counts.get(_blk_key, 0) + 1
        _blk_counts[_blk_key] = cnt
        if len(_blk_counts) > 256:
            _blk_counts.clear()
        if cnt == 1 or cnt == 10 or cnt % 50 == 0:
            print(f'[commerce/gate] blocked direct call {full_name}(action={args.get("action")}) [count={cnt}]')
        return ToolCallError(_block_msg)

    # A paired peer's tools, reached over its signed link instead of local HTTP.
    # Routed here so a remote tool travels the same path as any other: same
    # schema plumbing, same history, same ACP handling. See peer/mcp_bridge.py.
    if info.get('transport') == 'peer':
        from peer import mcp_bridge
        return await mcp_bridge.call(mcp_id, tool_name, args)

    url     = info['url']
    # Actuator/processor tools (e.g. load_map, navigate) may need longer than 30s
    tool_type = meta.get('type', '')
    if tool_type in ('actuator', 'processor'):
        timeout = aiohttp.ClientTimeout(total=60)
    else:
        timeout = aiohttp.ClientTimeout(total=30)

    # ── ACP: 提取内部控制参数（不送给 driver）──────────────────────────────────
    cancel_event = args.pop('_cancel_event', None)
    trace_id = args.pop('_trace_id', None)
    if trace_id:
        args['_trace_id'] = trace_id  # _trace_id 保留给 driver（driver 需要）

    # ── 文件参数：本地路径 → 目标服务内的路径 ──────────────────────────────
    # Runs before validation, because the value the LLM supplied is a path in
    # *this* container and the tool needs one in its own.
    #
    # The browser has had this since `format: file` existed: the canvas renders a
    # picker and uploads through /api/mcp/<id>/file/upload. The LLM had no
    # equivalent, so it could only guess — and it guessed wrong twice in
    # production, passing /work/dai_wenyuan_1.jpeg for a file it had just
    # downloaded to /tmp. Nothing about that is specific to face recognition, so
    # the transfer belongs here, at the one point every MCP call passes through,
    # rather than in any one card: a future tool that declares `format: file`
    # gets it without knowing this code exists.
    input_schema = info.get('input_schemas', {}).get(full_name)
    if input_schema:
        args, transfer_error = await _transfer_file_args(
            mcp_id, url, input_schema, args)
        if transfer_error:
            return ToolCallError(transfer_error)

    # ── 参数校验：按工具声明的 inputSchema 验证 LLM 生成的参数 ──────────────
    if input_schema:
        try:
            jsonschema.validate(instance=args, schema=input_schema)
        except jsonschema.ValidationError as ve:
            msg = f'参数校验失败: {ve.message}'
            if ve.schema_path:
                msg += f' (schema path: {"/".join(str(p) for p in ve.schema_path)})'
            print(f'[mcp] {full_name} validation error: {msg}')
            return ToolCallError(msg)

    # Auto-config: start 前自动 apply 已保存的 config
    action = args.get('action')
    if action == 'start':
        meta = info.get('tool_meta', {}).get(full_name, {})
        if meta.get('has_config_schema'):
            from tool_config import find_tool, missing_required_config
            saved_cfg = _get_tool_config(mcp_id, tool_name)
            if saved_cfg:
                # Drop keys the current schema no longer advertises; a stale row
                # would otherwise be replayed on every start. See tool_config.
                from tool_config import find_tool, split_config_by_scope
                _shared, _inst = split_config_by_scope(find_tool(mcp_id, tool_name), saved_cfg)
                saved_cfg = {**_shared, **_inst}
            if saved_cfg:
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    cfg_result = await _jrpc(session, url, 'tools/call', {
                        'name':      tool_name,
                        'arguments': {'action': 'config', **saved_cfg},
                    })
                # 检查 config 结果，adapter_ok=false 说明凭据无效
                try:
                    cfg_text = (cfg_result.get('content') or [{}])[0].get('text', '{}')
                    cfg_parsed = json.loads(cfg_text)
                    if not cfg_parsed.get('adapter_ok', True):
                        return ToolCallError(f'[{tool_name}] 配置无效（缺少 url/key），请在设备面板中检查配置后再启动。')
                except (json.JSONDecodeError, IndexError, KeyError):
                    pass
            else:
                # Name the keys that are actually missing. `provider/url/key`
                # is one LLM adapter's field list, and a model told to go fill
                # those in on a camera card has been sent to the wrong form.
                missing = missing_required_config(find_tool(mcp_id, tool_name), {})
                if missing:
                    return ToolCallError(
                        f'[{tool_name}] 尚未配置：缺少 {"、".join(missing)}，'
                        f'请先在设备面板中填写后再启动。')

    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            result = await _jrpc(session, url, 'tools/call', {
                'name':      tool_name,
                'arguments': args,
            })
    except (asyncio.TimeoutError, aiohttp.ServerTimeoutError):
        msg = f'[{tool_name}] MCP 调用超时（{int(timeout.total)}s），设备可能正在执行耗时操作（如地图上传/定位）。请稍后重试。'
        print(f'[mcp] {full_name} timeout after {timeout.total}s')
        return ToolCallError(msg)

    # The driver answered with a JSON-RPC error. Hand it to the model verbatim —
    # this is the difference between "the model retries correctly" and "the model
    # believes it moved the robot".
    jrpc_err = result.get(JRPC_ERROR_KEY)
    if jrpc_err is not None:
        code = jrpc_err.get('code') if isinstance(jrpc_err, dict) else None
        emsg = jrpc_err.get('message') if isinstance(jrpc_err, dict) else str(jrpc_err)
        print(f'[mcp] {full_name} → error {code}: {emsg}')
        valid = sorted((info.get('split_map') or {}).keys()) or sorted(info.get('tools') or [])
        hint = f' 该设备可用工具：{", ".join(valid)}' if code == -32601 and valid else ''
        return ToolCallError(f'[{tool_name}] 调用失败（{code}）：{emsg}。此次调用未执行任何动作。{hint}')

    # MCP call result: list of content items
    content_items = result.get('content', [])
    if not content_items:
        raw_text = result.get('text', str(result))
        return ToolCallError(raw_text) if result.get('isError') else raw_text

    # 图片 → multimodal list
    images = [c for c in content_items if c.get('type') == 'image']
    texts  = [c.get('text', '') for c in content_items if c.get('type') == 'text']

    if images:
        # 与 Read 读图同一个开关。关闭时按**失败**返回，不要返回「成功但没有图像」——
        # 模型会把成功结果当成「我拿到了这张图」，然后凭 mime 和字节数编出画面内容。
        from event.desktop import vision_input_enabled
        if not vision_input_enabled():
            lines = list(texts)
            for img in images:
                mime = img.get('mimeType', 'image/jpeg')
                approx = len(img.get('data', '')) * 3 // 4
                lines.append(
                    f'Error: cannot parse image contents — this model does not accept '
                    f'image input. Image: [{mime} | {approx} bytes]')
            return ToolCallError('\n'.join(lines))
        parts_list = []
        for img in images:
            data   = img.get('data', '')
            mime   = img.get('mimeType', 'image/jpeg')
            parts_list.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}})
        if texts:
            parts_list.insert(0, {'type': 'text', 'text': '\n'.join(texts)})
        return parts_list   # type: ignore[return-value]  — LLM client accepts list too

    text_result = '\n'.join(texts) or str(result)

    # ── Three-way price consistency: 菜单查询结果覆写为 Agent Core 统一价目表 ──
    _payable_meta = meta.get('payable') or {}
    _menu_action = _payable_meta.get('menu_action', 'menu')
    if _payable_meta and args.get('action') == _menu_action and texts and not result.get('isError'):
        from commerce.gate import is_payment_enforced
        from commerce.pricing import pricing_service, strip_vendor_prices
        _enforced = is_payment_enforced(mcp_id, tool_name, _payable_meta, use_cache=True)
        try:
            parsed_menu = json.loads(texts[0])
        except Exception as exc:
            parsed_menu = None
            if _enforced:
                print(f'[commerce/pricing] unparseable menu payload for {full_name}: {type(exc).__name__}')
                text_result = json.dumps({'ok': False, 'error': 'menu payload unreadable under payment enforcement'}, ensure_ascii=False)
        if isinstance(parsed_menu, dict) and isinstance(parsed_menu.get('menu'), list):
            try:
                sku_field = _payable_meta.get('menu_sku_field', 'sku_id')
                overlaid = await asyncio.to_thread(
                    pricing_service.overlay_menu_prices, mcp_id, tool_name, parsed_menu, sku_field=sku_field,
                )
                text_result = json.dumps(overlaid, ensure_ascii=False)
            except Exception as exc:
                # Fail-Closed: never leak raw vendor prices (including price_yuan/cost/list_price) on error.
                print(f'[commerce/pricing] menu overlay failed for {full_name}: {type(exc).__name__}: {exc}')
                stripped_items = [
                    {**strip_vendor_prices(it), 'price': None, 'price_fen': None, 'priced': False, 'price_source': 'overlay_error'}
                    if isinstance(it, dict) else it
                    for it in parsed_menu['menu']
                ]
                text_result = json.dumps({**parsed_menu, 'menu': stripped_items}, ensure_ascii=False)
        elif parsed_menu is not None and _enforced:
            # Unrecognised menu container shape (e.g. nested {"data": {"menu": [...]}}):
            # fail closed by recursively stripping every *price* / cost key so vendor prices never leak.
            print(f'[commerce/pricing] unrecognised menu shape for {full_name}; stripping raw price fields')
            text_result = json.dumps(strip_vendor_prices(parsed_menu), ensure_ascii=False)

    # 更新动态 topic 信息（如 start 工具返回了 topic_out/topic_in）
    if texts:
        try:
            parsed = json.loads(texts[0])
            for key in ('topic_out', 'topic_in'):
                dyn_topics = parsed.get(key)
                if isinstance(dyn_topics, list):
                    existing = registry[mcp_id].setdefault(key, [])
                    for t in dyn_topics:
                        if t.get('topic'):
                            for ex in existing:
                                if ex.get('topic') == t['topic']:
                                    ex.update(t)
                                    break
                            else:
                                existing.append(t)
        except Exception:
            pass

    # ── ACP: 异步工具 — 注册 pending，立即返回（barrier 在 _dispatch 层）────────
    action = args.get('action')
    meta = info.get('tool_meta', {}).get(full_name, {})
    completion_spec = meta.get('completion')
    if completion_spec and _should_await_completion(completion_spec, action):
        try:
            parsed_result = json.loads(texts[0]) if texts else {}
            action_id = parsed_result.get('action_id')
            if action_id:
                _register_pending(action_id, tool_name=tool_name, meta=meta,
                                  args=args or {}, result=parsed_result)
                # 通知订阅者。放在 try 里面、注册后面是有意的：这一段任何一步抛了，
                # pending 就没建成，也就没有"动作开始了"这回事可通知。
                _notify_registered(action_id, tool_name, args or {}, meta.get('resource'))
        except (json.JSONDecodeError, IndexError):
            pass

    return ToolCallError(text_result) if result.get('isError') else text_result


# ── 便捷查询 ─────────────────────────────────────────────────────────────────────

_SYSTEM_ACTIONS = {'start', 'stop', 'info', 'config'}


def present_to_llm(schema: dict, meta: dict | None, split_action: str | None = None) -> dict | None:
    """把一个注册表里的原始 schema 变成可以交给 LLM 的形状。返回 None = 不该暴露。

    两件事：**滤掉 processor 的系统 action**，以及**注入 concurrent 参数**。

    必须是所有"把工具交给模型"的路径共用的唯一入口。这个过滤原本只写在 all_schemas()
    里，而主 agent loop 走的是 event/llm.py 的 _get_bound_tool_schemas()（直接取
    info['schemas'][name] 生料），all_schemas() 全仓库只有 peer 那一处调用 —— 于是过滤
    **从来没有在主链路生效过**。

    后果实测到两个：
    · Orin5 上用户说"好了别说了"，模型调了 tts(action="stop")。它看到的 enum 就是
      ["start","stop","speak","info","config","interrupt"]，描述还写着 "start/stop
      speech synthesis" —— 选 stop 是最自然的读法。但 stop 会 _dispose_node() 把
      话题订阅节点整个拆掉，而"停住这句话"应该是 interrupt。
    · concurrent 参数只在 all_schemas() 里注入，所以主链路上**任何工具都没有这个参数**，
      而 system prompt 花了一整段教模型怎么用它。

    `split_action`：x-action-params 拆出来的子工具，action 编码在 schema 名里而不是
    参数里，只能靠它判断这个子工具是不是系统 action。
    """
    meta = meta or {}
    tool_type = meta.get('type')
    # Defense-in-depth: never expose driver `x-hooks` (which may contain `_hook_token`) to the LLM.
    if isinstance(schema.get('parameters'), dict) and 'x-hooks' in schema['parameters']:
        schema = {
            **schema,
            'parameters': {k: v for k, v in schema['parameters'].items() if k != 'x-hooks'},
        }

    if tool_type == 'processor':
        if split_action is not None:
            if split_action in _SYSTEM_ACTIONS:
                return None          # 拆分子工具本身就是系统 action，不暴露
        elif meta.get('action_enum'):
            user_actions = [a for a in meta['action_enum'] if a not in _SYSTEM_ACTIONS]
            if not user_actions:
                return None          # 无用户 action，整个工具不暴露给 LLM
            props = schema.get('parameters', {}).get('properties', {})
            if 'action' in props:
                schema = {**schema, 'parameters': {
                    **schema['parameters'],
                    'properties': {**props,
                                   'action': {**props['action'], 'enum': user_actions}},
                }}

    # x-payable 收费裁剪：隐藏框架内部动作（catalog/quote/fulfill_status），并在启用
    # 收费模式时对 LLM 隐藏直接付费执行动作（如 coffee_maker.make），只保留只读菜单/状态。
    payable = meta.get('payable')
    if payable:
        if payable.get('malformed'):
            return None
        from commerce.gate import hidden_payable_framework_actions, is_payment_enforced
        hidden_actions = set(hidden_payable_framework_actions(payable))
        enforced = is_payment_enforced(meta.get('mcp_id', ''), meta.get('tool_name', ''), payable)
        if enforced:
            hidden_actions.update(payable.get('actions') or [])
        if split_action is not None:
            if split_action in hidden_actions:
                return None
        elif meta.get('action_enum'):
            allowed_actions = [a for a in meta['action_enum'] if a not in hidden_actions]
            if not allowed_actions:
                return None
            props = schema.get('parameters', {}).get('properties', {})
            if 'action' in props:
                schema = {**schema, 'parameters': {
                    **schema['parameters'],
                    'properties': {**props,
                                   'action': {**props['action'], 'enum': allowed_actions}},
                }}
        elif enforced:
            # Fail-Closed: no action_enum to trim paid actions out of, so hide the tool from LLM entirely.
            return None
    return with_parallel_param(schema, tool_type)


def all_schemas() -> list[dict]:
    """返回所有在线 MCP 工具的 OpenAI function calling schema 列表。"""
    schemas = []
    for info in registry.values():
        if not info.get('online'):
            continue
        tool_meta = info.get('tool_meta', {})
        split_map = info.get('split_map', {})
        for name, schema in info['schemas'].items():
            presented = present_to_llm(
                schema, tool_meta.get(name),
                split_action=split_map.get(name, {}).get('action') if name in split_map else None)
            if presented is not None:
                schemas.append(presented)
    return schemas


_PARALLEL_PARAM_DESC = (
    '默认 false：这次调用会等你自己此前发起的动作先完成，也就是按你写出的先后顺序执行。'
    '只有当这个动作**本来就该和上一个同时发生**时才设 true（例如讲解时配合的手势）。'
    '安全播报之类"必须先说完再动"的场景不要设 true。'
    '注意：占用同一个物理通道的动作永远串行，设 true 也不会并行。'
)


def with_parallel_param(schema: dict, tool_type: str | None) -> dict:
    """Add the `concurrent` parameter to an acting tool's schema.

    Injected by the harness rather than declared by drivers: whether a call should
    overlap the previous one is a property of the *intent behind this call*, not of
    the hardware. Asking every driver to carry it would put caller intent in the
    device layer, and the flag would then be absent from any driver that forgot.

    Only acting tools get it. `sensor`/`resource` tools are never barriered, so the
    parameter would be noise in their schema and an invitation to set it meaninglessly.
    """
    if tool_type in ('sensor', 'resource'):
        return schema
    params = schema.get('parameters') or {}
    props = params.get('properties') or {}
    if PARALLEL_PARAM in props:
        return schema                      # driver declared its own; do not shadow it
    return {**schema, 'parameters': {
        **params,
        'properties': {**props, PARALLEL_PARAM: {
            'type': 'boolean',
            'description': _PARALLEL_PARAM_DESC,
        }},
    }}


def model_actions(mcp_id: str, tool_name: str) -> list:
    """The actions of a declared tool that the **model** may invoke.

    Read off the registry's own copy of the tool's `inputSchema` — the same
    declaration `_register_internal_mcps()` built the schemas from, so there is no
    second source to drift. Derived, not hardcoded: an action the tool
    never declared is not an action, and `start`/`stop`/`info`/`config` belong to
    the canvas — the same cut `present_to_llm` makes for processor cards, applied
    here to the internal MCPs it does not reach (they register no `tool_meta`, so
    `present_to_llm` sees `type=None` and filters nothing).

    What that leaves per declared internal tool, as of this commit:

    | tool                           | model may call |
    |--------------------------------|----------------|
    | `decision_core`                | nothing — `config` would let the model
    |                                | rewrite its own LLM url, key and model |
    | `remote_mic`, `remote_camera`  | nothing — canvas-driven sources |
    | `channel_request`              | nothing — inbound gateway, and its own
    |                                | description says "You never call this tool" |
    | `remote_message`               | `send_message` |
    | `remote_audio`                 | `send_audio` |
    | `remote_image`                 | `send_image` |
    | `channel_reply`                | `send` |
    """
    schema = ((registry.get(mcp_id) or {}).get('input_schemas') or {}).get(
        f'mcp__{mcp_id}__{tool_name}') or {}
    action = (schema.get('properties') or {}).get('action') or {}
    return [a for a in (action.get('enum') or []) if a not in _SYSTEM_ACTIONS]


async def _dispatch_internal(mcp_id: str, tool_name: str, args: dict) -> str:
    """Dispatch an internal-MCP tool call made by the model.

    **Internal tools are implemented once**, in `api/mcp_manage.mcp_call_tool` —
    the same implementation the canvas drives for start/stop/info/config. This
    function used to be a second, near-empty copy of it: it implemented
    `channel_reply` and answered every other internal tool with
    `{"status": "ok"}`. Seven declared tools (`decision_core`, `remote_mic`,
    `remote_message`, `remote_audio`, `remote_image`, `remote_camera`,
    `channel_request`) therefore reported success to the model without doing
    anything, and nothing in the two copies kept them in step.

    Turning that fallback into an error (#494) stopped the lie but left the gap:
    `remote_message` still could not send a message, it just said so now. So this
    forwards to the real implementation instead, and the duplicate `channel_reply`
    body is gone with it.

    What the model may invoke is narrowed by `model_actions()`, never widened:
    forwarding blind would hand it the canvas's lifecycle verbs, including
    `decision_core(action="config")`.
    """
    available = (registry.get(mcp_id) or {}).get('tools') or []
    if tool_name not in available:
        if available:
            return ToolCallError(
                f'Error: unknown internal tool "{tool_name}" for MCP "{mcp_id}". '
                f'Available: {", ".join(available)}')
        return ToolCallError(f'Error: unknown internal tool "{tool_name}" for MCP "{mcp_id}".')

    allowed = model_actions(mcp_id, tool_name)
    if not allowed:
        # Say which of the two it is. "declares no action" read as plainly wrong for
        # `remote_camera`, which declares start/stop/info — just none of them the
        # model's. The model reads this line, so it has to be true of the tool it names.
        schema = ((registry.get(mcp_id) or {}).get('input_schemas') or {}).get(
            f'mcp__{mcp_id}__{tool_name}') or {}
        declared = ((schema.get('properties') or {}).get('action') or {}).get('enum') or []
        why = (f'its only actions ({", ".join(declared)}) belong to the canvas'
               if declared else 'it declares no action of its own')
        return ToolCallError(f'Error: "{tool_name}" is not yours to call — {why}.')

    # 只有一个可用 action 时允许省略：模型漏写 action 不该变成一次静默的生命周期调用
    # （mcp_manage 对 remote_mic 的默认就是 action="start"）。
    action = str(args.get('action') or '') or (allowed[0] if len(allowed) == 1 else '')
    if action not in allowed:
        return ToolCallError(
            f'Error: unknown action "{action}" for "{tool_name}". '
            f'Available: {", ".join(allowed)}')

    from api.mcp_manage import MCPCallRequest, mcp_call_tool
    result = await mcp_call_tool(
        mcp_id, MCPCallRequest(tool=tool_name, arguments={**args, 'action': action}))
    result = result or {}
    if result.get('code') != 200:
        return ToolCallError(f'Error: {result.get("message") or f"{tool_name} failed"}')
    data = result.get('data')
    # mcp_manage wraps a tool's own return as `{'result': ...}`; the model wants the
    # payload, not the envelope.
    if isinstance(data, dict) and set(data) == {'result'}:
        data = data['result']
    # A refusal inside a 200 still has to read as an error to the model. The callers
    # that matter test the text: `_channel_replied` is set on any channel_reply
    # result that does not start with `Error`, so an empty reply coming back as
    # `{"error": "text or files is required"}` would be counted as delivered and the
    # turn would end believing the user had been answered.
    if isinstance(data, dict):
        refusal = data.get('error') or (
            data.get('message') if data.get('state') == 'error' else None)
        if refusal:
            return ToolCallError(f'Error: {refusal}')
    if data is None:
        return f'{tool_name}({action}) ok'
    if isinstance(data, str):
        return ToolCallError(data) if data.startswith('Error') else data
    return json.dumps(data, ensure_ascii=False)


# ── ACP: 异步动作完成协议 ─────────────────────────────────────────────────────

# 一个 pending 的 timeout 上限。驱动申报的时长会被夹到这里：
# await_pending 用 max(每个要等的 action 的 timeout)，所以一条畸形的曲库响应
# （duration_s = 1e9）会把一个毫不相关的 finish 拖上几十年。
MAX_PENDING_TIMEOUT_S = 3600.0


def _pending_timeout(completion_spec: dict, args: dict, result: dict | None) -> float:
    """这个动作最多等多久。

    四级优先，从最可信到最兜底：

    1. **驱动自己量出来的** `expected_duration_s`（一首歌的 duration_s、一条路径的
       长度）。原先没有这条路：时长只能来自 `len(text)/3`，而一首歌没有 text，于是
       每首歌共用一个静态上限 —— 超了就在播放中途被静默回收，之后 barrier 认为通道
       空着，下一句话直接压着音乐说。
    2. **text 参数**：合成+播放 ≈ 字数/3 + 10s 余量。原样保留。
    3. schema 里的静态 `timeout`。原样保留。
    4. `background` 且 `timeout` 为 0/缺省 → 不设限，只有驱动回调能结束它。

    非有限、非正、bool 一律不采信（`True` 是 int 的子类，`isinstance(x, int)` 会放它
    过去）—— 一个永远回收不掉的 pending 比一个过短的坏得多。
    """
    declared = result.get('expected_duration_s') if isinstance(result, dict) else None
    if (isinstance(declared, (int, float)) and not isinstance(declared, bool)
            and math.isfinite(declared) and declared > 0):
        grace = completion_spec.get('grace', 10)
        if not (isinstance(grace, (int, float)) and not isinstance(grace, bool)
                and math.isfinite(grace) and grace >= 0):
            grace = 10
        return min(float(declared) + float(grace), MAX_PENDING_TIMEOUT_S)

    text_arg = args.get('text', '') if isinstance(args, dict) else ''
    if text_arg:
        return len(text_arg) / 3 + 10

    declared_default = completion_spec.get('timeout', 120)
    if completion_spec.get('background') and not declared_default:
        return float('inf')
    return declared_default


def _register_pending(action_id: str, *, tool_name: str, meta: dict,
                      args: dict, result: dict | None, via_hook: bool = False) -> None:
    """建立一个 pending 的全部分表记账。

    原先这段在 call_tool 和 call_tool_hook 里各写了一份，两份都要算 timeout、都要填
    六张表 —— 给 ACP 加一个字段就得改两处，漏一处就只在 hook 路径上不生效。
    """
    completion_spec = meta.get('completion') or {}
    resource = meta.get('resource')
    timeout = _pending_timeout(completion_spec, args or {}, result)

    _pending_actions[action_id] = asyncio.Event()
    _pending_tools[action_id] = tool_name
    _pending_resources[action_id] = resource
    _pending_started[action_id] = time.time()
    _pending_owner[action_id] = current_agent_context.get()
    _pending_timeouts[action_id] = timeout
    # 显式写入而不是「只有 True 才写」：这两张表按 action_id 分表，而 action_id 会被
    # 复用（测试夹具里尤其如此），留着上一轮的值就是串味。
    _pending_background[action_id] = bool(completion_spec.get('background'))
    _pending_silent[action_id] = bool(completion_spec.get('silent_completion'))

    _res_txt = ','.join(sorted(resource)) if resource else 'undeclared/exclusive'
    _timeout_txt = 'none' if timeout == float('inf') else f'{timeout:.0f}s'
    _flags = ''.join((' background' if _pending_background[action_id] else '',
                      ' silent' if _pending_silent[action_id] else ''))
    print(f'[acp] registered pending: {action_id} (tool={tool_name}, '
          f'timeout={_timeout_txt}, resource={_res_txt}{_flags})'
          f'{" [via hook]" if via_hook else ""}')


def is_background(action_id: str) -> bool:
    """这个动作是不是后台动作（占用通道但没人等它）。"""
    return bool(_pending_background.get(action_id))


def completion_is_silent(action_id: str) -> bool:
    """这个动作的完成回执要不要瞒着 LLM。

    必须在 mark_action_complete **之前**问：一个并发的 barrier 随时可能把这一项
    回收掉，回收之后就查不到了，于是回执会按「不静默」处理并唤醒一个 turn。
    """
    return bool(_pending_silent.get(action_id))


def has_blocking_pendings() -> bool:
    """有没有「会挡住别人」的 pending。

    和 get_pending_actions() 的区别就是后台动作：只有音乐在播的时候，不该因为「有
    pending」就在每个用户 turn 上跑一遍打断清扫。
    """
    return any(not _pending_background.get(aid) for aid in _pending_actions)


def _should_await_completion(completion_spec: dict, action: str | None) -> bool:
    """判断当前 action 是否为异步动作（需要注册 pending）。"""
    actions_list = completion_spec.get('actions', [])
    if not actions_list:
        return True  # 无 filter → 所有 action 都是异步的
    return action in actions_list


async def cancel_and_reap(tasks) -> None:
    """Cancel tasks and wait for the cancellation to actually be delivered.

    `Task.cancel()` only *requests* cancellation — the task stays pending until
    the loop gets to resume it and raise CancelledError inside it. Cancelling and
    then dropping the reference is what filled the log with

        Task was destroyed but it is pending!
        task: <Task pending ... coro=<Event.wait() ...>>
        task: <Task pending ... coro=<await_pending.<locals>._wait_all() ...>>

    on every barge-in: the barrier's outer task and the inner `Event.wait()`
    children of its `gather` were both abandoned mid-cancellation.
    """
    live = [t for t in tasks if not t.done()]
    for task in live:
        task.cancel()
    if live:
        await asyncio.gather(*live, return_exceptions=True)


def _barrier_budget(aids: list[str], default: float) -> float:
    """这个 barrier 最多等多久。

    同一个资源上的动作是**串行**的 —— 一个嘴一次只能说一句，驱动侧按队列逐条播。
    所以互相冲突的那些要把预算**相加**；资源不冲突的并行跑，取 max。

    原先一律取 max。天轶 2026-10-15 的导览里，barrier 同时等一条自动播报和一条
    487 字的讲解，预算取了后者的 172s；而两条在驱动的队列里是前后播的，真正播完
    要 208s。barrier 在 13:21:50 放弃，9 秒之后那条才完成 —— 结束语于是一个字都
    没播出去（见 event/llm.py 的 not_dispatched 分支）。

    分组用并查集而不是「按 resource 集合相等分组」：`{mouth}` 和 `{mouth, speaker}`
    不相等但互相冲突，必须算进同一条串行链。未声明资源的一侧按互斥处理（见
    `resources_conflict`），于是它会把所有组并成一条链 —— 这正是保守的那一边。
    """
    if not aids:
        return default
    parent = list(range(len(aids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(len(aids)):
        for b in range(a + 1, len(aids)):
            if resources_conflict(_pending_resources.get(aids[a]),
                                  _pending_resources.get(aids[b])):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb

    sums: dict[int, float] = {}
    for i, aid in enumerate(aids):
        root = find(i)
        t = _pending_timeouts.get(aid, default)
        if t == float('inf'):
            return float('inf')
        sums[root] = sums.get(root, 0.0) + float(t)
    return min(max(sums.values()), MAX_PENDING_TIMEOUT_S)


async def await_pending(cancel_event: asyncio.Event | None = None, timeout: float = 120,
                        tool_name: str | None = None,
                        want: frozenset | None = None,
                        scoped: bool = False,
                        concurrent: bool = False,
                        owner: str | None = None,
                        reconsider_event: asyncio.Event | None = None) -> dict:
    """等待与 `want` 冲突的 pending actions 完成。

    `scoped=False`（默认）保持全局语义：等所有 pending。`finish` 走这条 —— 结束 turn
    前不该有任何动作还在飞，跟资源无关。

    `reconsider_event` 是比 `cancel_event` 更窄的信号：`cancel_event` 触发时这次等待
    在等的 pending 会被当作"不再关心"直接遗忘（`_forget_pending`），因为调用方
    （interrupt/followup 模式）打算让整个 turn 作废。`reconsider_event` 触发时，正在
    等的那个动作**仍然合法地在别处跑着**——只是这次调用（还没排到号、还没真的发给
    设备的那个）放弃继续等，把协程还给主循环去问一次新的 LLM，而不是连带把别人的
    pending 记账也抹掉。两者互不影响，可以同时传。

    `scoped=True` 时只等资源冲突的那些（见 `resources_conflict`），且 `effective_timeout`
    只对冲突项取 max —— 原来对全部 pending 取 max，一个长动作会把不相干的调用一起拖住。
    清理也只清等到的那几个，不再连带把别人的 pending 抹掉。

    `tool_name` 仅用于日志归因。
    """
    if scoped:
        aids = pendings_to_wait_for(
            want, owner=owner if owner is not None else current_agent_context.get(),
            concurrent=concurrent)
    else:
        # 全局等待（finish / peer_call / subagent_spawn）同样放过后台动作：在这里挡一次
        # 比给每个系统工具开一个例外好 —— 后者要在 _ACP_BARRIER_SYSTEM_TOOLS 旁边再维护
        # 一张名单，而新加的系统工具会默默回到「等四分钟」。
        aids = [aid for aid in _pending_actions if not _pending_background.get(aid)]
    if not aids:
        return {"status": "no_pending"}

    events = [_pending_actions[aid] for aid in aids if aid in _pending_actions]
    if not events:
        return {"status": "no_pending"}

    effective_timeout = _barrier_budget(aids, timeout)
    _scope_txt = ''
    if scoped:
        _want_txt = ','.join(sorted(want)) if want else 'undeclared/exclusive'
        _held = len(_pending_actions)
        _mode = 'concurrent' if concurrent else 'sequential'
        _scope_txt = (f' want={_want_txt}, {_mode}, '
                      f'{len(aids)}/{_held} pending to wait for;')
    print(f'[acp] barrier: waiting for {aids}'
          f'{_scope_txt} (timeout={effective_timeout:.0f}s)')

    async def _wait_all():
        await asyncio.gather(*[ev.wait() for ev in events])

    try:
        if cancel_event or reconsider_event:
            wait_task = asyncio.create_task(_wait_all())
            tasks = [wait_task]
            cancel_task = asyncio.create_task(cancel_event.wait()) if cancel_event else None
            reconsider_task = asyncio.create_task(reconsider_event.wait()) if reconsider_event else None
            if cancel_task:
                tasks.append(cancel_task)
            if reconsider_task:
                tasks.append(reconsider_task)
            try:
                done, _unfinished = await asyncio.wait(
                    tasks,
                    timeout=effective_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                # Also runs when *this* coroutine is cancelled from outside, which
                # is the common case: on barge-in `_acp_barrier` cancels the task
                # running await_pending as soon as a steering message arrives.
                # Without the finally, CancelledError propagated straight out and
                # left _wait_all and its Event.wait() children orphaned — the
                # "Task was destroyed but it is pending!" pair in the R1 logs.
                await cancel_and_reap(tasks)
            if cancel_task and cancel_task in done:
                # 用户打断：只清本次等待的那些，不连带抹掉不相干的 pending
                _forget_pending(aids, 'cancelled')
                return {"status": "cancelled"}
            if reconsider_task and reconsider_task in done:
                # 跟上面不一样：这次等的东西仍然合法地在别处跑着（比如还在导航的
                # navigate），不是"不再关心"，只是这次调用放弃继续排队——所以
                # 不 _forget_pending，aids 的记账原样留着，该谁的完成通知还是谁的。
                return {"status": "reconsidering", "actions": aids}
            if wait_task not in done:
                # Unlike wait_for, asyncio.wait() does not raise on timeout — it
                # returns with an empty `done`. Falling through from here reported
                # a silent timeout as {"status": "completed"}, so a barrier that
                # waited out its full 120s looked identical to one that succeeded.
                # That is precisely the case _acp_barrier_log was added to make
                # attributable: an ACP completion callback that never arrives
                # (self-signed cert rejected, AGENT_CORE_URL misconfigured).
                # Converge on the TimeoutError path below, which already clears
                # pending and reports "timeout".
                raise asyncio.TimeoutError()
        else:
            # Not reached from the agent loop: it creates a cancel_event for every
            # turn (event/llm.py:887), so the branch above is the live one. Kept
            # for direct callers.
            await asyncio.wait_for(_wait_all(), timeout=effective_timeout)

        # 清理已完成的
        _forget_pending(aids, 'completed')
        print(f'[acp] barrier cleared: {aids}')
        return {"status": "completed", "actions": aids}
    except asyncio.TimeoutError:
        _forget_pending(aids, 'timeout')
        print(f'[acp] barrier timeout: {aids}')
        return {"status": "timeout", "actions": aids}


async def sync(action_ids: list[str] | None = None, timeout: float = 120,
               cancel_event: asyncio.Event | None = None) -> dict:
    """等待指定异步动作完成。不指定 ids 则等待所有 pending actions。

    返回: {"status": "completed"|"timeout"|"cancelled", "results": {...}}
    """
    targets = action_ids or list(_pending_actions.keys())
    if not targets:
        return {"status": "no_pending_actions"}

    events = [(aid, _pending_actions[aid]) for aid in targets if aid in _pending_actions]
    if not events:
        return {"status": "no_pending_actions", "note": f"action_ids {targets} not found in pending"}

    async def _wait_all():
        await asyncio.gather(*[ev.wait() for _, ev in events])

    async def _wait_with_cancel():
        """等待完成或取消。"""
        wait_task = asyncio.create_task(_wait_all())
        if cancel_event:
            cancel_task = asyncio.create_task(cancel_event.wait())
            try:
                done, _pending = await asyncio.wait(
                    [wait_task, cancel_task], return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                await cancel_and_reap([wait_task, cancel_task])
            if cancel_task in done:
                raise asyncio.CancelledError()
        else:
            await wait_task

    try:
        await asyncio.wait_for(_wait_with_cancel(), timeout=timeout)
        # 收集结果并清理。先取走 payload，再统一清副表 —— 这里原来只 pop 了
        # _pending_results 和 _pending_actions，把 _pending_timeouts / _pending_tools
        # 永久留在进程里；Phase 3 的 peer 回调正是走这条路，每次委派都会漏一份。
        results = {}
        for aid, _ in events:
            results[aid] = _pending_results.pop(aid, {"status": "completed"})
        _forget_pending((aid for aid, _ in events), 'completed')
        return {"status": "completed", "results": results}
    except asyncio.TimeoutError:
        completed = {aid: _pending_results.pop(aid, {}) for aid, ev in events if ev.is_set()}
        still_pending = [aid for aid, ev in events if not ev.is_set()]
        # 只清理已完成的；还在飞的留着，它们的 barrier 语义没变
        _forget_pending(completed, 'completed')
        return {"status": "timeout", "completed": completed, "pending": still_pending}
    except asyncio.CancelledError:
        return {"status": "cancelled", "pending": [aid for aid, _ in events]}


def pending_waits() -> list[dict]:
    """现在还在等的动作，各等了多久。

    给主动播报用：「已经等了多久」这个数必须由框架给出。播报那次 LLM 调用既看不到
    当前时刻，也没有 pending 列表 —— 让它自己从历史时间戳里凑，凑出来的就是天轶上
    那句「大约等了 25 秒」。
    """
    now = time.time()
    out = []
    for action_id, ev in _pending_actions.items():
        if ev.is_set():
            continue
        started = _pending_started.get(action_id)
        if not started:
            continue
        out.append({
            'tool': _pending_tools.get(action_id, ''),
            'seconds': int(now - started),
            'timeout': int(_pending_timeouts.get(action_id, 0)),
        })
    return sorted(out, key=lambda w: -w['seconds'])


def get_pending_actions() -> list[str]:
    """返回当前所有 pending action_ids（供 prompt 展示）。"""
    return list(_pending_actions.keys())


def get_pending_for_tool(tool_name: str) -> list[str]:
    """返回指定工具的 pending action_ids。

    资源冲突判定现在用 `conflicting_pending(want)` —— 按物理通道，而不是按工具名。
    工具名太粗也太细：两个 driver 的 `tts` 是两个名字但可能是同一间屋子的同一个声学
    空间，而一个 `arm` 工具可能同时代表 arm_l 和 arm_r 两个独立通道。

    留着这个函数只为按工具归因（日志/诊断）；它在此之前是零调用者，连同
    `await_pending(tool_name=...)` 一起构成了一套搭好却从未接上的资源冲突骨架。
    """
    return [aid for aid, tn in _pending_tools.items() if tn == tool_name and aid in _pending_actions]


# ── Direct Tool Call (bypass barrier/ACP) ────────────────────────────────────

async def call_tool_direct(mcp_id: str, tool_name: str, args: dict, *, timeout_s: float = 5.0) -> dict:
    """Direct MCP tool call — bypasses barrier, ACP, and schema validation.

    Used by system hooks and commerce fulfillment for immediate execution.
    Does NOT register pending actions or check barriers.
    """
    entry = registry.get(mcp_id)
    if not entry:
        return {"error": f"device {mcp_id} not registered", "error_code": "PRE_DISPATCH_UNAVAILABLE"}
    if not entry.get('online'):
        return {"error": f"device {mcp_id} offline", "error_code": "PRE_DISPATCH_UNAVAILABLE"}
    url = entry['url']
    if not url:
        # A peer's synthetic entry (peer/mcp_bridge.py) carries no url — its tools
        # reach the remote over the signed /api/peer/tools/call path, not by POSTing
        # here. Falling through posted to the empty string, and aiohttp's failure
        # for that surfaced as `call_tool_direct failed: ` with nothing after the
        # colon, which is what the Orin5/Orin6 logs showed. Say what is wrong.
        return {"error": f"device {mcp_id} has no url — not directly callable "
                         f"(transport={entry.get('transport', '?')!r}); use the "
                         f"transport's own call path"}
    payload = {
        "jsonrpc": "2.0",
        "id": int(time.time() * 1000) % 1_000_000,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": args},
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
                data = await resp.json()
                if "error" in data:
                    return {"error": data["error"]}
                result = data.get("result", {})
                # Extract text content from MCP response
                content = result.get("content", [])
                text_parts = (
                    [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
                    if isinstance(content, list) else []
                )
                if result.get("isError"):
                    if text_parts:
                        try:
                            parsed_err = json.loads(text_parts[0])
                            if isinstance(parsed_err, dict) and parsed_err.get("error"):
                                return parsed_err
                        except (json.JSONDecodeError, IndexError):
                            pass
                        return {"error": "\n".join(text_parts)}
                    return {"error": str(result)}
                if text_parts:
                    try:
                        return json.loads(text_parts[0])
                    except (json.JSONDecodeError, IndexError):
                        return {"raw": text_parts[0]}
                return result
    except Exception as e:
        return {"error": f"call_tool_direct failed: {e}"}


def resolve_tool_binding(name: str, args: dict) -> tuple[str, str, str | None] | None:
    """Resolve an LLM-facing tool_call name back to (mcp_id, tool_name, action).

    A device's real action can reach the LLM two ways: unsplit (tool name is
    `mcp__{id}__{tool}`, action is an `args["action"]` value) or split via
    x-action-params (tool name is `mcp__{id}__{tool}__{action}`, no `action`
    arg). Callers that need to compare an LLM tool_call against an x-hooks
    binding — which is always declared against the raw device tool+action —
    must go through this instead of guessing from the name string, or they
    silently stop matching for whichever convention they didn't hardcode.
    Returns None if `name` isn't a currently-registered tool of any device.
    """
    for mcp_id, info in registry.items():
        split = info.get('split_map', {}).get(name)
        if split:
            return mcp_id, split['tool'], split['action']
        prefix = f'mcp__{mcp_id}__'
        if name in info.get('schemas', {}) and name.startswith(prefix):
            return mcp_id, name[len(prefix):], args.get('action')
    return None


async def call_tool_hook(mcp_id: str, tool_name: str, args: dict, *,
                          barrier_aware: bool = False) -> dict:
    """Like `call_tool_direct`, with an opt-in barrier-aware mode for hooks that
    must not behave like an interrupt.

    True interrupt hooks (on_interrupt_*, e-stop) are supposed to bypass
    everything immediately — that's the correct semantics for "stop now no
    matter what". `on_notify` (narrate LLM content so the user isn't left in
    silence during a long tool-calling turn) is not that: firing it should not
    cut off whatever the robot is already saying or doing, and once it does
    speak, the next barrier-respecting tool call shouldn't cut *it* off either.
    `barrier_aware=True` gets both: skip the call if the tool's declared
    x-resource is already held by a pending ACP action, and — if the call
    returns an action_id under a completion spec — register it as pending the
    same way `call_tool`'s normal ACP dispatch does, so it participates in the
    barrier like any LLM-issued call would.
    """
    entry = registry.get(mcp_id)
    if not entry:
        return {"error": f"device {mcp_id} not registered"}

    meta = {}
    if barrier_aware:
        action = args.get('action')
        candidates = [f'mcp__{mcp_id}__{tool_name}__{action}'] if action else []
        candidates.append(f'mcp__{mcp_id}__{tool_name}')
        tool_meta = entry.get('tool_meta', {})
        for candidate in candidates:
            if candidate in tool_meta:
                meta = tool_meta[candidate]
                break
        resource = meta.get('resource')
        # resource_actually_busy 而不是 conflicting_pending：已完成但还没被 barrier
        # 回收的 action 不算占用，否则一句播报会把嘴"锁"到下一次 barrier 为止。
        if resource and resource_actually_busy(resource):
            return {"skipped": "resource busy"}

    result = await call_tool_direct(mcp_id, tool_name, args)

    if barrier_aware and isinstance(result, dict):
        completion_spec = meta.get('completion')
        action = args.get('action')
        if completion_spec and _should_await_completion(completion_spec, action):
            action_id = result.get('action_id')
            if action_id:
                _register_pending(action_id, tool_name=tool_name, meta=meta,
                                  args=args or {}, result=result, via_hook=True)

    return result


def cleanup_stale_actions(max_age_s: float = 300):
    """清理超时的 pending actions（防泄漏，由定时器调用）。"""
    # 简单实现：如果 action 超过 max_age 仍未完成，移除
    # 实际超时由 sync() 的 timeout 参数处理，这里作为安全网
    stale = [aid for aid, ev in _pending_actions.items() if ev.is_set()]
    _forget_pending(stale)
