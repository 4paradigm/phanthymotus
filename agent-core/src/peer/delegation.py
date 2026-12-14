"""
peer/delegation.py — task delegation logic: spawn subagents on behalf of peers.

A peer can delegate a task by sending a SubagentSpec. This agent spawns it
locally, streams progress, and returns the result. The delegated spec's
tool_filter is intersected with what the peer's role allows — a viewer peer
delegating a task cannot magically gain operator tools through the delegation.

hop_count prevents infinite chains: A → B → C → D is capped at 2 hops.
"""

import contextvars
from uuid import uuid4
from typing import Annotated

from subagent.protocol import SubagentSpec, SubagentResult
from peer import store


MAX_HOP_COUNT = 2

# peer_id → how many delegations we currently have in flight *to* that peer.
#
# A count, not a set: two subagents may delegate to the same peer at once, and a
# bare discard by whichever finished first would clear the other's marker too.
_outbound_in_flight: dict[str, int] = {}


def outbound_in_flight(peer_id: str) -> int:
    """How many of our delegations to `peer_id` are still awaiting a result."""
    return _outbound_in_flight.get(peer_id, 0)


# Physical channel a delegation occupies locally while it runs.
#
# `None`, meaning "assume it conflicts with everything", which is the same rule an
# undeclared driver tool gets. The goal is free-form text, so what the peer will
# actually do is genuinely unknowable at call time, and this module must not guess.
#
# An earlier version of this hardcoded `{'mouth'}` — picked because speech is what
# collides audibly and because the routine being debugged happened to be a spoken
# one. That was scenario-fitting in the wrong layer: agent-core has no business
# naming a physical channel. Channel names belong to drivers (`x-resource`), which
# describe hardware they actually own; the core only ever compares them.
#
# The cost is that a delegation blocks local actuation for its duration. The
# delegating loop is blocked inside the call anyway, so this only constrains its
# subagents, and constraining them is the conservative reading. Narrowing it needs
# the *intent* from whoever called peer_delegate, not a default here.
DELEGATION_RESOURCE: frozenset | None = None


def _hold_pending(hold_id: str, timeout: float) -> None:
    """Register an ACP pending representing "a peer is doing something for us"."""
    import asyncio
    import mcp_client
    mcp_client._pending_actions[hold_id] = asyncio.Event()
    mcp_client._pending_tools[hold_id] = 'peer_delegate'
    mcp_client._pending_timeouts[hold_id] = timeout
    mcp_client._pending_resources[hold_id] = DELEGATION_RESOURCE


def _release_pending(hold_id: str) -> None:
    """Release the hold, waking anything waiting on the channel.

    Sets the event before forgetting it: a local barrier may already be awaiting
    this id, and dropping the tables from under it would leave that waiter hanging
    until its own timeout instead of proceeding immediately.
    """
    import mcp_client
    event = mcp_client._pending_actions.get(hold_id)
    if event is not None:
        event.set()
    mcp_client._forget_pending([hold_id], 'completed')

# How many peer hops the *currently executing* agent is already at.
#
# The peer_delegate tool is a single shared function reachable from both the
# main agent loop and from any subagent, and the dispatch path passes no caller
# context. Without an ambient value the tool would always report hop 0, and a
# chain A→B→C→D would look like a fresh delegation at every step — the limit
# would only ever constrain the first hop.
#
# The main loop leaves this at 0 (it is the origin). A subagent spawned from an
# inbound delegation sets it to its own spec.hop_count for the duration of the
# run; see subagent/agent.py.
current_hop_count: contextvars.ContextVar[int] = contextvars.ContextVar(
    'peer_current_hop_count', default=0
)

# The cancel signal of whatever is currently executing — the agent loop's per-turn
# event, or a subagent's own. Same reason as current_hop_count above: the dispatch
# path passes no caller context, and system tools (unlike MCP tools, which get
# `_cancel_event` injected into their args) receive only what the LLM supplied.
#
# Delegation needs it because it holds an HTTP connection open for the remote
# task's whole duration, while the loop's cancellation is cooperative and checked
# only before an LLM call and after a tool dispatch — never during one. A person
# speaking mid-delegation was therefore unheard for up to `timeout_s + 10`.
current_cancel_event: contextvars.ContextVar = contextvars.ContextVar(
    'peer_current_cancel_event', default=None
)


async def peer_delegate(
    peer_id: Annotated[str, 'Paired peer to hand the task to — the name shown in the peers list, or its peer_id.'],
    goal: Annotated[str, 'What the remote agent should accomplish, stated as a complete instruction.'],
    timeout_s: Annotated[float, 'Seconds to wait for the result before giving up.'] = 120.0,
    max_rounds: Annotated[int, 'Maximum reasoning rounds the remote agent may use.'] = 20,
) -> str:
    """Ask a paired peer to carry out a task and wait for its result.

    The peer runs it under *its own* permissions, not ours: it re-clips the
    tool filter against the role it granted us, and its own actuator gates
    still apply. This asks; it does not command.
    """
    from peer import store as _store, transport as _transport
    from peer.registry import registry as _registry

    # Accept a name as well as a peer_id: the environment snapshot carries names,
    # because a 32-char hex fingerprint per peer costs more tokens than the rest
    # of the line, so a name is what the model has when it decides to delegate.
    # Names collide, so peer/naming.py renders and resolves them as one contract.
    from peer import naming as _naming
    peer, why = _naming.resolve(peer_id, _store.list_peers())
    if peer is None:
        return f'Error: {why}'
    peer_id = peer['peer_id']
    if peer['role'] == 'blocked':
        return f'Error: peer "{peer_id}" is blocked.'

    endpoints = _registry.endpoints_for(peer_id)
    if not endpoints:
        return (f'Error: no known endpoint for "{peer_id}" — it has not been seen by any '
                f'discovery provider since this agent started.')

    # Send our *current* depth; the receiver increments and enforces the limit.
    # Refuse locally too, so a doomed request never leaves the machine.
    hop = current_hop_count.get()
    if hop > MAX_HOP_COUNT:
        return (f'Error: refusing to delegate — already {hop} peer hops deep '
                f'(limit {MAX_HOP_COUNT}). This task has been passed along too many times.')

    _outbound_in_flight[peer_id] = _outbound_in_flight.get(peer_id, 0) + 1
    # Hold the shared channel for as long as the peer has the task, so a local
    # subagent cannot start speaking into the same room. Registered directly rather
    # than through call_tool because there is no MCP driver behind this — the
    # "action" is a remote agent, and this process is the one that knows when it ends.
    _hold_id = f'peer-delegate-{peer["peer_id"][:8]}-{uuid4().hex[:8]}'
    _hold_pending(_hold_id, timeout_s + 10)
    try:
        result, err = await _transport.post_json(
            endpoints, '/api/peer/delegate',
            {'goal': goal, 'timeout_s': timeout_s, 'max_rounds': max_rounds, 'hop_count': hop},
            timeout=timeout_s + 10,
            cancel_event=current_cancel_event.get(),
        )
    finally:
        _release_pending(_hold_id)
        _remaining = _outbound_in_flight.get(peer_id, 1) - 1
        if _remaining > 0:
            _outbound_in_flight[peer_id] = _remaining
        else:
            _outbound_in_flight.pop(peer_id, None)
    if result is None:
        if err == 'cancelled':
            return (f'Delegation to "{peer["display_name"] or peer_id[:12]}" was '
                    f'interrupted locally before a result came back. The peer may '
                    f'still be carrying it out — do not assume it did nothing.')
        return f'Error: delegation to "{peer_id}" failed: {err}'
    if result.get('status') != 'completed':
        return (f'Peer "{peer["display_name"] or peer_id[:12]}" did not complete the task '
                f'(status={result.get("status")}): {result.get("error") or "no detail"}')
    return _describe_outcome(peer, result)


def _describe_outcome(peer: dict, result: dict) -> str:
    """Render a completed delegation, stating what the peer actually did.

    `output` is prose the remote model wrote about itself, and it cannot be trusted
    as evidence. Measured on Orin5+Orin6: six delegations each asked the receiver to
    speak one line; four ran a single round, never called tts, and returned
    "已完成捧哏台词播报" — after which both robots announced a sixteen-line
    performance nobody heard, and one saved it to long-term memory.

    So the report leads with the machine-checkable part. `substantive_tool_calls`
    excludes bookkeeping tools, and `actions` carries each ACP action's terminal
    state — 'completed' is the only one that means it happened; 'timeout' in
    particular clears the pending and lets everything proceed exactly like success.
    """
    who = peer.get('display_name') or peer['peer_id'][:12]
    output = result.get('output') or '(peer returned an empty result)'

    actions = result.get('actions')
    actions = actions if isinstance(actions, list) else []
    substantive = result.get('substantive_tool_calls')
    # An older peer sends neither key. Absent ≠ empty: claiming it did nothing would
    # be as wrong as trusting the prose, so say the check was unavailable.
    if not isinstance(substantive, list) and not actions:
        return (f'{output}\n\n[unverified: peer "{who}" predates action reporting, '
                f'so whether it acted cannot be confirmed from this result]')

    done = [a for a in actions if a.get('status') == 'completed']
    unfinished = [a for a in actions if a.get('status') != 'completed']

    if not done and not (substantive or []):
        return (f'Peer "{who}" reported success but took no verifiable action — no '
                f'completed action and no tool call beyond its own bookkeeping. '
                f'Treat the task as NOT done; its own words were: {output}')

    notes = []
    if done:
        notes.append(f'{len(done)} action(s) confirmed complete')
    if unfinished:
        detail = ', '.join(f'{a.get("action_id", "?")}={a.get("status", "?")}'
                           for a in unfinished[:5])
        notes.append(f'{len(unfinished)} did NOT confirm ({detail})')
    if substantive:
        notes.append(f'tools used: {", ".join(dict.fromkeys(substantive))}')
    return f'{output}\n\n[peer "{who}": {"; ".join(notes)}]'


def validate_delegation(peer_id: str, spec: SubagentSpec) -> tuple[bool, str]:
    """Pre-flight check before spawning a delegated task.

    Returns (allowed, reason). Enforces:
      * peer is paired and not blocked
      * hop_count ≤ MAX_HOP_COUNT
      * delegated tool_filter is subset of peer's allowed tools
    """
    peer = store.get(peer_id)
    if peer is None:
        return False, 'unknown_peer'
    if peer['role'] == 'blocked':
        return False, 'blocked'

    hop_count = getattr(spec, 'hop_count', 0)
    if hop_count > MAX_HOP_COUNT:
        return False, f'hop_count {hop_count} exceeds limit {MAX_HOP_COUNT}'

    # Refuse an inbound delegation from a peer we are currently delegating *to*.
    #
    # hop_count alone does not stop this. A sends hop=0; B's subagent runs at hop=1
    # and delegates back with hop=1; A accepts it (1 ≤ 2) and runs at hop=2; that
    # subagent can delegate again at hop=2, which B also accepts. So A→B→A→B
    # ping-pongs several rounds before the limit bites.
    #
    # It is not hypothetical. Orin5 asked Orin6 to speak a line; Orin6 turned around
    # and delegated back to Orin5 twice asking for the script, and Orin5's inbound
    # subagent ran seven rounds and timed out while the performance it was supposed
    # to be part of went on without it.
    #
    # It also closes a cycle that becomes a real deadlock the moment an outbound
    # delegation holds a resource for its duration: the inbound task would wait on
    # the resource, held by the outbound call, waiting on the peer, waiting on the
    # inbound task. Today the outbound call releases before it blocks, so this is
    # about the ping-pong; keep the guard if that changes.
    if outbound_in_flight(peer_id):
        return False, ('reentrant: we are already waiting on a delegation to this '
                       'peer — answer that one before asking us for something new')

    # Tool filter intersection: if the peer has a filter, the delegated spec's
    # filter must be a subset. For simplicity, we enforce that the peer's
    # tool_filter string must match or be broader than the spec's — a full
    # glob intersection is complex, so this is a conservative check.
    peer_filter = peer.get('tool_filter', '*')
    if peer_filter != '*' and spec.tool_filter:
        # If peer has a restrictive filter, spec cannot widen it
        # For now: reject any delegation with tool_filter unless peer is '*'
        # (A real implementation would intersect globs; this is a safety gate)
        if peer_filter != '*':
            return False, f'peer tool_filter "{peer_filter}" does not allow arbitrary delegation filters'

    return True, ''


def prepare_delegated_spec(peer_id: str, spec: SubagentSpec) -> SubagentSpec:
    """Augment the delegated spec with local constraints.

    Increments hop_count and intersects tool_filter with the peer's permissions.
    Returns a new SubagentSpec ready for local spawn.
    """
    peer = store.get(peer_id)
    hop_count = getattr(spec, 'hop_count', 0) + 1

    # Tool filter: if peer has a filter, apply it
    peer_filter = peer.get('tool_filter', '*') if peer else '*'
    delegated_filter = spec.tool_filter or []
    if peer_filter != '*':
        # Simplistic: if peer has patterns, those become the filter
        # A real intersection would merge both; this ensures the peer's
        # restrictions are not bypassed
        delegated_filter = [p.strip() for p in peer_filter.split(',') if p.strip()]

    peer_role = peer.get('role', 'viewer') if peer else 'viewer'
    # Only operator/owner peers may authorize local MCP actuation; enforce at
    # tool_deny level as well so viewer peers cannot reach canvas actuators.
    allow_mcp = bool(spec.allow_mcp) and peer_role in ('operator', 'owner')
    tool_deny = list(spec.tool_deny) if spec.tool_deny else []
    if peer_role not in ('operator', 'owner') and 'mcp__*' not in tool_deny:
        tool_deny.append('mcp__*')

    return SubagentSpec(
        goal=spec.goal,
        priority=spec.priority,
        model=spec.model,
        tool_filter=delegated_filter if delegated_filter else None,
        tool_deny=tool_deny or None,
        max_rounds=spec.max_rounds,
        timeout_s=spec.timeout_s,
        hop_count=hop_count,
        system_prompt_extra=spec.system_prompt_extra,
        context_seed=spec.context_seed,
        allow_mcp=allow_mcp,
        max_images=spec.max_images,
    )


async def peer_list(
    include_unpaired: Annotated[
        bool, 'Also list agents that have been discovered but not paired yet.'] = False,
) -> str:
    """List the other agents this one knows about, and whether they can be worked with.

    Answers "can you see other robots?" — which the agent had no way to answer
    before this existed: nothing exposed the peer registry, so it truthfully but
    misleadingly reported that it could not.

    Pairing is deliberately not offered as a tool. It needs a human to compare a
    6-digit code on both machines, so an agent that could pair on its own would
    defeat the check; this points at the UI instead.
    """
    from peer import store as _store
    from peer.registry import registry as _registry

    from peer import liveness as _liveness, naming as _naming

    lines = []
    paired = _store.list_peers()
    lab = _naming.labels(paired)
    for p in paired:
        live = _liveness.liveness(p)
        if live['online']:
            running = live.get('agent_running')
            if running is False:
                # Reachable but its agent loop is down: tools and state work,
                # peer_delegate answers 503. Saying only "online" here is how an
                # agent ends up promising work this peer cannot accept.
                # Measured, not assumed: with the loop off a peer still serves
                # tools/list and executes tools/call (the canvas gate reads the
                # saved layout, and its devices run independently of the loop).
                # Only delegation fails, and downstream cards on its canvas may
                # be stopped, so a call can dispatch and still have no effect.
                state = ('online, agent loop off — tools and state work, but it cannot take '
                         'delegated tasks and its downstream cards may be stopped')
            elif running is True:
                state = 'online, agent loop running'
            else:
                state = 'online (agent loop state unknown)'
        elif live['endpoints']:
            # An address is known but nothing has been heard: paired-and-switched-off
            # looks exactly like this, and it is not the same as never paired.
            state = f'offline, last contact {_liveness.describe_age(live["contact_age_s"])}'
        else:
            state = 'offline, no known address'
        lines.append(f'- {lab[p["peer_id"]]} (peer_id={p["peer_id"]}, role={p["role"]}, {state})')
    if not paired:
        lines.append('- (no paired agents)')

    if include_unpaired:
        known = {p['peer_id'] for p in paired}
        fresh = [a for a in _registry.discovered() if a['peer_id'] not in known]
        lines.append('')
        if fresh:
            lines.append('Discovered but not paired (a human must confirm the pairing code '
                         'on both machines, in the Peers page):')
            for a in fresh:
                nm = a.get('display_name') or a['peer_id'][:12]
                lines.append(f'- {nm} (peer_id={a["peer_id"]}, via {a.get("source", "?")})')
        else:
            lines.append('No unpaired agents discovered.')

    lines.append('')
    lines.append('peer_delegate takes either the name shown above or the peer_id.')
    lines.append('What can be done with a paired agent: send it a message, call the tools '
                 'its role allows, read the topics it shares, or hand it a task with '
                 'peer_delegate. A peer can never drive an actuator here directly — an '
                 'inbound request is input to this agent, not a command.')
    return '\n'.join(lines)


async def peer_state(
    peer: Annotated[str, 'Name or peer_id of one peer, or empty for all of them.'] = '',
) -> str:
    """What other agents can currently see: their ROS topics and whether they can act.

    This is the state each peer pushes here every few seconds over its signed link
    (`/api/peer/inbox/state`). It answers "is the other robot's camera up?" without
    calling anything on it, and it is the only way to know a peer's agent loop is
    running before handing it a task — reachable and able to accept work are
    different facts, and the second one is what a delegation needs.

    The data was previously reachable only through the API, so the agent could not
    see it at all — the same gap that had this agent answering "no, I cannot see
    other robots" while paired with one.
    """
    from peer import dds_state as _state, liveness as _liveness, naming as _naming
    from peer import store as _store

    peers = _store.list_peers()
    if not peers:
        return 'No paired agents, so there is no peer state to report.'

    if peer:
        found, why = _naming.resolve(peer, peers)
        if found is None:
            return f'Error: {why}'
        peers = [found]

    shared = _state.get_peer_topics()
    labels = _naming.labels(_store.list_peers())
    lines = []
    for p in peers:
        live = _liveness.liveness(p)
        info = shared.get(p['peer_id']) or {}
        topics = info.get('topics') or []
        name = labels[p['peer_id']]
        if not live['online']:
            lines.append(f'- {name}: offline, last contact '
                         f'{_liveness.describe_age(live["contact_age_s"])}. '
                         f'Topics below are the last it reported.'
                         if topics else f'- {name}: offline, nothing reported yet.')
        elif live['agent_running'] is False:
            lines.append(f'- {name}: online, agent loop off (tools and state work, '
                         f'it cannot take a delegated task)')
        else:
            lines.append(f'- {name}: online')
        if topics:
            lines.append(f'    topics ({len(topics)}): ' + ', '.join(topics))
    return '\n'.join(lines)


async def peer_tools(
    peer: Annotated[str, 'Name or peer_id of the peer whose tools you want to see.'],
) -> str:
    """List the tools a paired peer will let this agent call, with their parameters.

    Deliberately a lookup rather than schemas in this agent's tool list. Expanding
    them was tried and does not scale: one schema measured ~200 tokens, a wired
    robot binds 8–15 tools, so ten peers would add ~100 tools and ~20k tokens to
    **every** request. Tool-choice accuracy and the prompt cache both suffer before
    the context limit does — the tool list sits in the cached prefix, and a peer
    going offline rewrites it.

    So the cost of knowing what a fleet can do is one call, paid when it matters,
    and `peer_tools` + `peer_call` stay two tools whatever the fleet size.
    """
    import json as _json
    from peer import mcp_bridge as _bridge
    from peer import naming as _naming
    from peer import store as _store

    peers = _store.list_peers()
    found, why = _naming.resolve(peer, peers)
    if found is None:
        return f'Error: {why}'

    import mcp_client as _mc
    mcp_id = _bridge.mcp_id_for(found['peer_id'])
    entry = _mc.registry.get(mcp_id)
    if not entry:
        return (f'{peer} is not offering any tools right now. It may be unreachable, or '
                f'have nothing wired to its decision core — peer_list shows its state.')

    label = _naming.labels(peers)[found['peer_id']]
    lines = [f'{label} offers {len(entry.get("tools") or [])} tool(s). '
             f'Call one with peer_call(peer="{label}", tool=..., arguments_json=...):']
    for local, schema in (entry.get('schemas') or {}).items():
        tool = local.split('__', 2)[-1]
        desc = (schema.get('description') or '').strip()
        params = schema.get('parameters') or {}
        lines.append(f'- {tool}: {desc}')
        if params.get('properties'):
            lines.append(f'    parameters: {_json.dumps(params, ensure_ascii=False)}')
    if not entry.get('online', True):
        lines.append('(this peer is currently unreachable; the list is its last known one)')
    return '\n'.join(lines)


async def peer_call(
    peer: Annotated[str, 'Name or peer_id of the peer to call. See peer_list.'],
    tool: Annotated[str, 'Tool name as listed by peer_tools for that peer.'],
    arguments_json: Annotated[str, 'Arguments as a JSON object string, e.g. {"action": "speak", "text": "hi"}.'] = '{}',
) -> str:
    """Call one tool on a paired peer and return its result.

    The peer decides whether to allow it: its role for us, its `tool_filter`, and
    whether the tool is wired to *its* decision core. A refusal comes back as the
    far side's own message, which is the part that says which of those turned it
    down.

    Arguments travel as a JSON string because the tool-schema builder only maps
    str/int/float/bool — an object parameter would raise at registration time.
    """
    import json as _json
    import mcp_client as _mc
    from peer import mcp_bridge as _bridge
    from peer import naming as _naming
    from peer import store as _store

    peers = _store.list_peers()
    found, why = _naming.resolve(peer, peers)
    if found is None:
        return f'Error: {why}'

    try:
        args = _json.loads(arguments_json or '{}')
    except Exception as e:
        return (f'Error: arguments_json must be a JSON object string, e.g. '
                f'{{"action": "speak", "text": "hello"}} — {type(e).__name__}: {e}')
    if not isinstance(args, dict):
        return 'Error: arguments_json must decode to an object, not a list or scalar.'

    mcp_id = _bridge.mcp_id_for(found['peer_id'])
    if mcp_id not in _mc.registry:
        return (f'{peer} is not offering tools right now — peer_tools shows what a peer '
                f'offers, peer_list shows whether it is reachable.')
    # Through call_tool rather than the bridge directly, so a peer tool takes the
    # same dispatch path as any other: same history, same ACP handling.
    return await _mc.call_tool(f'mcp__{mcp_id}__{tool}', args)
