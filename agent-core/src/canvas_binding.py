"""
canvas_binding.py — which tools the operator has wired to the decision core.

The canvas is an authorization surface, not just a diagram: a tool reaches the
agent only if a human drew a connection from the decision-core card to it. That
rule lived solely inside event/llm.py, so it only ever constrained the LLM path.

The peer tool proxy (api/peer.py) reached mcp_client.call_tool directly and was
therefore not subject to it — an `operator` peer could invoke any tool the
tool_filter allowed, wired or not. Both paths now consult this module, so the
gate has one definition instead of two divergent ones.
"""

import config


def bound_libraries(sources: list[str]) -> tuple[str, ...]:
    """Resolve only the resources wired to the unique core receiving this batch."""
    layout = config.main.get('canvas_layout') or {}
    cards = {c['id']: c for c in layout.get('cards', []) if c.get('id')}
    cores = {key for key, card in cards.items()
             if card.get('mcpId') == 'agentcore' and card.get('toolName') == 'decision_core'}
    libraries = {key for key, card in cards.items()
                 if card.get('mcpId') == 'agentcore' and card.get('toolName') == 'rag'}
    if not libraries or not cores or not sources:
        return ()

    targets = {source: set() for source in sources}
    for link in layout.get('connections', []):
        card = cards.get(link.get('fromCardId'))
        core = link.get('toCardId')
        if not card or core not in cores:
            continue
        topic = link.get('fromTopic')
        if not topic:
            ports = card.get('topicOut') or []
            try:
                index = int(link.get('fromPortIdx', 0))
            except (TypeError, ValueError):
                continue
            if 0 <= index < len(ports):
                topic = ports[index].get('topic')
        source = f'dds:{topic}'
        if topic and source in targets:
            targets[source].add(core)

    matched = set.union(*targets.values())
    if not all(targets.values()) or len(matched) != 1:
        return ()
    bound = []
    for link in layout.get('execConnections', []):
        key = link.get('toCardId')
        if (link.get('fromCardId') in matched and key in libraries
                and link.get('toMcpId') == 'agentcore' and link.get('toToolName') == 'rag'):
            settings = config.main.get(f'tool_config:agentcore:rag:{key}') or {}
            if settings.get('enabled', True) is True and key not in bound:
                bound.append(key)
    return tuple(bound)


def bound_connections() -> list[dict]:
    """Only decision cores grant tool access. Legacy core cards omitted toolName."""
    layout = config.main.get('canvas_layout') or {}
    cores = {c['id'] for c in layout.get('cards') or []
             if c.get('id') and c.get('mcpId') == 'agentcore'
             and c.get('toolName', 'decision_core') == 'decision_core'}
    return [link for link in layout.get('execConnections') or [] if link.get('fromCardId') in cores]


def bound_tool_names() -> set[str]:
    """Full tool names (`mcp__<mcp_id>__<tool>`) wired to the decision core.

    Reads the same canvas layout event/llm.py does. Includes tools whose MCP is
    currently offline: absence should read as "not reachable right now", not as
    "not authorised", and conflating them would silently widen or narrow
    permission depending on device uptime.
    """
    names = set()
    for ec in bound_connections():
        mcp_id = ec.get('toMcpId', '')
        tool_name = ec.get('toToolName', '')
        if not mcp_id or not tool_name:
            continue
        names.add(f'mcp__{mcp_id}__{tool_name}')
    return names


def is_peer_tool(full_tool_name: str) -> bool:
    """True for a tool that lives on a paired peer, not on this machine.

    `mcp__peer:<id>__<tool>` — see peer/mcp_bridge.py.
    """
    return full_tool_name.startswith('mcp__peer:')


def is_bound(full_tool_name: str) -> bool:
    """True if this tool is wired to the decision core on the local canvas.

    Split-out sub-tools (x-action-params) carry the parent's name plus a
    suffix, so a prefix match keeps them attached to the parent's binding
    rather than silently failing the gate.

    A **peer's** tool is exempt. This canvas is this operator's authority over what
    *this* machine exposes; a tool that runs on another robot is that operator's to
    gate, and they do — by the peer's role, its `tool_filter`, and their own canvas.
    Demanding a local card for a remote tool would mean inventing a peer card with
    nothing behind it, and a local omission would then look like a remote refusal.
    Inbound peer requests are unaffected: those name *local* tools, never `peer:`.
    """
    if is_peer_tool(full_tool_name):
        return True

    bound = bound_tool_names()
    if full_tool_name in bound:
        return True
    return any(full_tool_name.startswith(b + '__') for b in bound)
