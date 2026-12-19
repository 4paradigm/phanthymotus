"""
peer/tools.py — tool proxy logic: filter and call MCP tools on behalf of peers.

The trust boundary between robots. Access is decided by two things:

  1. `role` — what class of tool this peer may reach at all:
       * `viewer`   — read-only: `sensor`/`resource` from any layer, plus the whole
                      **perception** layer (ASR, TTS synthesis, OCR, VOP compute on
                      data and publish to a topic; they move nothing)
       * `operator` — the above **and** tools that act: `actuator`, the whole
                      **actucore** layer (the execution layer — its `vla` and
                      navigation tools drive the robot despite declaring
                      `processor`), and `controller`
       * `blocked`  — nothing
  2. `tool_filter` — a comma-separated glob list narrowing further within the role,
     e.g. `camera_*,battery`. A bare `*` means "everything the role allows".
     Patterns are matched against **both** the full `mcp__<id>__<tool>` name and the
     bare tool name, because `camera_*` is what a human writes and it would
     otherwise match nothing at all — silently granting less than intended.

**What `operator` means, stated plainly:** an operator peer can drive this robot's
actuators through `/api/peer/tools/call` with no local LLM in the path and no human
confirmation. What still constrains it: the pairing had to be confirmed by a human
on both screens, the role was chosen by a human, the tool must be wired to the
decision core on *this* machine's canvas (api/peer.py, gate 2), `tool_filter` can
narrow it per tool, and every call now announces itself on the activity stream.
Granting `operator` is therefore a real decision, not a formality; `viewer` is the
default for a newly paired peer for that reason.

An undeclared `type` counts as acting — a trust boundary should fail closed, and a
driver that declares nothing is exactly where a guess would be worst.

Two earlier versions of this rule were wrong in ways worth recording, because both
looked reasonable:

* **Guessing the class from the tool name.** It tested for `move`, `grasp`,
  `speak`, `set_`, `execute`, `control` in the name — and a real robot's actuators
  are called `loco`, `led`, `speaker`, `switch_mode`, none of which match. So a
  *viewer* peer could drive locomotion. The declared type from the driver's
  metadata is used instead.
* **Trusting the declared type alone.** `type` does not separate "computes on data"
  from "moves hardware": actucore documents `vla` as a `processor`, and a VLA policy
  drives the robot; navigation's `goto` has the same shape. The layer has to be part
  of the judgement, which is why `category` (sent at registration: `perception`,
  `actucore`, `driver`) is read alongside it.

Hence the rule above: a bare `*` can never grant motion, and granting more is an
explicit act by the local operator, per peer, per tool. Whatever is granted here is
still subject to the receiver's canvas gate — the canvas says what may be reached
at all, this file says what a given peer may ask for.
"""

import fnmatch

import mcp_client
from peer import store


# Types that read and cannot act, in any layer.
READ_ONLY_TYPES = frozenset({'sensor', 'resource'})

# Layers, as sent in the registration payload's `category`.
#   perception — ASR/TTS/OCR/VOP/visual_depth/face: computes on data, publishes
#                to a topic
#   actucore   — the execution layer: navigation, VLA. Acts, whatever it declares.
READ_ONLY_CATEGORIES = frozenset({'perception'})
ACTING_CATEGORIES = frozenset({'actucore'})


def _mcp_info(full_name: str) -> dict:
    parts = full_name.split('__', 2)
    if len(parts) != 3:
        return {}
    return mcp_client.registry.get(parts[1]) or {}


def tool_type(full_name: str) -> str:
    """The driver's declared type for a tool, or '' when it declared none.

    Read from the MCP registry rather than guessed from the name — see the module
    docstring for what guessing cost.
    """
    info = _mcp_info(full_name)
    meta = (info.get('tool_meta') or {}).get(full_name) or {}
    return str(meta.get('type') or '')


def tool_category(full_name: str) -> str:
    """Which layer offers this tool: 'perception', 'actucore', 'driver', or ''.

    The layer is recorded when a device registers, in `config.main['services']['mcp']`
    — the list `/api/mcp` returns. It is **not** in `mcp_client.registry`, which
    holds runtime state (online, tools, schemas) and has never carried a
    `category` key: grep the tree and the only writers of that key are the
    services list and `start.py`'s own pseudo-devices.

    Reading it from the runtime map therefore returned `''` for every real
    device, which silently disabled both halves of the layer rule:

    * `ACTING_CATEGORIES` never fired, so **actucore's tools were judged by their
      declared type alone** — and `vla` declares `processor`, so a `viewer` peer
      passed the read-only check for a tool that drives the robot. That is the
      exact failure this module's docstring says the layer rule exists to prevent.
    * `READ_ONLY_CATEGORIES` never fired, so perception tools declaring an
      actuator type (`tts`) were treated as acting. Harmless by comparison — it
      fails closed — but it is why a viewer could not reach the perception layer
      the README promises it.

    Surfaced on Orin6 by the benchmark panel's safety gate, which uses the same
    classifier and flagged the perception bundle's `tts` as a device that moves.
    """
    info = _mcp_info(full_name)
    if info.get('category'):
        return str(info['category'])
    parts = full_name.split('__', 2)
    if len(parts) != 3:
        return ''
    import config
    entry = next((m for m in (config.main.get('services', {}).get('mcp') or [])
                  if m.get('id') == parts[1]), None)
    return str((entry or {}).get('category') or '')


def _declared_read_only(full_name: str) -> bool | None:
    """The tool's own read-only declaration, or None when it made none.

    A split tool is called by its action's name (`mcp__x__table_db__select`), but
    `mcp_client.call_tool` also accepts the bare tool name with an `action`
    argument. The bare name of a split tool has no `tool_meta` entry of its own,
    so it counts as read-only only when **every** action is declared read-only —
    otherwise a viewer could reach `drop_table` by not naming it.
    """
    info = _mcp_info(full_name)
    meta = (info.get('tool_meta') or {}).get(full_name)
    if meta is not None:
        return meta.get('read_only')
    short = full_name.split('__', 2)[-1] if full_name.count('__') >= 2 else ''
    group = (info.get('tool_groups') or {}).get(short)
    if not group:
        return None
    flags = [((info.get('tool_meta') or {}).get(name) or {}).get('read_only') for name in group]
    if any(flag is False for flag in flags):
        return False
    return True if all(flag is True for flag in flags) else None


def is_read_only(full_name: str) -> bool:
    """Whether this tool only reads — the set a `viewer` peer may reach.

    Layer first, then type: the execution layer acts even when its tools declare
    `processor`, and the perception layer does not act even when it declares one.
    An undeclared type is treated as acting, so a viewer cannot reach it.

    A tool's own declaration (`readOnly` per action, or the MCP annotation
    `readOnlyHint`) can only narrow this: `False` makes a perception tool acting
    (a table store's `delete`); `True` never makes an actucore tool read-only.
    """
    category = tool_category(full_name)
    if category in ACTING_CATEGORIES:
        return False
    if _declared_read_only(full_name) is False:
        return False
    if tool_type(full_name) in READ_ONLY_TYPES:
        return True
    return category in READ_ONLY_CATEGORIES


def _matches_filter(name: str, patterns: list[str]) -> bool:
    """Whether any pattern selects this tool.

    Matched against the full name and the bare tool name both: a human types
    `camera_*`, while the real name is `mcp__mcp-1783771428__camera_main`. Matching
    only the full name made every short pattern match nothing, which fails *closed*
    and is therefore easy to miss — the peer just quietly cannot call anything.
    """
    short = name.split('__', 2)[-1]
    return any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(short, pat)
               for pat in patterns)


def _role_allows(name: str, role: str) -> tuple[bool, str]:
    """Whether `role` may reach this tool at all."""
    if role == 'blocked':
        return False, 'blocked'
    if is_read_only(name):
        return True, ''
    if role == 'viewer':
        layer = tool_category(name) or 'unknown layer'
        ttype = tool_type(name) or 'undeclared type'
        return False, (f'"{name}" ({layer}/{ttype}) acts, and this peer is a viewer. '
                       f'Raise its role to operator to allow it, or ask over a message '
                       f'or peer_delegate so the local agent decides.')
    return True, ''


def filter_schemas(peer_id: str, all_schemas: list[dict]) -> list[dict]:
    """Return the subset of tools this peer may call.

    Enforces role (viewer ≠ operator) and tool_filter glob. Returns OpenAI
    function-calling schemas, so a peer can present them to its own LLM.
    """
    peer = store.get(peer_id)
    if peer is None or peer['role'] == 'blocked':
        return []

    role = peer['role']
    tool_filter = peer.get('tool_filter', '*')
    patterns = [p.strip() for p in tool_filter.split(',') if p.strip()]
    if not patterns:
        patterns = ['*']

    allowed = []
    for schema in all_schemas:
        name = schema.get('name', '')
        if not name:
            continue

        if not _matches_filter(name, patterns):
            continue

        # Advertise only what a call would accept. Listing a tool that always 403s
        # leaves the peer's LLM planning around a capability it does not have —
        # the same reason api/peer.py filters unbound tools out of the list.
        ok, _why = _role_allows(name, role)
        if ok:
            allowed.append(schema)

    return allowed


def check_tool_permission(peer_id: str, tool_name: str) -> tuple[bool, str]:
    """Pre-flight check before calling a tool on behalf of a peer.

    Returns `(allowed, reason)`. Static permission only: the caller must still
    apply the canvas gate (api/peer.py does), which is the local operator's
    separate authority over what a remote machine may reach at all.
    """
    peer = store.get(peer_id)
    return check_tool_permission_for_peer(peer, tool_name)


def check_tool_permission_for_peer(peer: dict | None, tool_name: str) -> tuple[bool, str]:
    """Evaluate a previously loaded permission snapshot without database I/O."""
    if peer is None:
        return False, 'unknown_peer'
    if peer['role'] == 'blocked':
        return False, 'blocked'

    tool_filter = peer.get('tool_filter', '*')
    patterns = [p.strip() for p in tool_filter.split(',') if p.strip()]
    if not patterns:
        patterns = ['*']

    if not _matches_filter(tool_name, patterns):
        return False, f'tool "{tool_name}" not in filter: {tool_filter}'

    return _role_allows(tool_name, peer['role'])
