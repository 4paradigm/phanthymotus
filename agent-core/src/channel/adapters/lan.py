"""
channel/adapters/lan.py — peer-to-peer messaging over the local network.

LAN A2A uses the normal Channel canvas and peer authorization. Requests and
final replies have explicit correlation IDs; final replies cannot request
another reply. A local caller may wait for its requested result without
transferring its execution authority to the remote agent.

Unlike every other adapter this one opens no socket. Inbound messages arrive at
`POST /api/peer/inbox/message` on the Agent Core's existing FastAPI server
(api/peer.py), which verifies the Ed25519 signature and calls `deliver()` here.
That is why the README can promise peer collaboration adds no new port.

Trust does **not** come from the channel config: `USES_TRUSTED_BOTS` is False.
A peer is trusted because it is in the `peers` table with a pinned public key,
put there by a human comparing a short code. There is no per-channel allowlist
to get out of sync with that.
"""

import asyncio
import time
from collections import OrderedDict
from uuid import uuid4

from channel.adapter import (
    ChannelAdapter, InboundMessage, OnMessageCallback, OutboundMessage,
)
from peer import store, transport
# Avoid circular import: registry is imported at call sites rather than module load


INBOX_MESSAGE_PATH = '/api/peer/inbox/message'
INBOX_PING_PATH = '/api/peer/inbox/ping'
# Conservative initial guardrails (not measured hardware limits); shared by
# LanAdapter (inbound) and ChannelManager / tool schema (outbound).
MAX_REPLY_WAIT_S = 30 * 60
REQUEST_TTL_S = 24 * 60 * 60
RATE_LIMIT_WINDOW_S = 60.0
RATE_LIMIT_MAX = 60

# channel_id → adapter, so api/peer.py can route a verified inbound request to
# the right channel. Module-level because the HTTP handler has no other handle
# on the adapter instance.
_active: dict[str, 'LanAdapter'] = {}


def active_adapters() -> list['LanAdapter']:
    return list(_active.values())


async def deliver(peer_id: str, payload: dict) -> tuple[bool, str]:
    """Hand a signature-verified peer message to the channel stack.

    Called from api/peer.py. The signature is already checked there; this only
    decides which channel should own the message.
    """
    if not isinstance(payload, dict):
        return False, 'message must be an object'
    if not isinstance(payload.get('channel_id', ''), str):
        return False, 'invalid channel_id'
    adapters = active_adapters()
    if not adapters:
        return False, 'no lan channel is running on this agent'

    target = payload.get('channel_id', '')
    adapter = _active.get(target) if target else None
    if target and adapter is None:
        # Legacy peers put their own sender channel_id in `channel_id` and do
        # not send `reply_channel_id`. When only one LAN channel runs locally,
        # fall back to it so mixed-version upgrades keep working; explicit
        # new-protocol targets (carrying `reply_channel_id`) still fail fast.
        if len(adapters) == 1 and 'reply_channel_id' not in payload:
            adapter = adapters[0]
        else:
            return False, 'unknown LAN channel_id'
    if adapter is None:
        # A peer does not necessarily know our channel ids. One running lan
        # channel is the common case, so route there rather than reject; with
        # several, requiring channel_id beats guessing.
        if len(adapters) == 1:
            adapter = adapters[0]
        else:
            return False, (f'channel_id required: this agent runs '
                           f'{len(adapters)} lan channels ({", ".join(_active)})')
    return await adapter.accept(peer_id, payload)


class LanAdapter(ChannelAdapter):
    """Peer messaging over HTTPS + per-request Ed25519 signatures."""

    SUPPORTED_FILE_KINDS = ()  # P1 is text-only; attachments need a transfer path
    SUPPORTS_BOT_TO_BOT = True
    USES_TRUSTED_BOTS = False

    def __init__(self, channel_id: str, platform: str, config: dict,
                 on_message: OnMessageCallback):
        super().__init__(channel_id, platform, config, on_message)
        self._last_error = ''
        self._seen: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._inbound_rate: dict[str, list[float]] = {}
        self._requests: dict[str, tuple[str, float]] = {}
        self._waiters: dict[str, asyncio.Future] = {}

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        # Registering into the module map *is* "listening" for this adapter —
        # the HTTP route already exists on the shared server.
        _active[self.channel_id] = self
        self._running = True
        print(f'[channel] lan channel "{self.channel_id}" ready at {INBOX_MESSAGE_PATH}')

    async def stop(self) -> None:
        _active.pop(self.channel_id, None)
        self._running = False
        for future in self._waiters.values():
            if not future.done():
                future.set_result({'status': 'disconnected'})
        self._requests.clear()

    async def health_check(self) -> tuple[bool, str]:
        """Probe every paired peer, not just our own flag.

        `adapter.py` is explicit that health must be observable rather than
        "start() didn't throw". For a peer channel the meaningful question is
        whether any peer answers: a robot whose peers have all vanished is
        degraded even though nothing here crashed.
        """
        if not self._running:
            return False, 'adapter not running'
        peers = [p for p in store.list_peers() if p['role'] != 'blocked']
        if not peers:
            return True, 'no peers paired'

        from peer.registry import registry
        reachable, failures = 0, []
        for peer in peers:
            ok, reason = await self.ping(peer['peer_id'])
            if ok:
                reachable += 1
            else:
                failures.append(f'{peer["display_name"] or peer["peer_id"][:8]}: {reason}')
        if reachable:
            self._last_error = '; '.join(failures)
            return True, self._last_error
        self._last_error = '; '.join(failures)
        return False, f'no paired peer reachable — {self._last_error}'

    def status(self) -> str:
        if not self._running:
            return 'disconnected'
        # health_check() records partial failures; surface them as degraded
        # rather than a flat "connected" that hides a peer being down.
        return 'degraded' if self._last_error else 'connected'

    async def ping(self, peer_id: str) -> tuple[bool, str]:
        from peer import backoff
        from peer.registry import registry
        # 探活是后台轮询，和 dds_state 的状态推送一样受退避约束 —— 一个已经明确
        # 拒绝我们的 peer，再探多少次也还是 403。真正要发消息时不走这条路。
        if backoff.should_skip(peer_id):
            return False, 'peer rejected us recently; backing off'
        endpoints = registry.endpoints_for(peer_id)
        result, err = await transport.post_json(
            endpoints, INBOX_PING_PATH, {'channel_id': self.channel_id}, timeout=5.0
        )
        backoff.note_result(peer_id, result is not None, err)
        if result is None:
            return False, err
        store.touch(peer_id)
        return True, ''

    # ── inbound ──────────────────────────────────────────────────────────────

    async def accept(self, peer_id: str, payload: dict) -> tuple[bool, str]:
        """Turn a verified peer payload into an InboundMessage.

        `sender_type='bot'` is what makes the existing manager treat this as A2A:
        it skips human ACL auto-registration and applies the bot trust class that
        collector.py already batches on. The manager registers this verified
        message so collection and tool dispatch can enforce the paired peer's
        current role and tool_filter instead of the Feishu bot allowlist.
        """
        if not self._running:
            return False, 'adapter not running'
        if not isinstance(payload, dict):
            return False, 'message must be an object'
        text = payload.get('text')
        if not isinstance(text, str) or not text.strip() or len(text) > 32000:
            return False, 'text must contain 1..32000 characters'
        for key in ('message_id', 'reply_to_message_id', 'reply_channel_id'):
            if not isinstance(payload.get(key, ''), str) or len(payload.get(key, '')) > 256:
                return False, f'invalid {key}'
        if not isinstance(payload.get('expect_reply', False), bool):
            return False, 'expect_reply must be a boolean'
        wire_id = payload.get('message_id') or uuid4().hex
        reply_to = payload.get('reply_to_message_id', '')
        if reply_to and payload.get('expect_reply'):
            return False, 'a final reply cannot request another reply'

        peer = await asyncio.to_thread(store.get, peer_id)
        if peer is None:
            return False, 'unknown peer'
        if peer['role'] == 'blocked':
            return False, 'blocked'

        now = time.monotonic()
        self._seen = OrderedDict((key, expiry) for key, expiry in self._seen.items() if expiry > now)
        key = (peer_id, wire_id)
        if key in self._seen:
            return True, 'duplicate'
        rate_window = [stamp for stamp in self._inbound_rate.get(peer_id, [])
                       if now - stamp < RATE_LIMIT_WINDOW_S]
        if len(rate_window) >= RATE_LIMIT_MAX:
            self._inbound_rate[peer_id] = rate_window
            return False, 'peer message rate limit exceeded'
        rate_window.append(now)
        self._inbound_rate[peer_id] = rate_window
        if reply_to:
            request = self._requests.get(reply_to)
            if not request or request[0] != peer_id or request[1] <= now:
                # Late/unsolicited results must not start a new autonomous turn.
                return False, 'unknown or expired request'
        self._seen[key] = now + 600
        while len(self._seen) > 4096:
            self._seen.popitem(last=False)

        # A synchronous request's response goes back to its waiting local turn,
        # not the main event queue (which is occupied by that same turn).
        if reply_to and reply_to in self._waiters:
            future = self._waiters[reply_to]
            self._requests.pop(reply_to, None)
            if not future.done():
                future.set_result({'status': 'replied', 'peer_id': peer_id,
                                   'message_id': reply_to, 'text': text})
                await asyncio.to_thread(store.touch, peer_id)
                return True, ''
            return False, 'waiter already finished'

        # Legacy peers (before correlated replies) omit both `reply_channel_id`
        # and `expect_reply`, expecting a single text-only reply to be allowed.
        legacy_request = ('reply_channel_id' not in payload
                          and 'expect_reply' not in payload
                          and not reply_to)
        msg = InboundMessage(
            platform='lan',
            channel_id=self.channel_id,
            user_id=peer_id,
            chat_id=peer_id,  # one conversation per peer
            display_name=peer['display_name'] or peer_id[:12],
            text=text,
            message_id=f'{peer_id}:{wire_id}',
            sender_type='bot',
            chat_type='p2p',
            expect_reply=True if legacy_request else bool(payload.get('expect_reply')),
            lan_message_id=wire_id,
            lan_reply_channel_id=payload.get('reply_channel_id', ''),
        )
        try:
            accepted = await self._on_message(msg)
        except BaseException:
            # The callback may already have published to the event bus before
            # failing. Keep the dedupe marker: retrying physical work is worse
            # than asking the sender to resolve an uncertain delivery manually.
            raise
        if accepted is False:
            self._seen.pop(key, None)
            return False, 'channel input is inactive or peer permission was revoked'
        if reply_to:
            self._requests.pop(reply_to, None)
        await asyncio.to_thread(store.touch, peer_id)
        return True, ''

    async def request(self, peer_id: str, text: str, *, expect_reply: bool = False,
                      target_channel_id: str = '', wait_timeout_s: float = 0,
                      cancel_event: asyncio.Event | None = None) -> dict:
        """Send once; acceptance is not completion. Never retry physical work here."""
        if isinstance(wait_timeout_s, bool) or not isinstance(wait_timeout_s, (int, float)) \
                or not 0 <= wait_timeout_s <= MAX_REPLY_WAIT_S:
            raise ValueError(f'wait_timeout_s must be between 0 and {MAX_REPLY_WAIT_S} seconds')
        if wait_timeout_s and not expect_reply:
            raise ValueError('waiting for a result requires expect_reply=true')
        if cancel_event is not None and not isinstance(cancel_event, asyncio.Event):
            raise ValueError('cancel_event must be an asyncio.Event')
        if cancel_event is not None and cancel_event.is_set():
            return {'status': 'cancelled', 'peer_id': peer_id,
                    'warning': 'Message was not sent because the local task was cancelled.'}
        message_id = uuid4().hex
        future = asyncio.get_running_loop().create_future() if wait_timeout_s else None
        if future is not None:
            self._waiters[message_id] = future
        cancel_task = None
        try:
            await self.send_message(OutboundMessage(
                chat_id=peer_id, text=text, expect_reply=expect_reply,
                message_id=message_id, target_channel_id=target_channel_id,
                cancel_event=cancel_event))
            if future is None:
                return {'status': 'accepted', 'peer_id': peer_id, 'message_id': message_id}
            waiting = {future}
            if cancel_event is not None:
                cancel_task = asyncio.create_task(cancel_event.wait())
                waiting.add(cancel_task)
            done, _ = await asyncio.wait(waiting, timeout=wait_timeout_s,
                                         return_when=asyncio.FIRST_COMPLETED)
            if future in done:
                return future.result()
            return {'status': 'cancelled' if cancel_task in done else 'timeout',
                    'peer_id': peer_id, 'message_id': message_id,
                    'warning': 'No final result received. The peer may still be executing; '
                               'do not assume completion or retry the action blindly.'}
        finally:
            self._waiters.pop(message_id, None)
            if future is not None:
                self._requests.pop(message_id, None)
                if not future.done():
                    future.cancel()
            if cancel_task is not None:
                cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)

    # ── outbound ─────────────────────────────────────────────────────────────

    async def send_message(self, msg: OutboundMessage) -> None:
        """Send to the peer identified by `chat_id`.

        Raises on failure, per the adapter contract — the agent must be told the
        message did not land rather than assume it did.
        """
        peer_id = msg.chat_id
        if not self._running:
            raise RuntimeError('lan channel is not running')
        if msg.reply_to_message_id and msg.expect_reply:
            raise ValueError('a final reply cannot request another reply')
        if not isinstance(msg.expect_reply, bool):
            raise ValueError('expect_reply must be a boolean')
        if not isinstance(msg.target_channel_id, str) or len(msg.target_channel_id) > 256:
            raise ValueError('invalid target channel id')
        if msg.cancel_event is not None and msg.cancel_event.is_set():
            raise RuntimeError('cancelled before LAN message was sent')
        if not peer_id:
            raise ValueError('lan channel requires chat_id = peer_id')
        if msg.files:
            raise ValueError('lan channel does not support attachments yet')

        if not isinstance(msg.text, str) or not msg.text.strip() or len(msg.text) > 32000:
            raise ValueError('text must contain 1..32000 characters')
        peer = await asyncio.to_thread(store.get, peer_id)
        if peer is None:
            raise ValueError(f'unknown peer "{peer_id}" — pair it first (Settings → Peers)')
        if peer['role'] == 'blocked':
            raise ValueError(f'peer "{peer_id}" is blocked')

        from peer.registry import registry
        endpoints = registry.endpoints_for(peer_id)
        if not endpoints:
            raise RuntimeError(
                f'no known endpoint for peer "{peer_id}"; it has not been seen by any '
                f'discovery provider since this agent started'
            )

        payload = {
            'channel_id': msg.target_channel_id,
            'reply_channel_id': self.channel_id,
            'text': msg.text,
            'expect_reply': bool(msg.expect_reply),
            'message_id': msg.message_id or uuid4().hex,
            'reply_to_message_id': msg.reply_to_message_id,
        }
        now = time.monotonic()
        self._requests = {key: value for key, value in self._requests.items() if value[1] > now}
        if msg.expect_reply:
            while len(self._requests) >= 256:
                evict = next((k for k in self._requests if k not in self._waiters), None)
                if evict is None:
                    raise RuntimeError('too many outstanding LAN requests')
                self._requests.pop(evict, None)
            self._requests[payload['message_id']] = (peer_id, now + REQUEST_TTL_S)
        try:
            result, err = await transport.post_json(
                endpoints, INBOX_MESSAGE_PATH, payload, cancel_event=msg.cancel_event)
        except BaseException:
            self._requests.pop(payload['message_id'], None)
            raise
        if result is None:
            self._requests.pop(payload['message_id'], None)
            if err == 'cancelled':
                raise RuntimeError('cancelled while awaiting LAN acceptance; delivery may be unknown')
            raise RuntimeError(f'lan send to "{peer_id}" failed; delivery may be unknown: {err}')
        if not result.get('accepted', False):
            self._requests.pop(payload['message_id'], None)
            raise RuntimeError(
                f'peer "{peer_id}" rejected the message: {result.get("reason", "unknown")}'
            )
        await asyncio.to_thread(store.touch, peer_id)
