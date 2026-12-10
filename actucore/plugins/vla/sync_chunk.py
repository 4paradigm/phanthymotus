"""Producer half of motus.sync_chunk/1. The caller serializes these calls with publish."""

from __future__ import annotations

from dataclasses import dataclass

from .negotiate import SYNC_SCHEMA, _finite


def _positive_int(value):
    return type(value) is int and value > 0


def _clocks(wall_ms, mono_s):
    return _positive_int(wall_ms) and _finite(mono_s) and mono_s >= 0


def _vector(values, dof):
    return isinstance(values, (list, tuple)) and len(values) == dof and all(map(_finite, values))


@dataclass(frozen=True)
class _Measured:
    stamp: int
    received: float
    expires: float
    values: tuple
    ready: bool
    stationary: bool
    holder: str | None


@dataclass
class _Lease:
    identity: tuple
    obs_state: tuple
    size: int
    deadline: int
    expires: float
    last_wall: int
    last_mono: float
    first_wall: int = 0
    first_mono: float = 0.
    sent: int = 0
    retired: bool = False


class SyncGate:
    def __init__(self, options, source):
        if not isinstance(source, str) or not source.strip():
            raise ValueError("sync_chunk requires a command source")
        self.options = options
        self.source = source
        self.active = None
        self.blocked = False
        self.completion_ms = 0
        self._completion_mono = None
        self._state = None
        self._state_stamp = 0

    @property
    def phase(self):
        if self.blocked:
            return "blocked"
        lease = self.active
        if lease is None:
            return "awaiting_ready"
        return "awaiting_terminal" if lease.retired or lease.sent == lease.size else "executing"

    def expire(self, wall_ms, mono_s) -> bool:
        """Latch expiry (including while paused); expiry never releases a physical lease."""
        lease = self.active
        if lease is None:
            return False
        if not (_clocks(wall_ms, mono_s) and lease.last_wall <= wall_ms < lease.deadline and
                lease.last_mono <= mono_s < lease.expires):
            self.blocked = True
        return self.blocked

    def feedback(self, payload, wall_ms, mono_s, *, expected_kind=None) -> bool:
        if not isinstance(payload, dict) or payload.get("schema") != SYNC_SCHEMA or not _clocks(wall_ms, mono_s):
            return False
        kind, stamp = payload.get("kind"), payload.get("stamp_ms")
        if expected_kind is not None and kind != expected_kind:
            return False
        if kind == "state":
            window = self.options["watchdog_ms"]
            if not _positive_int(stamp) or stamp > wall_ms:
                self._state = None
                return False
            if stamp < self._state_stamp:
                return False  # Never replace newer measurements with a delayed one.
            ready, stationary, holder = (payload.get(k) for k in ("ready", "stationary", "holder"))
            values = payload.get("values")
            valid = (wall_ms - stamp < window and type(ready) is bool and type(stationary) is bool and
                     "holder" in payload and (holder is None or isinstance(holder, str) and holder.strip()) and
                     _vector(values, self.options["dof"]))
            if stamp == self._state_stamp or not valid:
                old = self._state
                if not valid or old is None or (tuple(values), ready, stationary, holder) != (
                        old.values, old.ready, old.stationary, old.holder):
                    self._state = None
                self._state_stamp = stamp
                return False  # Even an identical replay must not renew its monotonic expiry.
            self._state_stamp = stamp
            self._state = _Measured(stamp, mono_s, mono_s + (window - (wall_ms - stamp)) / 1000,
                                    tuple(values), ready, stationary, holder)
            if self.active is not None and holder not in (None, self.source):
                self.active.retired = True
            return True

        if kind != "terminal" or self.active is None:
            return False
        lease = self.active
        expired = self.expire(wall_ms, mono_s)
        session, generation, chunk = (payload.get(k) for k in ("session_id", "generation", "chunk_id"))
        if (not _positive_int(generation) or not _positive_int(chunk) or
                (payload.get("source"), session, generation, chunk) != lease.identity or
                not lease.sent or not _positive_int(stamp) or stamp > wall_ms or
                payload.get("stationary") is not True):
            return False
        status = payload.get("status")
        if status == "aborted":
            # The driver may have aborted the first step while later steps were still in flight.
            if stamp < lease.first_wall or mono_s < lease.first_mono:
                return False
            self.blocked = True
            self.completion_ms = max(self.completion_ms, stamp)
            self._completion_mono = max(self._completion_mono or 0., mono_s)
        elif (status == "completed" and not expired and lease.sent == lease.size and
              lease.last_wall < stamp and lease.last_mono <= mono_s):
            self.completion_ms, self._completion_mono = stamp, mono_s
        else:
            return False
        self.active = self._state = None
        return True

    def _fresh_state(self, wall, mono):
        state = self._state
        return (state is not None and _clocks(wall, mono) and state.received <= mono < state.expires and
                0 <= wall - state.stamp < self.options["watchdog_ms"] and state.stamp > self.completion_ms and
                (self._completion_mono is None or state.received > self._completion_mono))

    def _at_rest(self, values, *, exact=False):
        state = self._state
        if not (state.ready and state.stationary and state.holder in (None, self.source) and
                _vector(values, self.options["dof"])):
            return False
        if exact:
            return tuple(values) == state.values  # same measured q as the bound state/joint observation
        return all(abs(a - b) <= limit for a, b, limit in zip(values, state.values, self.options["max_state_drift"]))

    def can_infer(self, obs, wall_ms, mono_s) -> bool:
        return self._can_use(obs, wall_ms, mono_s)

    def _can_use(self, obs, wall_ms, mono_s, *, measured=None):
        if self.active is not None or self.blocked or not self._fresh_state(wall_ms, mono_s):
            return False
        if measured is not None:
            values, stamp, received = measured
            window = self.options["watchdog_ms"]
            if not (_positive_int(stamp) and stamp > self.completion_ms and 0 <= wall_ms - stamp < window and
                    _finite(received) and 0 <= mono_s - received < window / 1000 and
                    (self._completion_mono is None or received > self._completion_mono) and
                    self._at_rest(values, exact=True)):
                return False
        if not self._at_rest(getattr(obs, "state", None), exact=measured is None):
            return False
        refs, images = getattr(obs, "obs_stamps_ns", None), getattr(obs, "images", None)
        if not isinstance(images, dict) or not self._channels_match(refs, images):
            return False
        stamps = [refs["state"], *refs["images"].values()]
        wait = self.options["max_infer_wait_ms"]
        if (any(not _positive_int(ns) or ns // 10**6 <= self.completion_ms or
                 not 0 <= wall_ms - ns // 10**6 <= wait for ns in stamps) or
                getattr(obs, "t_capture_ms", None) != min(stamps) // 10**6):
            return False
        arrived = getattr(obs, "received_mono", None)
        return (self._channels_match(arrived, images) and
                all(_finite(t) and 0 <= t <= mono_s and (mono_s - t) * 1000 <= wait and
                    (self._completion_mono is None or t > self._completion_mono)
                    for t in (arrived["state"], *arrived["images"].values())))

    @staticmethod
    def _channels_match(refs, images):
        return (isinstance(refs, dict) and refs.keys() == {"state", "images"} and
                isinstance(refs["images"], dict) and refs["images"].keys() == images.keys())

    def begin(self, session_id, generation, chunk_id, obs, wall_ms, mono_s, size, *, measured) -> bool:
        if (not isinstance(session_id, str) or not session_id.strip() or not _positive_int(generation) or
                not _positive_int(chunk_id) or not _positive_int(size) or size > self.options["exec_steps"] or
                measured is None or not self._can_use(obs, wall_ms, mono_s, measured=measured)):
            return False
        budget = self.options["chunk_deadline_ms"]
        self.active = _Lease((self.source, session_id, generation, chunk_id), tuple(obs.state), size,
                             wall_ms + budget, mono_s + budget / 1000, wall_ms, mono_s)
        return True

    def fields(self):
        lease = self.active
        if lease is None:
            raise RuntimeError("no active sync_chunk")
        _, session, generation, chunk = lease.identity
        return dict(execution_mode="sync_chunk", session_id=session, generation=generation, chunk_id=chunk,
                    chunk_deadline_ms=lease.deadline, obs_state=list(lease.obs_state))

    def can_step(self, wall_ms, mono_s) -> bool:
        if self.active is None or self.expire(wall_ms, mono_s):
            return False
        lease = self.active
        if lease.retired or lease.sent == lease.size:
            return False
        if not self._fresh_state(wall_ms, mono_s) or self._state.holder not in (None, self.source):
            lease.retired = True
            return False
        return lease.sent > 0 or self._at_rest(lease.obs_state)

    def sent(self, index, wall_ms, mono_s):
        """Record a dispatch attempt, even if the transport subsequently fails ambiguously."""
        if not self.can_step(wall_ms, mono_s) or type(index) is not int or index != self.active.sent:
            raise ValueError("sync step is not authorized or is out of order")
        if not self.active.sent:
            self.active.first_wall, self.active.first_mono = wall_ms, mono_s
        self.active.sent += 1
        self.active.last_wall, self.active.last_mono = wall_ms, mono_s

    def invalidate(self):
        self._state = None
        if self.active is not None:
            if self.active.sent:
                self.active.retired = True  # A change of task cannot retire the physical lease.
            else:
                self.active = None
                self.blocked = False

    def reset_after_confirmed_stop(self, wall_ms, mono_s):
        """Forget the local lease, but disallow queued pre-reset measurements."""
        self.active = self._state = None
        self.blocked = False
        self.completion_ms = max(self.completion_ms, wall_ms)
        self._completion_mono = mono_s

    def rearm(self):
        """Explicit restart can clear a confirmed abort, never an unconfirmed lease."""
        if self.active is None:
            self.blocked = False
