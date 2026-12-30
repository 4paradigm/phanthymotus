"""
plugins/asr_dialogue.py — the session clock behind ASR's `asr_kws_dialogue` mode.

「唤醒后连续对话」: after the wake word, or after the robot itself has spoken,
anyone may talk to the robot without the wake word for a while. This module is
the *whole* of the decision "does this utterance belong to a session", written
as a plain class with the clock passed in — no ROS, no threads, no wall clock —
so every rule below is a unit test rather than a rig session. `plugins/asr.py`
feeds it and publishes what it returns; the caller serialises access.

The rule (design v3 §3):

    deadline = last activity + active_s

Activities: the wake word; any utterance accepted inside the session (anyone,
no speaker lock) — at the utterance's end; the robot's voice going silent
(`robot_voice` `speech: false` at t). While the robot's voice is audible the
session cannot expire at all: the robot talking *is* activity, continuously.

There is deliberately no "busy" state and no estimate of how long the robot
will be busy. A robot working silently lets the window lapse; when it next
speaks, its speech opens a new session (`open_on_robot_speech`). That is how
every vendor surveyed in the design does it, because "it finished talking" can
be observed and "it will be busy for N seconds" cannot.

Times. Utterance stamps and `robot_voice` times are microphone clock (capture
epoch seconds); `now` passed to `tick` is the wall clock. They agree to within
transport latency on every robot we run, and the two slacks below absorb that
latency rather than pretend it is zero.
"""

from __future__ import annotations

import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_ACTIVE_S = 20
ACTIVE_S_MIN = 5
ACTIVE_S_MAX = 300
DEFAULT_OPEN_ON_ROBOT_SPEECH = True
DEFAULT_WAKE_GRACE_MS = 800

WAKE_ONLY_TEXT = "【唤醒】"

# How late after the deadline the periodic tick may close a session. A user who
# starts talking just before the deadline is only *seen* starting once VAD has
# detected the onset (min_speech_duration 0.1 s plus a chunk or two) and the
# item has crossed the process queue — so a tick exactly at the deadline would
# close a session the next utterance belongs to. One second covers that with
# room; an utterance arriving later is still judged by its own start_ts.
EXPIRY_SLACK_S = 1.0
# The same latency, for the wake-only grace. Smaller, because every bit of it is
# added to how long a bare 「小范小范」 waits before the robot answers.
GRACE_SLACK_S = 0.3
# VAD reported an onset but no utterance has followed yet. While that onset lies
# inside the window the session is held open (the utterance it becomes will
# belong to it). Bounded, because an onset VAD later discards produces no
# utterance and would otherwise hold the session forever.
SPEECH_HOLD_MAX_S = 15.0
# `robot_voice` sends transitions only, on a RELIABLE topic. If the `false`
# still never comes (the echo-cancellation card crashed mid-sentence), the
# robot is taken to have stopped talking after this long — otherwise a session
# could never expire again.
ROBOT_VOICE_STALE_S = 300.0
# How much robot-voice history is kept for `robot_speaking` on utterances. An
# utterance is at most VAD_MAX_SPEECH_S long and transcribed within seconds.
ROBOT_VOICE_HISTORY_S = 120.0

ROUTE_WAKE = "wake"              # publish as a wake utterance (kws_triggered)
ROUTE_DIALOGUE = "dialogue"      # publish as an in-session utterance
ROUTE_BACKGROUND = "background"  # out of session: <asr>/asr_background as today
ROUTE_HOLD = "hold"              # wake word alone: held for the grace window

# What a caller may be told to do, in order, before the utterance itself:
ACTION_SESSION = "session"       # a session start/end transition (logged, shown in info)
ACTION_WAKE_ONLY = "wake_only"   # publish a held wake-only utterance as 【唤醒】

Action = Tuple[str, Dict[str, Any]]


def clamp_active_s(value: Any) -> int:
    try:
        seconds = int(float(value))
    except (TypeError, ValueError):
        return DEFAULT_ACTIVE_S
    return max(ACTIVE_S_MIN, min(ACTIVE_S_MAX, seconds))


def clamp_grace_ms(value: Any) -> int:
    try:
        ms = int(float(value))
    except (TypeError, ValueError):
        return DEFAULT_WAKE_GRACE_MS
    return max(0, min(5000, ms))


class Outcome:
    """What to do with one utterance: `actions` first, in order, then `route`."""

    __slots__ = ("route", "session_id", "opened_by", "actions", "merged")

    def __init__(self, route: Optional[str] = None, session_id: Optional[str] = None,
                 opened_by: Optional[str] = None,
                 actions: Optional[List[Action]] = None,
                 merged: Optional[Dict[str, Any]] = None) -> None:
        self.route = route
        self.session_id = session_id
        self.opened_by = opened_by
        self.actions: List[Action] = actions if actions is not None else []
        # The held wake-only this utterance was merged into, when it was — so
        # the caller can carry the wake's own fields (its direction) across.
        self.merged = merged

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"Outcome(route={self.route!r}, session_id={self.session_id!r}, "
                f"opened_by={self.opened_by!r}, actions={self.actions!r})")


class DialogueSession:
    """One microphone's dialogue session. Not thread-safe: the caller locks."""

    def __init__(self, active_s: Any = DEFAULT_ACTIVE_S,
                 open_on_robot_speech: Any = DEFAULT_OPEN_ON_ROBOT_SPEECH,
                 wake_grace_ms: Any = DEFAULT_WAKE_GRACE_MS,
                 new_id: Optional[Callable[[], str]] = None) -> None:
        self.active_s = DEFAULT_ACTIVE_S
        self.open_on_robot_speech = DEFAULT_OPEN_ON_ROBOT_SPEECH
        self.wake_grace_s = DEFAULT_WAKE_GRACE_MS / 1000.0
        self.configure(active_s, open_on_robot_speech, wake_grace_ms)
        self._new_id = new_id or (lambda: uuid.uuid4().hex[:12])

        self.session_id: Optional[str] = None
        self.opened_by: Optional[str] = None
        self.last_activity = 0.0

        self.robot_speaking = False
        self._robot_speaking_wall: Optional[float] = None
        self.robot_voice_seen = False

        self._pending: Optional[Dict[str, Any]] = None   # held wake-only
        self._hold_onset: Optional[float] = None         # VAD onset, mic clock

        self.sessions_opened = 0
        self.last_end: Optional[Dict[str, Any]] = None

    # ── configuration ────────────────────────────────────────────────────

    def configure(self, active_s: Any = None, open_on_robot_speech: Any = None,
                  wake_grace_ms: Any = None) -> None:
        """Live. A shorter `active_s` applies to the open session at once."""
        if active_s is not None:
            self.active_s = clamp_active_s(active_s)
        if open_on_robot_speech is not None:
            self.open_on_robot_speech = bool(open_on_robot_speech)
        if wake_grace_ms is not None:
            self.wake_grace_s = clamp_grace_ms(wake_grace_ms) / 1000.0

    # ── state ────────────────────────────────────────────────────────────

    @property
    def is_open(self) -> bool:
        return self.session_id is not None

    def deadline(self) -> Optional[float]:
        """Mic-clock time the session lapses; inf while the robot is audible."""
        if not self.is_open:
            return None
        if self.robot_speaking:
            return float("inf")
        return self.last_activity + self.active_s

    def next_due(self) -> Optional[float]:
        """Earliest time `tick` could have something to do, or None."""
        due: List[float] = []
        if self._pending is not None:
            due.append(self._pending["deadline"] + GRACE_SLACK_S)
        deadline = self.deadline()
        if deadline is not None and deadline != float("inf"):
            due.append(deadline + EXPIRY_SLACK_S)
        return min(due) if due else None

    def snapshot(self) -> Dict[str, Any]:
        deadline = self.deadline()
        return {
            "session_id": self.session_id,
            "opened_by": self.opened_by,
            "deadline": (None if deadline is None
                         else ("robot_speaking" if deadline == float("inf")
                               else round(deadline, 3))),
            "robot_speaking": self.robot_speaking,
            "robot_voice_seen": self.robot_voice_seen,
            "wake_only_pending": self._pending is not None,
            "sessions_opened": self.sessions_opened,
            "last_end": dict(self.last_end) if self.last_end else None,
            "active_s": self.active_s,
            "open_on_robot_speech": self.open_on_robot_speech,
            "wake_grace_ms": int(round(self.wake_grace_s * 1000)),
        }

    # ── transitions (internal) ───────────────────────────────────────────

    def _open(self, opened_by: str, t: float) -> Action:
        self.session_id = self._new_id()
        self.opened_by = opened_by
        self.last_activity = t
        self.sessions_opened += 1
        return (ACTION_SESSION, {"event": "start", "session_id": self.session_id,
                                 "opened_by": opened_by, "t": round(float(t), 3)})

    def _close(self, reason: str, t: float) -> List[Action]:
        actions: List[Action] = []
        if self._pending is not None:
            # A wake word nobody followed up on is still a wake word: on a
            # timeout it is said. Any other close (control, config, stop, a new
            # wake) supersedes it.
            if reason == "timeout":
                actions.append((ACTION_WAKE_ONLY, self._pending))
            self._pending = None
        event = {"event": "end", "session_id": self.session_id,
                 "opened_by": self.opened_by, "reason": reason,
                 "t": round(float(t), 3)}
        actions.append((ACTION_SESSION, event))
        self.last_end = event
        self.session_id = None
        self.opened_by = None
        return actions

    def _held_open(self, deadline: float) -> bool:
        return self._hold_onset is not None and self._hold_onset <= deadline

    # ── inputs ───────────────────────────────────────────────────────────

    def sync_robot_voice(self, speaking: bool, now: float) -> None:
        """Adopt the robot-voice state seen while this session was not being fed.

        Silent on purpose — no session is opened or extended. Used when the
        mode is (re)entered, so a `speech: true` that arrived in another mode,
        or a `false` that did, cannot leave the flag stuck.
        """
        self.robot_speaking = bool(speaking)
        self._robot_speaking_wall = float(now) if speaking else None

    def on_speech_start(self, t: float) -> None:
        """VAD saw speech begin. Holds the session/grace until the utterance arrives."""
        if self._hold_onset is None:
            self._hold_onset = float(t)

    def on_utterance(self, start_ts: float, end_ts: float, *, wake: bool,
                     wake_only: bool = False, speech_start: Optional[float] = None,
                     payload: Optional[Dict[str, Any]] = None) -> Outcome:
        """Route one transcribed, non-empty utterance.

        `start_ts` decides session membership (the audio start, pre-roll
        included, as published in `audio_start_ts`); `speech_start` — the same
        minus the pre-roll — decides whether it follows a bare wake word within
        the grace, which is about when the person started talking. `payload` is
        opaque: kept with a held wake-only and handed back when it is flushed.
        """
        self._hold_onset = None
        start_ts = float(start_ts)
        end_ts = float(end_ts)
        speech_start = start_ts if speech_start is None else float(speech_start)
        outcome = Outcome()

        merged = None
        if self._pending is not None:
            if speech_start <= self._pending["deadline"]:
                merged = self._pending
            else:
                outcome.actions.append((ACTION_WAKE_ONLY, self._pending))
            self._pending = None

        deadline = self.deadline()
        if deadline is not None and start_ts > deadline:
            outcome.actions.extend(self._close("timeout", deadline))

        if wake:
            if merged is None:
                # A wake word inside a session starts a new one: the timer is
                # reset and the id changes, so agent-core can tell the turns
                # apart. One straight after a bare wake word is the same wake.
                if self.is_open:
                    outcome.actions.extend(self._close("rewake", end_ts))
                outcome.actions.append(self._open("wake", end_ts))
            self.last_activity = max(self.last_activity, end_ts)
            if wake_only:
                self._pending = {"deadline": end_ts + self.wake_grace_s,
                                 "session_id": self.session_id,
                                 "opened_by": self.opened_by,
                                 "payload": payload}
                outcome.route = ROUTE_HOLD
            else:
                outcome.route = ROUTE_WAKE
        elif merged is not None and self.is_open:
            self.last_activity = max(self.last_activity, end_ts)
            outcome.route = ROUTE_WAKE
        elif self.is_open:
            self.last_activity = max(self.last_activity, end_ts)
            outcome.route = ROUTE_DIALOGUE
        else:
            outcome.route = ROUTE_BACKGROUND
        outcome.merged = merged
        outcome.session_id = self.session_id
        outcome.opened_by = self.opened_by
        return outcome

    def on_empty_utterance(self) -> None:
        """An utterance that transcribed to nothing: releases the onset hold."""
        self._hold_onset = None

    def on_robot_voice(self, speech: bool, t: float, now: float) -> List[Action]:
        """`<input>/robot_voice` transition, t in mic clock."""
        self.robot_voice_seen = True
        t = float(t)
        actions: List[Action] = []
        if speech:
            if self.robot_speaking:
                return actions
            deadline = self.deadline()
            if deadline is not None and t > deadline and not self._held_open(deadline):
                actions.extend(self._close("timeout", deadline))
            self.robot_speaking = True
            self._robot_speaking_wall = float(now)
            if not self.is_open and self.open_on_robot_speech:
                # At speech *start*, so the user can barge in on it.
                actions.append(self._open("robot_speech", t))
            return actions
        if not self.robot_speaking:
            return actions
        self.robot_speaking = False
        self._robot_speaking_wall = None
        if self.is_open:
            self.last_activity = max(self.last_activity, t)
        return actions

    def tick(self, now: float) -> List[Action]:
        """Periodic: notices expiry and the end of the grace with nothing said."""
        now = float(now)
        actions: List[Action] = []
        if (self.robot_speaking and self._robot_speaking_wall is not None
                and now - self._robot_speaking_wall > ROBOT_VOICE_STALE_S):
            self.robot_speaking = False
            self._robot_speaking_wall = None
            if self.is_open:
                self.last_activity = max(self.last_activity, now)
        if self._hold_onset is not None and now - self._hold_onset > SPEECH_HOLD_MAX_S:
            self._hold_onset = None
        if self._pending is not None:
            grace_end = self._pending["deadline"]
            if now > grace_end + GRACE_SLACK_S and not self._held_open(grace_end):
                actions.append((ACTION_WAKE_ONLY, self._pending))
                self._pending = None
        deadline = self.deadline()
        if (deadline is not None and now > deadline + EXPIRY_SLACK_S
                and not self._held_open(deadline)):
            actions.extend(self._close("timeout", deadline))
        return actions

    def end(self, reason: str, t: float, session_id: Optional[str] = None) -> List[Action]:
        """Close on request. A `session_id` that is not the current one is ignored."""
        if not self.is_open:
            self._pending = None
            return []
        if session_id and session_id != self.session_id:
            return []
        return self._close(reason, t)


class RobotVoiceHistory:
    """Recent intervals in which the robot's voice was audible, for `robot_speaking`."""

    def __init__(self, keep_s: float = ROBOT_VOICE_HISTORY_S) -> None:
        self._keep_s = keep_s
        self._intervals: List[List[Optional[float]]] = []   # [start, end|None]
        self.speaking = False

    def add(self, speech: bool, t: float) -> None:
        t = float(t)
        if speech:
            if not self.speaking:
                self._intervals.append([t, None])
                self.speaking = True
        elif self.speaking:
            self._intervals[-1][1] = max(t, self._intervals[-1][0])
            self.speaking = False
        horizon = t - self._keep_s
        self._intervals = [iv for iv in self._intervals
                           if iv[1] is None or iv[1] >= horizon]

    def overlaps(self, start: float, end: float) -> bool:
        for begin, finish in self._intervals:
            if begin <= end and (finish is None or finish >= start):
                return True
        return False

    def clear(self) -> None:
        self._intervals = []
        self.speaking = False


__all__ = [
    "DialogueSession", "RobotVoiceHistory", "Outcome",
    "DEFAULT_ACTIVE_S", "ACTIVE_S_MIN", "ACTIVE_S_MAX",
    "DEFAULT_OPEN_ON_ROBOT_SPEECH", "DEFAULT_WAKE_GRACE_MS", "WAKE_ONLY_TEXT",
    "ROUTE_WAKE", "ROUTE_DIALOGUE", "ROUTE_BACKGROUND", "ROUTE_HOLD",
    "ACTION_SESSION", "ACTION_WAKE_ONLY", "clamp_active_s", "clamp_grace_ms",
]
