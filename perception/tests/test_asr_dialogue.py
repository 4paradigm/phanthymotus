"""
tests/test_asr_dialogue.py — the `asr_kws_dialogue` session clock, on its own.

Pure: every time is passed in, so each rule in design v3 §3 is one test.
`T` is an arbitrary mic-clock epoch; `now` for `tick` is on the same axis.
"""

from __future__ import annotations

import itertools

import pytest

from vision_stubs import PERCEPTION_ROOT  # noqa: F401  (sys.path)

from plugins import asr_dialogue as d  # noqa: E402

T = 1_700_000_000.0


def session(**kw) -> d.DialogueSession:
    ids = itertools.count(1)
    kw.setdefault("active_s", 20)
    return d.DialogueSession(new_id=lambda: f"s{next(ids)}", **kw)


def events(actions):
    return [item for kind, item in actions if kind == d.ACTION_SESSION]


def wake_onlys(actions):
    return [item for kind, item in actions if kind == d.ACTION_WAKE_ONLY]


# ── opening ──────────────────────────────────────────────────────────────────

def test_an_utterance_with_no_session_goes_to_the_background():
    s = session()
    out = s.on_utterance(T, T + 1, wake=False)
    assert out.route == d.ROUTE_BACKGROUND
    assert out.actions == [] and out.session_id is None


def test_the_wake_word_opens_a_session():
    s = session()
    out = s.on_utterance(T, T + 2, wake=True)
    assert out.route == d.ROUTE_WAKE
    assert events(out.actions) == [{"event": "start", "session_id": "s1",
                                    "opened_by": "wake", "t": T + 2}]
    assert (out.session_id, out.opened_by) == ("s1", "wake")
    assert s.deadline() == T + 22


def test_robot_speech_opens_a_session_at_its_start():
    s = session()
    actions = s.on_robot_voice(True, T + 5, now=T + 5)
    assert events(actions) == [{"event": "start", "session_id": "s1",
                                "opened_by": "robot_speech", "t": T + 5}]
    # A barge-in while it is still talking belongs to it.
    out = s.on_utterance(T + 6, T + 7, wake=False)
    assert out.route == d.ROUTE_DIALOGUE
    assert out.opened_by == "robot_speech"


def test_robot_speech_does_not_open_one_when_switched_off():
    s = session(open_on_robot_speech=False)
    assert s.on_robot_voice(True, T, now=T) == []
    assert not s.is_open
    assert s.on_robot_voice(False, T + 3, now=T + 3) == []
    assert s.on_utterance(T + 4, T + 5, wake=False).route == d.ROUTE_BACKGROUND


# ── extension ────────────────────────────────────────────────────────────────

def test_anyone_speaking_inside_the_session_extends_it():
    s = session()
    s.on_utterance(T, T + 2, wake=True)                 # deadline T+22
    out = s.on_utterance(T + 21, T + 25, wake=False)    # starts inside
    assert out.route == d.ROUTE_DIALOGUE and out.session_id == "s1"
    assert s.deadline() == T + 45, "extended from the utterance's end"


def test_membership_is_by_start_not_by_when_it_was_transcribed():
    s = session()
    s.on_utterance(T, T + 2, wake=True)                 # deadline T+22
    s.on_speech_start(T + 21.5)
    # The tick runs well past the deadline while the utterance is still being
    # spoken and transcribed — the onset holds the session.
    assert s.tick(T + 30) == []
    out = s.on_utterance(T + 21.5, T + 29, wake=False)
    assert out.route == d.ROUTE_DIALOGUE


def test_an_utterance_starting_after_the_deadline_closes_and_goes_to_background():
    s = session()
    s.on_utterance(T, T + 2, wake=True)
    out = s.on_utterance(T + 22.5, T + 24, wake=False)
    assert out.route == d.ROUTE_BACKGROUND
    assert events(out.actions) == [{"event": "end", "session_id": "s1",
                                    "opened_by": "wake", "reason": "timeout",
                                    "t": T + 22}]


# ── robot speaking ───────────────────────────────────────────────────────────

def test_the_robot_speaking_holds_the_session_open():
    s = session()
    s.on_utterance(T, T + 2, wake=True)
    s.on_robot_voice(True, T + 3, now=T + 3)
    assert s.deadline() == float("inf")
    assert s.tick(T + 200) == [], "no expiry while the robot is audible"


def test_robot_speech_ending_is_activity():
    s = session()
    s.on_utterance(T, T + 2, wake=True)
    s.on_robot_voice(True, T + 3, now=T + 3)
    assert s.on_robot_voice(False, T + 40, now=T + 40) == []
    assert s.deadline() == T + 60
    assert s.tick(T + 60.5) == [], "inside the expiry slack"
    assert events(s.tick(T + 61.5))[0]["t"] == T + 60


def test_a_robot_voice_that_never_ends_goes_stale():
    s = session()
    s.on_robot_voice(True, T, now=T)
    s.tick(T + d.ROBOT_VOICE_STALE_S + 1)
    assert s.robot_speaking is False
    assert s.deadline() == T + d.ROBOT_VOICE_STALE_S + 1 + 20


def test_duplicate_transitions_are_ignored():
    s = session()
    s.on_robot_voice(True, T, now=T)
    assert s.on_robot_voice(True, T + 1, now=T + 1) == []
    assert s.sessions_opened == 1


# ── expiry ───────────────────────────────────────────────────────────────────

def test_expiry_is_noticed_with_nothing_said():
    s = session(active_s=5)
    s.on_utterance(T, T + 1, wake=True)
    assert s.next_due() == T + 6 + d.EXPIRY_SLACK_S
    assert s.tick(T + 6.5) == []
    actions = s.tick(T + 7.5)
    assert events(actions) == [{"event": "end", "session_id": "s1",
                                "opened_by": "wake", "reason": "timeout", "t": T + 6}]
    assert not s.is_open and s.next_due() is None


def test_a_stale_onset_does_not_hold_the_session_for_ever():
    s = session(active_s=5)
    s.on_utterance(T, T + 1, wake=True)
    s.on_speech_start(T + 5)                     # a cough VAD later discarded
    assert s.tick(T + 10) == []
    assert events(s.tick(T + 5 + d.SPEECH_HOLD_MAX_S + 1))[0]["reason"] == "timeout"


def test_an_onset_after_the_deadline_does_not_hold():
    s = session(active_s=5)
    s.on_utterance(T, T + 1, wake=True)
    s.on_speech_start(T + 6.5)
    assert events(s.tick(T + 7.5))[0]["reason"] == "timeout"


def test_an_empty_transcript_releases_the_hold():
    s = session(active_s=5)
    s.on_utterance(T, T + 1, wake=True)
    s.on_speech_start(T + 5.5)
    assert s.tick(T + 7.5) == []
    s.on_empty_utterance()
    assert events(s.tick(T + 7.6))[0]["reason"] == "timeout"


def test_robot_speech_after_a_lapsed_session_reopens_a_new_one():
    s = session(active_s=5)
    s.on_utterance(T, T + 1, wake=True)
    actions = s.on_robot_voice(True, T + 30, now=T + 30)
    assert [(e["event"], e.get("reason")) for e in events(actions)] == [
        ("end", "timeout"), ("start", None)]
    assert events(actions)[0]["t"] == T + 6
    assert s.session_id == "s2" and s.opened_by == "robot_speech"


# ── re-wake ──────────────────────────────────────────────────────────────────

def test_a_wake_inside_a_session_starts_a_new_one():
    s = session()
    s.on_robot_voice(True, T, now=T)
    s.on_robot_voice(False, T + 3, now=T + 3)
    out = s.on_utterance(T + 10, T + 12, wake=True)
    assert out.route == d.ROUTE_WAKE
    assert [(e["event"], e["session_id"], e.get("reason")) for e in events(out.actions)] == [
        ("end", "s1", "rewake"), ("start", "s2", None)]
    assert (out.session_id, out.opened_by) == ("s2", "wake")
    assert s.deadline() == T + 32, "timer reset from the new wake"


# ── control / config / stop ──────────────────────────────────────────────────

def test_control_ends_the_session():
    s = session()
    s.on_utterance(T, T + 2, wake=True)
    actions = s.end("control", T + 5)
    assert events(actions) == [{"event": "end", "session_id": "s1",
                                "opened_by": "wake", "reason": "control", "t": T + 5}]
    assert s.on_utterance(T + 6, T + 7, wake=False).route == d.ROUTE_BACKGROUND


def test_control_for_another_session_is_ignored():
    s = session()
    s.on_utterance(T, T + 2, wake=True)
    assert s.end("control", T + 5, session_id="stale") == []
    assert s.is_open
    assert s.end("control", T + 5, session_id="s1")[0][1]["reason"] == "control"


def test_ending_with_no_session_is_a_no_op():
    assert session().end("config", T) == []


@pytest.mark.parametrize("reason", ["config", "stop"])
def test_config_and_stop_close_with_their_reason(reason):
    s = session()
    s.on_utterance(T, T + 2, wake=True)
    assert events(s.end(reason, T + 3))[0]["reason"] == reason


def test_configure_is_live_and_clamped():
    s = session()
    s.on_utterance(T, T + 2, wake=True)
    s.configure(active_s=8)
    assert s.deadline() == T + 10
    s.configure(active_s=1)
    assert s.active_s == d.ACTIVE_S_MIN
    s.configure(active_s=10_000)
    assert s.active_s == d.ACTIVE_S_MAX
    s.configure(active_s="nonsense")
    assert s.active_s == d.DEFAULT_ACTIVE_S


def test_defaults_match_the_contract():
    s = d.DialogueSession()
    assert s.active_s == 20
    assert s.open_on_robot_speech is True
    assert s.wake_grace_s == pytest.approx(0.8)


# ── wake word alone: the grace ───────────────────────────────────────────────

def test_a_bare_wake_word_is_held_for_the_grace():
    s = session()
    out = s.on_utterance(T, T + 1, wake=True, wake_only=True, payload={"p": 1})
    assert out.route == d.ROUTE_HOLD
    assert events(out.actions)[0]["event"] == "start", "the session opens at once"
    assert s.next_due() == pytest.approx(T + 1.8 + d.GRACE_SLACK_S)


def test_grace_with_nothing_said_publishes_the_wake_alone():
    s = session()
    s.on_utterance(T, T + 1, wake=True, wake_only=True, payload={"p": 1})
    assert s.tick(T + 1.9) == [], "still inside grace + slack"
    flushed = wake_onlys(s.tick(T + 2.2))
    assert flushed == [{"deadline": T + 1.8, "session_id": "s1",
                        "opened_by": "wake", "payload": {"p": 1}}]
    assert s.is_open, "the session stays open; only the wait is over"
    assert s.tick(T + 3) == []


def test_speech_inside_the_grace_merges_into_the_wake():
    s = session()
    s.on_utterance(T, T + 1, wake=True, wake_only=True, payload={"p": 1})
    s.on_speech_start(T + 1.6)
    assert s.tick(T + 3) == [], "an onset inside the grace keeps it waiting"
    out = s.on_utterance(T + 1.1, T + 3.5, wake=False, speech_start=T + 1.6)
    assert out.route == d.ROUTE_WAKE, "published as the wake utterance"
    assert out.session_id == "s1" and out.actions == []
    assert out.merged["payload"] == {"p": 1}
    assert s.deadline() == T + 23.5


def test_speech_after_the_grace_flushes_the_wake_first():
    s = session()
    s.on_utterance(T, T + 1, wake=True, wake_only=True, payload={"p": 1})
    # The tick has not run yet (a busy worker); the utterance arrives first.
    out = s.on_utterance(T + 1.5, T + 4, wake=False, speech_start=T + 2.0)
    assert out.route == d.ROUTE_DIALOGUE
    assert [kind for kind, _ in out.actions] == [d.ACTION_WAKE_ONLY]
    assert out.merged is None


def test_pre_roll_does_not_count_towards_the_grace():
    """`speech_start` (pre-roll stripped) decides, not `audio_start_ts`."""
    s = session()
    s.on_utterance(T, T + 1, wake=True, wake_only=True)
    out = s.on_utterance(T + 1.5, T + 4, wake=False, speech_start=T + 2.0)
    assert out.merged is None


def test_a_wake_straight_after_a_bare_wake_is_the_same_session():
    s = session()
    s.on_utterance(T, T + 1, wake=True, wake_only=True)
    out = s.on_utterance(T + 1.2, T + 3, wake=True, speech_start=T + 1.4)
    assert out.route == d.ROUTE_WAKE and out.session_id == "s1"
    assert out.actions == []


def test_control_drops_a_held_wake():
    s = session()
    s.on_utterance(T, T + 1, wake=True, wake_only=True)
    assert wake_onlys(s.end("control", T + 1.2)) == []
    assert s.tick(T + 5) == []


# ── RobotVoiceHistory ────────────────────────────────────────────────────────

def test_history_marks_overlap_with_an_audible_interval():
    h = d.RobotVoiceHistory()
    h.add(False, T)
    h.add(True, T + 1)
    h.add(False, T + 3)
    assert h.overlaps(T + 2.5, T + 4)
    assert h.overlaps(T, T + 1)
    assert not h.overlaps(T + 3.1, T + 5)
    h.add(True, T + 10)
    assert h.overlaps(T + 20, T + 21), "an open interval runs to now"


def test_history_forgets_old_intervals():
    h = d.RobotVoiceHistory(keep_s=10)
    h.add(True, T)
    h.add(False, T + 1)
    h.add(True, T + 30)
    assert not h.overlaps(T, T + 1)


def test_sync_robot_voice_adopts_the_state_silently():
    s = session()
    s.sync_robot_voice(True, now=T)
    assert s.robot_speaking and not s.is_open, "no session is opened by a sync"
    s.sync_robot_voice(False, now=T + 1)
    assert not s.robot_speaking
