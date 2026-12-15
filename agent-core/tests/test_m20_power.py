"""Black-box cycles with an explicit monotonic clock and no network."""
import asyncio
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m20_power.watch import VOICE, RETURN, Settings, Watch, percent_text
from m20_power.signals import battery, charge_code

EXAMPLE = Path(__file__).resolve().parents[2] / "docs/m20-power/config.example.json"


def snapshot(at, pct, other=38):
    def slot(index, n):
        return dict(slot=index, state="present", soc_percent=n, voltage_v=75.15, current_a=-1.78,
                    nominal_capacity_ah=4.5, remaining_capacity_ah=1.0)
    return dict(state="fresh", fresh=True, data_quality="valid", reported_slot_count=2,
                slot_count_issue=None, age_s=0, received_at_unix_s=at, source_stamp=None,
                slots=[slot(0, other), slot(1, pct)], summary=dict(present_slot_count=2,
                min_soc_percent=min(pct, other), soc_difference_percent_points=abs(pct-other)))


def native(code):
    return {"PatrolDevice": {"Type": 1002, "Command": 6, "Items": {"BasicStatus": {"Charge": code}}}}


class Rig:
    def __init__(self, **cfg):
        self.now = 1000
        self.native = native(0)
        self.tts = dict(state="running", topic_out=[dict(topic="/p/tts", format="audio/pcm-16k")])
        self.speaker = dict(state="running", input_topic="/p/tts", frames_written=42)
        self.spoken, self.calls = [], []
        self.active = {VOICE, RETURN}
        self.reply = {"action_id": "a1", "status": "queued"}
        self.hook = lambda name: None
        async def active():
            return frozenset(self.active)
        self.watch = Watch(replace(Settings.load(EXAMPLE), **cfg), active, self.call, self)

    def time(self):
        return self.now

    monotonic = time

    async def call(self, mid, name, args):
        self.calls.append((mid, name, args))
        self.hook(name)
        assert mid == ("perception" if name == "tts" else "m20")
        if name == "battery":
            assert args == {"action": "query"}
            return deepcopy(self.data)
        if name == "native_basic_status":
            assert not args
            return deepcopy(self.native)
        if name == "speaker":
            assert args == {"action":"info"}
            return self.speaker
        assert name == "tts"
        if args == {"action":"info"}:
            return self.tts
        assert args["action"] == "speak"
        self.spoken.append((self.now,args["text"]))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def step(self, pct=20, advance=1, **extra):
        self.now += advance
        self.data = snapshot(self.now,pct)
        self.data.update(extra)
        return asyncio.run(self.watch.tick())


def test_consecutive_minimum_not_mean_and_monotonic_rate_limit():
    r = Rig(repeat_s=10)
    assert r.step(20)["voice"] == "confirming"
    assert r.step(21)["voice"] == "recovered"
    assert r.step(20)["voice"] == "confirming"
    queued = r.step(20)
    assert queued["voice"] == "queued" and queued["playback_confirmed"] is False
    for n in [21,20,19,22,20,21,19,18,17]:
        r.step(n)
    assert len(r.spoken) == 1
    assert r.step(16)["voice"] == "queued"
    assert [t for t,_ in r.spoken] == [1004,1014]
    assert "百分之二十" in r.spoken[0][1] and "百分之十六" in r.spoken[1][1]
    assert r.step(24)["voice"] == "hysteresis"
    assert r.step(25)["voice"] == "recovered"


def test_real_zero_is_not_missing():
    r = Rig(message="低电池百分之{soc}",threshold_pct=0)
    r.step(1)
    r.step(0)
    assert r.step(0)["return_check"] == "insufficient_budget"
    assert r.spoken == [(1003,"低电池百分之零")]


@pytest.mark.parametrize("value", [True, "20", -1, 101, None, float("nan"), float("inf"), 20.2])
def test_reject_impossible_readings(value):
    d = snapshot(2,20)
    d["slots"][0]["soc_percent"] = value
    with pytest.raises(ValueError):
        battery(d)


@pytest.mark.parametrize("bad", [
    dict(state="stale"), dict(data_quality="partial"), dict(fresh=1), dict(state="no_data"),
    dict(reported_slot_count=1), dict(slot_count_issue="unsupported_slot_count"),
    dict(age_s=-1), dict(age_s=3.001), dict(age_s=float("nan")), dict(age_s=True),
    dict(received_at_unix_s=99999), dict(received_at_unix_s=3), dict(summary={}),
    dict(slots=[]), dict(slots=[{}]), dict(error="offline"), dict(isError=True),
    dict(source_stamp={"sec":0,"nanosec":0}), dict(source_stamp={"sec":-1,"nanosec":0})])
def test_invalid_frames_break_confirmation(bad):
    r = Rig()
    r.step()
    assert "blocked" in r.step(**bad)
    assert r.step()["voice"] == "confirming"
    assert not r.spoken


@pytest.mark.parametrize("change", [
    {"slot":0}, {"slot":True}, {"current_a":float("nan")}, {"state":"placeholder"},
    {"state":"missing"}, {"voltage_v":0}, {"nominal_capacity_ah":None}])
def test_empty_slot_or_bad_pair(change):
    d = snapshot(3, 0)
    d["slots"][1].update(change)
    with pytest.raises(ValueError):
        battery(d)


def test_duplicate_cache_source_replay_out_of_order_and_long_gap():
    r = Rig()
    first = {"sec":8, "nanosec":2}
    r.step(source_stamp=first)
    assert r.step(received_at_unix_s=1001,age_s=1,source_stamp=first)["sample"] == "unchanged"
    assert r.step(source_stamp=first)["blocked"] == "replayed_source"
    assert r.step(received_at_unix_s=1000.9)["blocked"] == "stale"
    assert r.step()["blocked"] == "source_stamp_lost"
    assert r.step(source_stamp={"sec":7,"nanosec":0})["blocked"] == "replayed_source"
    r = Rig()
    r.step()
    assert r.step(received_at_unix_s=r.now-.4)["blocked"] == "out_of_order"
    r.step()
    assert r.step(advance=6)["voice"] == "confirming"
    assert not r.spoken


@pytest.mark.parametrize("code", [1,2,3,4,5,6,None,-1,False,True,"0",0.0])
def test_unknown_or_nonidle_never_speaks(code):
    r = Rig()
    r.step()
    r.native = native(code)
    r.step()
    r.native = native(0)
    assert r.step()["voice"] == "confirming"
    assert not r.spoken


@pytest.mark.parametrize("field,bad", [("Command",5),("Type",1003),("ErrCode",1),
                                       ("Error",True),("Ret","1"),("Result",False)])
def test_reject_error_even_if_charge_zero(field,bad):
    d = native(0)
    d["PatrolDevice"][field] = bad
    with pytest.raises(ValueError):
        charge_code(d)


@pytest.mark.parametrize("issue", ["busy","loading","wrong","ambiguous","offline","late",
                                    "recovered","recharging","disabled","missing","stale"])
def test_audio_path_and_inflight_changes(issue):
    r = Rig()
    r.step()
    if issue == "busy":
        r.reply = {"skipped":"resource busy"}
    elif issue == "loading":
        r.tts["state"] = "loading"
    elif issue == "ambiguous":
        r.tts["topic_out"] *= 2
    elif issue == "wrong":
        r.speaker["input_topic"] = "/other"
    elif issue == "offline":
        r.speaker["state"] = "reconnecting"
    elif issue == "missing":
        r.speaker["session_open"] = False
    def change(name):
        if name == "speaker":
            if issue == "late":
                r.now += 4
            elif issue == "recovered":
                r.data = snapshot(r.now,60)
            elif issue == "recharging":
                r.native = native(2)
            elif issue == "disabled":
                r.active.clear()
            elif issue == "stale":
                r.data["state"] = "stale"
    r.hook = change
    report = r.step()
    assert report.get("voice") != "queued"
    if issue == "busy":
        assert report["voice"] == "mouth_busy"
    else:
        assert not r.spoken


def test_timeout_never_allows_immediate_duplicate_even_across_disable():
    r = Rig()
    r.reply = asyncio.TimeoutError()
    r.step()
    assert "blocked" in r.step()
    r.active.clear()
    count = len(r.calls)
    assert r.step()["voice"] == "disabled" and len(r.calls) == count
    r.active.add(VOICE)
    r.step()
    assert r.step()["voice"] == "cooldown"
    assert len(r.spoken) == 1


def test_preflight_only_never_contacts_audio_or_actuators():
    r = Rig()
    r.active = {RETURN}
    for soc, state in [(31,"above_threshold"),(30,"low_battery_read_only"),(19,"insufficient_budget")]:
        assert r.step(soc)["return_check"] == state
    assert {name for _,name,_ in r.calls} == {"battery","native_basic_status"}


def test_overlapping_cycle_and_cancel_release():
    async def race():
        r = Rig()
        entered = asyncio.Event()
        async def wait(*args):
            entered.set()
            await asyncio.Event().wait()
        r.watch.call = wait
        t = asyncio.create_task(r.watch.tick())
        await entered.wait()
        assert (await r.watch.tick())["voice"] == "busy"
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert not r.watch._busy and not r.spoken
    asyncio.run(race())


@pytest.mark.parametrize("changes", [dict(repeat_s=0),dict(repeat_s=True),dict(recovery_pct=20),
                                     dict(poll_s=float("nan")),dict(max_age_s=4),dict(driver=""),
                                     dict(message="{soc.x}"),dict(message=""),dict(message="{soc}{soc}")])
def test_settings(changes):
    with pytest.raises(ValueError):
        Rig(**changes)


def test_zh():
    assert [percent_text(n) for n in (0,1,10,11,20,99,100)] == ["零","一","十","十一","二十","九十九","一百"]


def test_second_read_replaces_both_values():
    r = Rig()
    r.step()
    def refresh(name):
        if name == "speaker":
            r.now += .1
            r.data = snapshot(r.now,19)
    r.hook = refresh
    report = r.step()
    assert report["return_check"] == "insufficient_budget"
    assert report["min_soc_pct"] == 19 and "十九" in r.spoken[0][1]


def test_future_recheck_does_not_poison_next_valid_sample():
    r = Rig()
    r.step()
    def change(name):
        if name == "speaker":
            r.data = snapshot(r.now + 500, 18)
    r.hook = change
    assert r.step()["blocked"] == "stale"
    assert r.step()["voice"] == "confirming" and not r.spoken


def test_charge_during_audio_check_supersedes_budget():
    r = Rig()
    r.step()
    def switch(name):
        if name == "speaker":
            r.native = native(2)
    r.hook = switch
    report = r.step()
    assert report["return_check"] == "reported_charging" and not r.spoken


def test_own_acp_timeout_never_clears_an_unrelated_action():
    r = Rig()
    calls = []
    async def pending(ids, timeout):
        calls.append(ids)
        return {"status":"timeout", "pending":ids}
    r.watch.settle = pending
    r.step()
    r.step()
    assert r.step(advance=300)["acp"] == "completion_unconfirmed"
    assert r.step()["voice"] == "awaiting_acp"
    assert calls == [["a1"],["a1"]] and len(r.spoken) == 1
    async def reap(ids, timeout):
        assert ids == ["a1"]
        return {"status":"completed", "results":{"a1":{
            "action_id":"a1", "status":"completed", "result":{"frames":66}}}}
    r.watch.settle = reap
    assert r.step()["acp"] == "completed" and len(r.spoken) == 2


@pytest.mark.parametrize("status,frames,expected", [
    ("completed", 66, "completed"), ("cancelled", 0, "cancelled"),
    ("cancelled", 10, "cancelled"), ("failed", 2, "failed"),
    ("completed", 0, "no_frames"), ("completed", True, "completion_unconfirmed"),
    ("completed", None, "completion_unconfirmed"), ("other", 5, "completion_unconfirmed"),
])
@pytest.mark.parametrize("timeout", [False, True])
def test_sync_wait_and_speech_outcome_are_distinct(status, frames, expected, timeout):
    r = Rig()
    r.active.clear()
    r.watch.pending = ("mine", r.now)
    async def settle(ids, **kwargs):
        assert ids == ["mine"]
        payload = {"mine":{"action_id":"mine", "status":status, "result":{"frames":frames}}}
        if timeout:
            return {"status":"timeout", "pending":[], "completed":payload}
        return {"status":"completed", "results":payload}
    r.watch.settle = settle
    assert r.step() == {"acp":expected, "voice":"disabled"}
    assert r.watch.pending is None and not r.spoken


@pytest.mark.parametrize("reply,remember", [
    ({"status":"queued", "action_id":"a1"}, True),
    ({"skipped":"resource busy"}, False), ({"error":"offline"}, False),
    ({"status":"queued"}, False), ({"state":"error", "action_id":"a1"}, False),
])
def test_echo_filter_only_learns_accepted_speech(reply, remember):
    r = Rig()
    notes = []
    r.watch.note_speech = notes.append
    r.reply = reply
    r.step()
    r.step()
    assert notes == ([r.spoken[0][1]] if remember else [])


def test_watcher_uses_separate_ordering_but_shares_the_mouth(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "isolated.db"))
    import mcp_client as mcp
    from m20_power import watch

    meta = {"resource":frozenset({"mouth"}), "completion":{"actions":["speak"], "timeout":60}}
    monkeypatch.setitem(mcp.registry, "power_test", {
        "online":True, "tools":["tts"], "tool_meta":{"mcp__power_test__tts__speak":meta}})
    aid = "test-m20-voice"
    async def dispatch(*args):
        return {"status":"queued", "action_id":aid}
    monkeypatch.setattr(mcp, "call_tool_direct", dispatch)

    async def exercise():
        owner = mcp.current_agent_context.get()
        args = {"action":"speak", "text":"test"}
        try:
            await watch.core_call("power_test", "tts", args)
            assert mcp.current_agent_context.get() == owner
            def waits(channel):
                return mcp.pendings_to_wait_for(frozenset({channel}), owner=owner, concurrent=False)
            assert aid not in waits("base")
            assert aid in waits("mouth")
            assert not mcp.is_background(aid)
            assert await watch.core_call("power_test", "tts", args) == {"skipped":"resource busy"}
            r = Rig()
            r.watch.pending, r.watch.settle = (aid, r.now), mcp.sync
            r.active.clear()
            assert mcp.mark_action_complete(aid, {
                "action_id":aid, "status":"cancelled", "result":{"frames":0}})
            assert (await r.watch.tick())["acp"] == "cancelled"
            assert aid not in waits("mouth")
        finally:
            mcp.mark_action_complete(aid, {"status":"cancelled"})
            await mcp.sync([aid], timeout=0.1)
    asyncio.run(exercise())


def test_activation_is_nonblocking_and_rechecked_before_speech(monkeypatch, tmp_path):
    import threading
    from m20_power import watch
    monkeypatch.setenv("DB_PATH", str(tmp_path / "config.db"))
    import config

    async def exercise():
        loop = asyncio.get_running_loop()
        started, release = asyncio.Event(), threading.Event()
        reads = []
        class SlowConfig:
            def get(self, key):
                reads.append((key, threading.get_ident()))
                if len(reads) == 1:
                    loop.call_soon_threadsafe(started.set)
                    assert release.wait(2), "configuration lookup blocked the event loop"
                if key == "core":
                    return {"project_running": True}
                assert key == "skills"
                return {"installed":[{"slug": VOICE, "active":len(reads) < 6}]}
        monkeypatch.setattr(config, "main", SlowConfig())
        rig = Rig()
        rig.watch.active = watch.active
        rig.data = snapshot(rig.now, 19)
        task = asyncio.create_task(rig.watch.tick())
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert not task.done()
        finally:
            release.set()
        assert (await task)["voice"] == "confirming"
        rig.now += 1
        rig.data = snapshot(rig.now, 18)
        assert (await rig.watch.tick())["voice"] == "suppressed"
        assert not rig.spoken
        assert [key for key, _ in reads] == ["core", "skills"] * 3
        assert all(tid != threading.get_ident() for _, tid in reads)
    asyncio.run(exercise())


def test_monitor_startup_opt_in_invalid_config_and_shutdown(monkeypatch, tmp_path):
    from unittest.mock import patch
    from m20_power import watch
    monkeypatch.setenv("DB_PATH", str(tmp_path / "config.db"))
    async def exercise():
        tasks, ticks = [], asyncio.Event()
        async def tick(self):
            ticks.set()
            return {"voice":"disabled"}
        monkeypatch.setattr(watch.Watch, "tick", tick)
        monkeypatch.delenv("M20_POWER_CONFIG", raising=False)
        watch.start_if_configured(tasks)
        assert not tasks
        bad = tmp_path / "invalid.json"
        bad.write_text("{}", encoding="utf-8")
        monkeypatch.setenv("M20_POWER_CONFIG", str(bad))
        # The deployed logging config may route this record straight to stderr
        # without propagating to pytest's root handler. Keep the real log call.
        with patch.object(watch.LOG, "error", wraps=watch.LOG.error) as error:
            watch.start_if_configured(tasks)
            await asyncio.wait_for(tasks.pop(), 2)
        assert not ticks.is_set()
        error.assert_called_once()
        assert "invalid configuration" in error.call_args.args[0]
        monkeypatch.setenv("M20_POWER_CONFIG", str(EXAMPLE))
        watch.start_if_configured(tasks)
        assert len(tasks) == 1 and tasks[0].get_name() == "m20-power"
        try:
            await asyncio.wait_for(ticks.wait(), 2)
        finally:
            tasks[0].cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        assert tasks[0].cancelled()
    asyncio.run(exercise())
