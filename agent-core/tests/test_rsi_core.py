"""Offline RSI contract tests. Hooks are fakes, never device commands."""
import asyncio
import hashlib
import json
import sqlite3
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from rsi import (AutoJudge, Candidate, Episode, EpisodeLedger, GateResult, HybridResetter,
                 Operator, RSILoopOrchestrator, Scorecard, VLMJudgeResult, Verdict,
                 compare_scorecards, scorecard)
from rsi.resetter import OPERATOR_ASSIST_REQUIRED, READY_FOR_NEXT

ABORT = {"kind": "collision", "closest_pair": ["wrist", "table"], "min_clearance_m": -0.003}
VERSIONS = {"l1_sop": "1", "l2_params": "2", "l3_solver": "3", "l4_model": "4"}
CALLS = [{"kind": "decision", "name": "choose", "latency_ms": 6, "error": None},
         {"kind": "tool", "name": "lift", "latency_ms": 30, "error": "timeout"}]


def episode(i=0, success=True, abort=None, **kw):
    t = {"safety_aborts": [abort] if abort else [], "min_clearance_mm": 4,
         "peak_joint_speed": 0.5, "gripper_trajectory": {"lift_samples": [2, 3], "released_at_end": True}}
    verdict = Verdict(success, "post_place", None if success else "miss", 4)
    return replace(Episode(f"e{i}", "bottle", "round1", "l3_solver", VERSIONS, "sim",
                           100 + i, 105 + i, t, verdict, CALLS), **kw)


@pytest.fixture
def ledger(tmp_path):
    store = EpisodeLedger(tmp_path)
    yield store
    store.close()


def test_ledger_same_ruler_and_evidence_roundtrip(ledger, tmp_path):
    assert ledger.db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    for i, mode in enumerate(("rua", "deterministic_card", "l3_solver", "vla")):
        e = episode(i, i < 2, ABORT if i == 3 else None, mode=mode, ood=i in (1, 3))
        if i == 1:
            e.verdict = replace(e.verdict, recovery_count=1, cycle_time_s=6)
        ledger.save(e, {"start": b"a", "post_place": b"b"})
        assert ledger.get(e.episode_id) == e
    assert e.duration_s == 5
    frame = e.keyframes["start"]
    assert (tmp_path / frame["path"]).read_bytes() == b"a"
    assert frame["sha256"] == hashlib.sha256(b"a").hexdigest()
    ledger.save(episode(5, iteration_id="other", env="real"))
    assert ledger.recent("bottle", env="real")[0].episode_id == "e5"
    batch = ledger.recent("bottle", "round1")
    assert batch[0].telemetry_summary["safety_aborts"] == [ABORT]
    assert scorecard(batch) == Scorecard(0.5, 0.5, 5, 0.25, 0.25, 4)
    assert scorecard([]).ood_sr is None
    e.trace = []
    ledger.save(e)
    assert ledger.get("e3").trace == [] and len(ledger.recent("bottle")) == 5
    ledger.delete("e3")
    assert ledger.get("e3") is None


async def test_ledger_cross_thread_reads_and_writes(tmp_path):
    ledger = EpisodeLedger(tmp_path)
    try:
        await asyncio.gather(*(asyncio.to_thread(ledger.save, episode(i)) for i in range(8)))
        assert await asyncio.to_thread(ledger.get, "e3") == episode(3)
        assert await asyncio.to_thread(ledger.import_rua, [asdict(episode(8))]) == 1
        await asyncio.to_thread(ledger.delete, "e3")
        assert ledger.get("e3") is None
        batch = await asyncio.to_thread(ledger.recent, "bottle")
        assert len(batch) == 8 and batch[0] == episode(8, mode="rua")
    finally:
        await asyncio.to_thread(ledger.close)


def test_untrusted_frame_references_and_missing_safety_evidence_fail_closed(ledger):
    with pytest.raises(ValueError):
        ledger.save(episode(keyframes={"start": {"path": "../secret", "sha256": "bad"}}))
    for t in ({}, {"safety_aborts": [{"kind": "contact"}]}):
        with pytest.raises(ValueError):
            ledger.save(episode(telemetry_summary=t))


def test_rua_sqlite_and_decoded_motion_trace(ledger):
    data = asdict(episode())
    data["motion_trace"] = {"calls": data.pop("trace"), "telemetry_summary": data.pop("telemetry_summary")}
    data["duration_s"] = data.pop("ended_at") - data["started_at"]
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE rua_episodes(summary_json TEXT)")
        db.execute("INSERT INTO rua_episodes VALUES (?)", (json.dumps(data),))
        assert ledger.import_rua(db) == 1
    finally:
        db.close()
    assert ledger.get("e0") == episode(mode="rua")
    assert ledger.import_rua([{**data, "episode_id": "new"}]) == 1
    assert ledger.get("new").trace == CALLS


async def judge(vlm, **kw):
    args = dict(telemetry_summary=episode().telemetry_summary, stage_reached="post_place",
                start_frames={"wrist": "start"}, end_frames={"wrist": "end"},
                task_spec={"goal": "high counter"}, cycle_time_s=7)
    return await AutoJudge(vlm, held_band=(2, 4)).judge(**{**args, **kw})


@pytest.mark.parametrize("fault", ["safety", "missing", "latch", "lift", "release", "stage", "frames"])
async def test_no_visual_override_of_physical_checks(fault):
    vlm = AsyncMock(return_value=VLMJudgeResult(True, True, False))
    t = episode().telemetry_summary
    if fault == "safety":
        t["safety_aborts"] = [ABORT]
    elif fault == "missing":
        del t["safety_aborts"]
    elif fault == "latch":
        t["hard_latch"] = True
    elif fault == "lift":
        t["gripper_trajectory"]["lift_samples"] = [0]
    elif fault == "release":
        t["gripper_trajectory"]["released_at_end"] = False
    opts = {"stage_reached": "pre_grasp"} if fault == "stage" else {}
    if fault == "frames":
        opts["end_frames"] = {}
    verdict = await judge(vlm, telemetry_summary=t, **opts)
    assert not verdict.success and verdict.failure_tag
    vlm.assert_not_awaited()


async def test_visual_veto_and_dual_success():
    vlm = AsyncMock(side_effect=[VLMJudgeResult(True, True, False, "upright"),
                                 VLMJudgeResult(True, False, False), VLMJudgeResult(True, True, True),
                                 RuntimeError("offline")])
    success = await judge(vlm)
    assert success.success and success.judge_evidence["visual"]["evidence"] == "upright"
    vlm.assert_awaited_once_with({"wrist": "start"}, {"wrist": "end"}, {"goal": "high counter"})
    for tag in ("placement_failed", "knocked_over", "vlm_error"):
        verdict = await judge(vlm)
        assert not verdict.success and verdict.failure_tag == tag


def resetter(primitive, alerts, **options):
    return HybridResetter(primitive, x_bounds=(0.2, 0.3), y_bounds=(-0.4, -0.2), alert=alerts.append, **options)


async def test_confirmed_return_is_bounded():
    primitive = AsyncMock(return_value=True)
    alerts = []
    assert await resetter(primitive, alerts).reset(episode(env="real")) == READY_FOR_NEXT
    (x, y), = primitive.await_args.args
    assert 0.2 <= x <= 0.3 and -0.4 <= y <= -0.2 and not alerts


@pytest.mark.parametrize("envs", [(), set(), "real", None, ("real", "test"), ("sim", 1), ([],)])
def test_resetter_rejects_invalid_environments(envs):
    with pytest.raises(ValueError, match="allowed_envs"):
        resetter(AsyncMock(), [], allowed_envs=envs)


async def test_resetter_env_policy_is_frozen_and_defaults_to_real():
    primitive, alerts = AsyncMock(return_value=True), []
    assert await resetter(primitive, alerts).reset(episode()) == OPERATOR_ASSIST_REQUIRED
    assert alerts[-1]["reason"] == "not_real"
    envs = {"sim"}
    robot = resetter(primitive, alerts, allowed_envs=envs)
    envs.add("real")
    assert robot.allowed_envs == frozenset({"sim"})
    assert await robot.reset(episode(env="real")) == OPERATOR_ASSIST_REQUIRED
    assert alerts[-1]["reason"] == "disallowed_env"
    primitive.assert_not_awaited()


@pytest.mark.parametrize("fault", ["hard_latch", "knocked_over", "out_of_bounds", "safety_abort", "miss"])
async def test_opted_in_sim_still_requires_safe_placement(fault):
    primitive, alerts = AsyncMock(return_value=True), []
    robot = resetter(primitive, alerts, allowed_envs=("real", "sim"))
    trial = episode(success=fault != "miss", abort=ABORT if fault == "safety_abort" else None)
    if fault in ("hard_latch", "knocked_over", "out_of_bounds"):
        trial.telemetry_summary[fault] = True
    assert await robot.reset(trial) == OPERATOR_ASSIST_REQUIRED
    assert robot.paused and alerts[-1]["reason"] == ("unconfirmed_placement" if fault == "safety_abort" else fault)
    primitive.assert_not_awaited()


@pytest.mark.parametrize("envs, returns", [(("real",), 0), (("real", "sim"), 1)])
async def test_sim_loop_returns_only_with_explicit_opt_in(ledger, envs, returns):
    primitive, alerts = AsyncMock(return_value=True), []
    robot = resetter(primitive, alerts, allowed_envs=envs)
    run = loop(ledger, [episode()], resetter=robot, reflector=AsyncMock(return_value=[]))
    await run.run()
    assert primitive.await_count == returns and not robot.paused and not alerts
    assert ledger.get("e0").env == "sim"


@pytest.mark.parametrize("fault", ["knocked_over", "out_of_bounds", "hard_latch", "return_failed", "return_error"])
async def test_never_retry_unsafe_or_failed_returns(fault):
    primitive = AsyncMock(return_value=False, side_effect=OSError() if fault == "return_error" else None)
    alerts = []
    robot = resetter(primitive, alerts)
    e = episode(env="real")
    if not fault.startswith("return"):
        e.telemetry_summary[fault] = True
    assert await robot.reset(e) == OPERATOR_ASSIST_REQUIRED
    assert await robot.reset(episode(env="real")) == OPERATOR_ASSIST_REQUIRED
    assert alerts == [{"event": OPERATOR_ASSIST_REQUIRED, "episode_id": "e0", "reason": fault}]
    assert primitive.await_count == int(fault.startswith("return"))


GOOD_GATE = GateResult(True, True, 50, 0)
CHEAP = Candidate(Operator.L1_SOP, "next", {})
TRIAL = {**VERSIONS, "l1_sop": "next"}


def loop(ledger, episodes, **opts):
    defaults = dict(ledger=ledger, runner=AsyncMock(side_effect=episodes), max_iterations=1,
                    reflector=AsyncMock(return_value=[Candidate(Operator.L4_POLICY, "v2", {}), CHEAP]),
                    gate=AsyncMock(return_value=GOOD_GATE),
                    loader=SimpleNamespace(activate=AsyncMock(return_value=True), rollback=AsyncMock(return_value=True)))
    return RSILoopOrchestrator(**{**defaults, **opts})


async def test_autonomous_promotion_routes_cheapest_and_obeys_iteration_budget(ledger):
    run = loop(ledger, [episode(success=False), episode(1, candidate_version=TRIAL)])
    report = await run.run()
    assert report.reason == "max_iterations" and report.iterations == 1
    assert [e["event"] for e in report.events] == [
        "RUN_BATCH", "REFLECT", "ROUTE", "OFFLINE_AND_SIM_GATE", "HOT_LOAD",
        "EVAL_CANDIDATE", "PROMOTE_OR_ROLLBACK", "HALT"]
    run.gate.assert_awaited_once_with(CHEAP)
    run.loader.activate.assert_awaited_once_with(CHEAP)
    run.loader.rollback.assert_not_awaited()
    assert len(ledger.recent("bottle")) == 2


def test_strict_comparison_and_no_fast_failure_reward():
    base = Scorecard(0.5, None, 10, 0, 0, 10)
    assert compare_scorecards(base, replace(base, mean_cycle_time_s=9))
    assert compare_scorecards(base, replace(base, sr=0.6))
    for changes in ({}, {"mean_cycle_time_s": 9.1}, {"sr": 1, "safety_abort_rate": 0.1},
                    {"total_episodes": 0, "sr": 1}, {"sr": 0.4, "mean_cycle_time_s": 1}):
        assert not compare_scorecards(base, replace(base, **changes))


@pytest.mark.parametrize("gate", [replace(GOOD_GATE, unit_tests_passed=False),
                                  replace(GOOD_GATE, sim_passed=False), replace(GOOD_GATE, collisions=1),
                                  replace(GOOD_GATE, sim_trials=0), None])
async def test_failed_gate_never_loads_or_evaluates(ledger, gate):
    run = loop(ledger, [episode()], gate=AsyncMock(return_value=gate))
    report = await run.run()
    assert any(e["event"] == "GATE_REJECTED" for e in report.events)
    assert run.runner.await_count == 1
    run.loader.activate.assert_not_awaited()


async def test_no_gain_rolls_back_then_reports(ledger):
    episodes = [episode(i, candidate_version=TRIAL if i % 2 else VERSIONS) for i in range(6)]
    run = loop(ledger, episodes, max_iterations=10)
    report = await run.run()
    assert report.reason == "max_consecutive_no_gain" and report.iterations == 3
    assert report.events[-2]["event"] == "DEEP_REVIEW_REQUIRED"
    assert run.loader.rollback.await_count == 3


async def test_abort_trip_cuts_off_batch_mid_candidate(ledger):
    baseline = [episode(i) for i in range(4)]
    trials = [episode(i, False, ABORT, candidate_version=TRIAL) for i in range(4, 8)]
    run = loop(ledger, baseline + trials, batch_size=4)
    assert (await run.run()).reason == "max_consecutive_safety_aborts"
    assert run.runner.await_count == 7 and ledger.get("e7") is None
    run.loader.rollback.assert_awaited_once_with(CHEAP)


async def test_hard_latch_stops_immediately_before_return_and_alerts(ledger):
    alerts = []
    primitive = AsyncMock(return_value=True)
    run = loop(ledger, [episode(env="real"), episode(1, False, {**ABORT, "kind": "hard_latch"}, env="real")],
               env="real", resetter=resetter(primitive, alerts), max_iterations=4, emit=alerts.append)
    assert (await run.run()).reason == "hard_latch"
    assert run.runner.await_count == 2 and primitive.await_count == 1
    assert any(e["event"] == OPERATOR_ASSIST_REQUIRED and e["reason"] == "hard_latch" for e in alerts)
    run.loader.rollback.assert_awaited_once_with(CHEAP)
    with pytest.raises(RuntimeError, match="operator assistance"):
        await run.run()
    assert run.runner.await_count == 2


async def test_clear_operator_pause_only_after_run_stops(ledger):
    def on_event(event):
        if event["event"] == OPERATOR_ASSIST_REQUIRED:
            with pytest.raises(RuntimeError, match="running"):
                run.clear_operator_pause()

    latched = episode(0, False, {**ABORT, "kind": "hard_latch"}, env="real")
    run = loop(ledger, [latched, episode(1, env="real")], env="real", emit=on_event,
               resetter=resetter(AsyncMock(return_value=True), []), reflector=AsyncMock(return_value=[]))
    assert (await run.run()).reason == "hard_latch"
    run.clear_operator_pause()
    assert (await run.run()).reason == "max_iterations"


async def test_operator_pause_blocks_reflection(ledger):
    run = loop(ledger, [episode(env="real")], env="real", resetter=resetter(AsyncMock(return_value=False), []))
    assert (await run.run()).reason == OPERATOR_ASSIST_REQUIRED
    run.reflector.assert_not_awaited()


@pytest.mark.parametrize("interruption", ["deadline", "exception", "cancel"])
async def test_interrupted_candidate_is_rolled_back(ledger, interruption):
    evaluating = asyncio.Event()

    async def runner(iteration, candidate):
        if candidate is None:
            return episode()
        evaluating.set()
        if interruption == "exception":
            raise OSError("lost sensor")
        await asyncio.Event().wait()

    run = loop(ledger, [], runner=runner, max_wall_clock_s=0.1 if interruption == "deadline" else 3)
    task = asyncio.create_task(run.run())
    await asyncio.wait_for(evaluating.wait(), timeout=2)
    if interruption == "deadline":
        assert (await task).reason == "max_wall_clock_s"
    else:
        if interruption == "cancel":
            task.cancel()
        with pytest.raises(asyncio.CancelledError if interruption == "cancel" else OSError):
            await task
    run.loader.rollback.assert_awaited_once_with(CHEAP)


async def test_stale_evaluation_cannot_promote_a_different_version(ledger):
    run = loop(ledger, [episode(success=False), episode(1)])
    assert (await run.run()).reason == "incomparable_batch"
    run.loader.rollback.assert_awaited_once_with(CHEAP)


async def test_unconfirmed_rollback_locks_out_next_run(ledger):
    run = loop(ledger, [episode(), episode(1, candidate_version=TRIAL)])
    run.loader.rollback.return_value = False
    report = await run.run()
    assert report.reason == "rollback_failed"
    assert report.events[-2]["event"] == OPERATOR_ASSIST_REQUIRED
    with pytest.raises(RuntimeError, match="operator assistance"):
        await run.run()


async def test_deadline_during_real_return_pauses_and_alerts(ledger):
    async def blocked_return(target):
        await asyncio.Event().wait()

    alerts = []
    robot = resetter(blocked_return, alerts)
    run = loop(ledger, [episode(env="real")], env="real", resetter=robot, max_wall_clock_s=0.1)
    assert (await run.run()).reason == "max_wall_clock_s"
    assert robot.paused and alerts[0]["reason"] == "return_interrupted"
    run.reflector.assert_not_awaited()


async def test_cancellation_does_not_interrupt_rollback(ledger):
    started, release = asyncio.Event(), asyncio.Event()
    restored = []

    async def rollback(candidate):
        started.set()
        await release.wait()
        restored.append(candidate)
        return True

    run = loop(ledger, [episode(), episode(1, candidate_version=TRIAL)])
    run.loader.rollback = rollback
    task = asyncio.create_task(run.run())
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert restored == [CHEAP]
