"""Offline MCP contracts. No network, ROS graph, robot or simulated motion in dry runs."""
import asyncio
import io
import json
import runpy
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from api import rsi
from rsi import EpisodeLedger, GateResult, RSILoopOrchestrator
from rsi.frontdesk_frames import Frame, _read
from rsi.frontdesk_runner import SOLVERS
from rsi.runtime import MCPError, RSIRuntime, _mcp_call
from test_frontdesk_motion import Driver

REFS = Path(__file__).resolve().parents[1] / "src/rsi/reference_solvers"
CONFIG = {"overhang_x_m": .563, "table_z_m": -.440, "upper_z_m": -.175, "overhang_bottom_z_m": -.191}
REAL = dict(mode="single", dry_run=False, confirm_operator_present=True, scene_config=CONFIG)


def jpeg(image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=97)
    return buf.getvalue()


class Desk:
    """Driver includes ACP and measured joint/gripper receipts, not just command acceptance."""
    def __init__(self, tmp_path):
        self.registry = {"act": dict(name="ActuCore", online=True, tools=["solver_runner"]),
                         "vis": dict(name="Perception", online=True, tools=["solver_runner"]),
                         "robot": dict(online=True, tools=["safety_guard", "joints", "arm_control", "gripper"])}
        self.registry["robot"]["input_schemas"] = {
            "mcp__robot__gripper": {"properties": {"hold_band_mm": {"type": "array"}}}}
        self.driver = Driver()
        self.versions = {name: ["v3", "v2"] for name in SOLVERS.values()}
        self.calls, self.scans, self.plans, self.captures = [], [], [], []
        self.picks = [[.42, .10], [.46, .18]]
        self.radius = .030
        self.occupied, self.bad_slot, self.latch_at = [], False, None
        self.serial = "DACH_TRON2A_379"
        self.home = tmp_path / "home.json"
        self.home.write_text(json.dumps(dict(accid=self.serial, target_q=self.driver.q[:14])))
        self.home_digest = sha256(self.home.read_bytes()).hexdigest()
        self.worker, self.score, self.visible, self.can_return = None, .94, True, True
        self.control = runpy.run_path(str(REFS / SOLVERS["control"] / "v3/solver.py"))["solve"]
        self.ledger = EpisodeLedger(tmp_path / "evidence")
        self.runtime = RSIRuntime(self.ledger, tmp_path / "solvers", registry=self.registry,
                                  frame_provider=self.capture, mcp_call=self.call)

    def capture(self, label):
        self.captures.append(label)
        return Frame(jpeg(Image.new("RGB", (24, 16), (len(self.captures), 32, 50))), calibration={"fx": 1})

    async def call(self, mid, tool, args):
        action = args.get("action")
        self.calls.append((mid, tool, action))
        if mid == "robot":
            run = self.runtime._frontdesk
            if run and run.episode:
                self.driver.stage = run.stage
                self.driver.telemetry = run.telemetry
                if self.latch_at == run.stage:
                    self.driver.status.update(recovery="hard_latch", manual_unload_required=True)
            reply = await self.driver.call(tool, **args)
            if tool == "joints":
                reply["sample"]["accid"] = self.serial
            if tool == "arm_control" and action == "info":
                reply["home"] = dict(configured=True, pose_sha256=self.home_digest)
            return reply
        assert tool == "solver_runner" and mid in ("vis", "act")
        name = args["solver_name"]
        assert name == SOLVERS["perception" if mid == "vis" else "control"]
        active, prev = self.versions[name]
        if action == "info":
            return dict(solver_name=name, state="idle", active=active, previous=prev, busy=False)
        out = dict(solver_name=name, state="ok", version=args.get("version", active))
        if action == "activate":
            self.versions[name] = [out["version"], active]
        elif action == "rollback":
            self.versions[name], out["version"] = [prev, active], prev
        elif action == "run":
            data = args["inputs"]
            if mid == "vis":
                assert Path(args["frame"]["path"]).read_bytes().startswith(b"\xff\xd8")
                self.scans.append(data)
                data = dict(data, calibration=args["calibration"], frame=args["frame"])
            else:
                self.plans.append(data)
            if self.worker:
                out.update(self.worker[mid].execute("run", name, inputs=data))
            else:
                out["result"] = self.locate(data) if mid == "vis" else self.control(data)
        else:
            assert action == "validate"
        return out

    def locate(self, data):
        if data.get("mode") == "verify":
            return dict(target_pose=data["verify_pose"], status="verified", upright=self.visible,
                        return_free=self.can_return, confidence=.95)
        if not self.picks:
            return dict(status="no_target", candidates=[], target_pose=None, confidence=0)
        xy = self.picks.pop(0)
        reserved = data["reserved_slots_xy_m"]
        slot = next((p for p in data["slots_xy_m"] if p not in reserved + self.occupied), None)
        if self.bad_slot:
            slot = data["slots_xy_m"][0]
        return dict(reachable=True, clearance_ok=True, isolated=True, table_z_m=data["table_z_m"],
                    occupied_slots=self.occupied, unknown_slots=[], confidence=self.score,
                    target_pose=[*xy, data["table_z_m"]+.09], place_pose=[*slot, data["upper_z_m"]+.09],
                    bottle_height_m=.18, bottle_radius_m=self.radius)

    async def run(self, **kwargs):
        reply = await self.runtime.start_loop(**kwargs)
        run = self.runtime._frontdesk
        assert reply["running"] and reply["active_run"]["episodes_completed"] == 0
        await asyncio.wait_for(run.task, 30)
        assert not (await self.runtime.status())["running"]
        return run


@pytest.fixture
def desk(tmp_path, monkeypatch):
    d = Desk(tmp_path)
    monkeypatch.setenv("RSI_FRONTDESK_HOME_FILE", str(d.home))
    yield d
    d.ledger.close()


@pytest.mark.parametrize("side", ["left", "right"])
async def test_only_pure_gripper_info_uses_lifecycle_read(monkeypatch, side):
    client = ModuleType("mcp_client")
    client.ToolCallError = RuntimeError
    client.call_tool_direct = AsyncMock(return_value={"read_only": True, "motion_sent": False})
    client.call_tool = AsyncMock(return_value='{}')
    monkeypatch.setitem(sys.modules, "mcp_client", client)
    info = dict(action="info", side=side)
    assert (await _mcp_call("robot", "gripper", info))["read_only"]
    client.call_tool_direct.assert_awaited_once_with("robot", "gripper", info)
    for command in [dict(side=side, opening_mm=28., hold_band_mm=[32., 64.], speed=20, force=20),
                    dict(info, opening_mm=76.), dict(info, side="both")]:
        await _mcp_call("robot", "gripper", command)
        client.call_tool.assert_awaited_with("mcp__robot__gripper", command)
    move = dict(action="move", joint=[0.]*14, time=2.)
    client.registry = {"robot": {"split_map": {"mcp__robot__arm_control__move": {"action": "move"}}}}
    await _mcp_call("robot", "arm_control", move)
    client.call_tool.assert_awaited_with("mcp__robot__arm_control__move", move)
    assert client.call_tool_direct.await_count == 1
    client.call_tool_direct.return_value = {"motion_sent": True}
    with pytest.raises(MCPError):
        await _mcp_call("robot", "gripper", info)


async def test_legacy_gripper_rejected_before_moving_to_pick(desk):
    desk.registry["robot"].pop("input_schemas")
    with pytest.raises(RuntimeError, match="hold_band_mm"):
        await desk.runtime.start_loop(**REAL)
    assert not desk.driver.motors and not desk.captures


async def test_dry_run_real_isolated_sensor_to_ik_no_mutations(desk, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REFS.parents[3]))
    from perception.utils.solver_runtime import SolverRuntime

    # Independent optical pinhole fixture; run both full v3 workers, not canned poses.
    locator = REFS / SOLVERS["perception"] / "v3"
    module = ModuleType("solver")
    module.solve = runpy.run_path(str(locator / "solver.py"))["solve"]
    monkeypatch.setitem(sys.modules, "solver", module)
    fixtures = runpy.run_path(str(locator / "test_solver.py"))
    data = fixtures["render"](tmp_path, fixtures["SMALL"])
    frame = Frame(jpeg(Image.open(data["frame"]["path"])), Path(data["frame"]["depth_path"]).read_bytes(),
                  data["calibration"])
    desk.runtime.frame_provider = lambda label: frame
    desk.worker = {}
    for kind, name in SOLVERS.items():
        root = tmp_path / "solvers" / kind
        shutil.copytree(REFS / name / "v3", root / name / "v3")
        worker = SolverRuntime(root, kind)
        worker.execute("activate", name, "v3")
        desk.worker["vis" if kind == "perception" else "act"] = worker
    desk.driver.status["calibration_verified"] = False
    run = await desk.run(mode="single", confirm_operator_present=False)
    e = desk.ledger.get(run.episode.episode_id)
    assert run.last_error is None and e.telemetry_summary["preflight_passed"]
    assert e.telemetry_summary["detection"]["method"] == "rgbd_cylinder"
    assert not e.verdict.success and e.verdict.failure_tag == "dry_run" and e.env == "real"
    assert list(e.keyframes) == ["pre_grasp"] and desk.ledger.keyframe(e, "pre_grasp") == frame.jpeg
    assert len(desk.driver.checks) == 9 + 12 and not desk.driver.motors
    assert sum(len(check["q_waypoints"]) > 2 for check in desk.driver.checks) == 9
    assert all(a in {"status", "info", "run", "check_safety"} for _, _, a in desk.calls)
    assert not list(tmp_path.glob("rsi-frame-*"))


async def test_deliver_all_rescans_reserves_and_stops_at_empty(desk):
    desk.occupied = [[.63, .20]]
    run = await desk.run(**dict(REAL, mode="deliver_all", max_episodes=6))
    assert run.stage == "no_target" and len(desk.plans) == 2
    assert [p["place_pose"][:2] for p in desk.plans] == [[.64, .105], [.64, .01]]
    assert all(p["overhang_x_m"] == .563 and p["upper_z_m"] == -.175 for p in desk.plans)
    empty, second, first = desk.ledger.recent()
    assert empty.verdict.failure_tag == "no_target" and empty.telemetry_summary["mutated"] is False
    for e in (first, second):
        assert e.verdict.success and not e.aborted and e.trace
        assert set(e.keyframes) == {"pre_grasp", "grasp", "hover_marble", "post_place"}
        assert e.verdict.judge_evidence["visual"]["on_target"]
        assert e.verdict.judge_evidence["held_band"] == pytest.approx([.026, .064])
        assert e.telemetry_summary["gripper_trajectory"]["lift_samples"] == [.048]*5
    assert desk.driver.status["holding"] is None and desk.driver.gap == 76
    assert sum(tool == "arm_control" for _, tool, _ in desk.driver.motors) == 24


def fallen(x=.684, **changes):
    detection = dict(pose_type="fallen", needs_extract=x > .430, bottle_yaw_rad=1.80,
                     bottle_radius_m=.031, bottle_height_m=.178, target_pose=[x, .081, -.440+.031],
                     table_z_m=-.440, place_pose=[.63, .20, -.175+.089], confidence=.96,
                     occupied_slots=[], unknown_slots=[], reachable=True, isolated=True, clearance_ok=True)
    return {**detection, **changes}


def recovery(desk, *detections):
    # Match the bent-arm Home in the top-down IK tests; zero Home can exceed 64 rows.
    desk.driver.q = [.12, .25, 0., -2.35, 0., -.45, 0.] + desk.driver.q[7:]
    desk.home.write_text(json.dumps(dict(accid=desk.serial, target_q=desk.driver.q[:14])))
    desk.home_digest = sha256(desk.home.read_bytes()).hexdigest()
    desk.versions = {SOLVERS["perception"]: ["v5", "v4"], SOLVERS["control"]: ["v7", "v6"]}
    desk.control = runpy.run_path(str(REFS / SOLVERS["control"] / "v7/solver.py"))["solve"]
    observe, verify = iter(detections), desk.locate
    desk.locate = lambda data: verify(data) if data.get("mode") == "verify" else next(observe)


async def test_tidy_verifies_and_reserves_adjacent_right_slots(desk):
    row = [[.58, y] for y in (.20, .12, .04, -.04, -.12, -.20)]

    def upright(x, y, slot):
        return dict(arm="right", place_surface="low", reachable=True, isolated=True, clearance_ok=True,
                    target_pose=[x, y, -.352], place_pose=[*slot, -.352], table_z_m=-.44,
                    bottle_height_m=.176, bottle_radius_m=.031, confidence=.96,
                    occupied_slots=[], unknown_slots=[])

    desk.driver.arm = "right"
    desk.driver.q = [0.]*7 + [.12, -.25, 0., -2.35, 0., -.45, 0.] + desk.driver.q[-2:]
    recovery(desk, upright(.6565, -.0879, row[3]), upright(.45, -.10, row[4]), {"status": "no_target"})
    desk.versions = {SOLVERS["perception"]: ["v15", "v14"], SOLVERS["control"]: ["v19", "v18"]}
    desk.control = runpy.run_path(str(REFS / SOLVERS["control"] / "v19/solver.py"))["solve"]
    run = await desk.run(**dict(REAL, mode="tidy_under_desk", max_episodes=4))
    assert run.stage == "no_target" and run.reserved == row[3:5]
    assert all(s["slots_xy_m"] == row and s["place_surface"] == "low" for s in desk.scans)
    assert [s["verify_pose"] for s in desk.scans if s.get("mode") == "verify"] == [
        [*slot, -.352] for slot in row[3:5]]
    assert all(p["arm"] == "right" and p["place_surface"] == "low" for p in desk.plans)
    assert not await run.return_bottle((.45, -.10))


@pytest.mark.parametrize("fault", ["arm", "held_arm", "place_surface", "mode"])
async def test_plan_cannot_switch_arm_or_surface(desk, fault):
    solve = desk.control

    def tamper(data):
        plan = solve(data)
        if fault == "held_arm":
            plan["held_object"]["arm"] = "right"
        else:
            plan[fault] = "right" if fault == "arm" else "low"
        return plan

    desk.control = tamper
    run = await desk.run(**REAL)
    assert run.stage == "execution_error" and not desk.driver.motors
    assert "arm" not in desk.plans[0] and "place_surface" not in desk.plans[0]

async def test_legacy_short_lift_cannot_cross_low_clutter(desk):
    locate = desk.locate
    desk.locate = lambda data: dict(locate(data), needs_raised_pull=True)
    run = await desk.run(**REAL)
    assert run.stage == "execution_error" and not desk.driver.motors



async def test_recover_after_two_pulls_replans_from_last_scan_and_reserves_final_slot(desk):
    first, second = fallen(), fallen(.50)
    clear = fallen(.405, bottle_yaw_rad=.53, occupied_slots=[[.63, .20]], place_pose=[.64, .105, -.175+.089])
    recovery(desk, first, second, clear)
    run = await desk.run(**dict(REAL, mode="deliver_all", max_episodes=1))
    assert run.episode.verdict.success and not run.operator_required
    assert run.reserved == [[.64, .105]]
    assert [p["target_pose"] for p in desk.plans] == [d["target_pose"] for d in (first, second, clear)]
    assert desk.plans[-1]["bottle_yaw_rad"] == .53 and desk.plans[-1]["pose_type"] == "fallen"
    assert desk.scans[-1]["mode"] == "verify" and desk.scans[-1]["verify_pose"] == clear["place_pose"]
    saved = desk.ledger.get(run.episode.episode_id)
    assert saved.telemetry_summary["detection"] == first
    assert saved.telemetry_summary["post_extract_detections"] == [second, clear]
    assert {"extract", "post_extract", "extract_2", "post_extract_2", "post_place"} <= saved.keyframes.keys()
    jaw = [(s, a["opening_mm"]) for s, tool, a in desk.driver.motors if tool == "gripper"]
    assert jaw == [("extract_entry", 15), ("home", 76)] * 2 + [("grasp", 24), ("release", 76)]
    assert not await run.return_bottle(tuple(clear["target_pose"][:2]))
    assert len(desk.plans) == 3  # no horizontal reverse primitive


async def test_extract_dry_run_never_mutates_or_assumes_a_post_pull_pose(desk):
    recovery(desk, fallen())
    run = await desk.run(**dict(REAL, dry_run=True, confirm_operator_present=False))
    assert run.stage == "dry_run" and run.telemetry["preflight_passed"]
    assert not run.telemetry["mutated"] and not desk.driver.motors
    assert desk.captures == ["pre_grasp"] and len(desk.plans) == 1
    assert len(desk.driver.checks) == 16  # Six dense paths and ten MoveJ chords.
    assert all(set(c) == {"action", "q_waypoints"} for c in desk.driver.checks)


@pytest.mark.parametrize("hook_y", [.064, None, False, "0.064", -.021, .241])
async def test_adaptive_hook_y_validated_before_planning(desk, hook_y):
    recovery(desk, fallen(.5515, target_pose=[.5515, -.0057, -.409],
                          bottle_yaw_rad=1.30725161, hook_y_m=hook_y))
    desk.versions = {SOLVERS["perception"]: ["v14", "v13"], SOLVERS["control"]: ["v18", "v16"]}
    desk.control = runpy.run_path(str(REFS / SOLVERS["control"] / "v18/solver.py"))["solve"]
    run = await desk.run(**dict(REAL, dry_run=True, confirm_operator_present=False))
    assert not desk.driver.motors
    if hook_y is None or hook_y == .064:
        assert run.stage == "dry_run" and run.telemetry["preflight_passed"]
        plan, = desk.plans
        assert plan.get("hook_y_m") == hook_y and ("hook_y_m" in plan) == (hook_y is not None)
    else:
        assert run.stage == "localization_error" and not desk.plans
    # Non-finite numbers cannot round-trip through the JSON episode ledger.
    for invalid in (float("inf"), float("nan")):
        assert run._select_target(fallen(hook_y_m=invalid)).failure_tag == "localization_error"


async def test_v9_v14_dry_run_accepts_direct_recovery_beyond_old_cutoff(desk):
    recovery(desk, fallen(.4465, needs_extract=False, bottle_yaw_rad=2.6006))
    desk.versions = {SOLVERS["perception"]: ["v9", "v8"], SOLVERS["control"]: ["v14", "v13"]}
    desk.control = runpy.run_path(str(REFS / SOLVERS["control"] / "v14/solver.py"))["solve"]
    run = await desk.run(**dict(REAL, dry_run=True, confirm_operator_present=False))
    assert run.stage == "dry_run" and run.telemetry["preflight_passed"]
    assert len(desk.plans) == 1 and desk.plans[0]["target_pose"][0] == .4465
    assert not desk.driver.motors and not run.telemetry["mutated"]


async def test_direct_recovery_rejects_an_extraction_plan(desk):
    recovery(desk, fallen(.4465, needs_extract=False))  # v7 still plans extraction here.
    run = await desk.run(**dict(REAL, dry_run=True, confirm_operator_present=False))
    assert run.stage == "execution_error" and len(desk.plans) == 1
    assert not desk.driver.checks and not desk.driver.motors


async def test_two_extract_limit_blocks_a_third_pull(desk):
    recovery(desk, fallen(), fallen(.6), fallen(.45))
    run = await desk.run(**REAL)
    assert run.stage == "extract_incomplete" and run.operator_required
    assert len(desk.plans) == 2 and len(desk.scans) == 3
    assert sum(stage == "extract_engage" for stage, _, _ in desk.driver.motors) == 4
    assert desk.driver.motors[-1][0] == "home" and not desk.driver.status["holding"]
    assert (await desk.runtime.status())["operator_paused"]


@pytest.mark.parametrize("bad,tag", [
    ({"status": "no_target"}, "no_target"), ({"status": "blocked"}, "blocked"),
    ({"confidence": .4}, "low_confidence"), ({"reachable": False}, "localization_error"),
    ({"isolated": False}, "localization_error"), ({"clearance_ok": False}, "localization_error"),
    ({"table_z_m": -.4}, "localization_error"), ({"unknown_slots": [[.63, .20]]}, "no_slot"),
    ({"occupied_slots": [[.63, .20]]}, "no_slot"), ({"needs_extract": 1}, "localization_error"),
    ({"needs_extract": 0}, "localization_error"), ({"needs_extract": None}, "localization_error"),
    ({"bottle_yaw_rad": None}, "localization_error"),
    ({"arm": "auto"}, "localization_error"), ({"arm": "right", "hook_y_m": .064}, "localization_error"),
])
async def test_post_extract_scan_is_not_permission_to_grasp(desk, bad, tag):
    recovery(desk, fallen(), fallen(.405, **bad))
    run = await desk.run(**REAL)
    assert run.stage == tag and run.operator_required
    assert len(desk.plans) == 1 and desk.captures == ["pre_grasp", "extract", "post_extract"]
    assert desk.driver.motors[-1][0] == "home"


@pytest.mark.parametrize("fault", ["changed", "wrong_mode", "wrong_pose", "wrong_yaw", "latch"])
async def test_invalid_extract_plan_or_latch_does_not_roll(desk, fault):
    recovery(desk, fallen())
    if fault == "latch":
        desk.latch_at = "extract_engage"
    else:
        solve = desk.control

        def tamper(data):
            plan = solve(data)
            if fault == "changed":
                plan["target_pose"][1] += .01
            elif fault == "wrong_pose":
                plan["pose_type"] = "upright"
            elif fault == "wrong_yaw":
                plan["bottle_yaw_rad"] += .5
            else:
                plan["mode"] = "transfer"
            return plan

        desk.control = tamper
    run = await desk.run(**REAL)
    if fault == "latch":
        assert run.episode.latched and run.operator_required
        assert desk.driver.motors[-1][0] == "extract_reach"
    else:
        assert not desk.driver.motors and run.stage == "execution_error"
    assert len(desk.scans) == 1


@pytest.mark.parametrize("chord", [False, True], ids=["dense", "movej"])
async def test_guard_veto_before_standup_never_opens_or_moves_jaw(desk, chord):
    recovery(desk, fallen(.410))

    async def veto(mid, tool, args):
        if tool == "safety_guard" and args.get("action") == "check_safety":
            path = args["q_waypoints"]
            if (len(path) == 2) == chord and path[0] == desk.driver.q:
                return dict(safe=False, kind="external_collision", min_clearance_m=-.00126,
                            closest_pair=["finger_L_a_tip", "table_skirt"])
        return await desk.call(mid, tool, args)

    desk.runtime.loader.call = veto
    run = await desk.run(**REAL)
    assert run.stage == "safety_abort" and not desk.driver.motors
    assert run.telemetry["safety_aborts"][0]["closest_pair"] == ["finger_L_a_tip", "table_skirt"]
    assert not run.telemetry["mutated"]


async def test_extract_rescan_can_handoff_to_upright_solver(desk):
    upright = desk.locate(dict(CONFIG, reserved_slots_xy_m=[], slots_xy_m=[[.63, .20]]))
    recovery(desk, fallen(), dict(upright, pose_type="upright"))
    run = await desk.run(**REAL)
    assert run.episode.verdict.success and desk.plans[1]["pose_type"] == "upright"
    assert "bottle_yaw_rad" not in desk.plans[1]


async def test_isolated_recovery_from_head_depth_to_post_place_judgment(desk, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REFS.parents[3]))
    from perception.utils.solver_runtime import SolverRuntime

    recovery(desk)
    locator = REFS / SOLVERS["perception"] / "v5"
    monkeypatch.setitem(sys.modules, "solver", ModuleType("solver"))
    fixtures = runpy.run_path(str(locator / "test_solver.py"))

    def frame(data):
        return Frame(jpeg(Image.open(data["frame"]["path"])), Path(data["frame"]["depth_path"]).read_bytes(),
                     data["calibration"])

    under = frame(fixtures["lying_scene"](tmp_path, .50))
    clear = frame(fixtures["lying_scene"](tmp_path, .41))
    placed = frame(fixtures["render"](tmp_path, (.64, .105, -.175, .178, .031, fixtures["RED"])))
    desk.runtime.frame_provider = lambda label: {"post_place": placed, "post_extract": clear}.get(label, under)
    desk.worker = {}
    for kind, name in SOLVERS.items():
        root, version = tmp_path / "solvers" / kind, desk.versions[name][0]
        shutil.copytree(REFS / name / version, root / name / version)
        worker = SolverRuntime(root, kind)
        worker.execute("activate", name, version)
        desk.worker["vis" if kind == "perception" else "act"] = worker
    run = await desk.run(**dict(REAL, scene_config=dict(CONFIG, slots_xy_m=[[.64, .105]])))
    assert run.episode.verdict.success, (run.last_error, run.stage)
    assert run.telemetry["detection"]["needs_extract"]
    assert run.telemetry["post_extract_detections"][0]["needs_extract"] is False
    assert run.telemetry["post_place"]["upright"] and not run.operator_required
    assert len(desk.plans) == 2 and len(desk.scans) == 3


@pytest.mark.parametrize("version,h,ok", [("v19", .176, True), ("v19", .180, False), ("v20", .180, True)])
async def test_right_soft_pet_raised_pull_and_judge(desk, version, h, ok):
    desk.driver.arm, desk.driver.held_gap = "right", 34.362  # raw 38 on sh-tron2
    desk.driver.q = desk.driver.q[:7] + [.12, -.25, 0., -2.35, 0., -.45, 0.] + desk.driver.q[14:]
    recovery(desk, dict(arm="right", needs_raised_pull=True, reachable=True, isolated=True,
                        clearance_ok=True, confidence=.96, occupied_slots=[], unknown_slots=[],
                        target_pose=[.6565, -.0879, -.44+h/2], place_pose=[.63, -.08, -.163+h/2],
                        table_z_m=-.44, bottle_height_m=h, bottle_radius_m=.031321433258480746))
    desk.versions = {SOLVERS["perception"]: ["v16", "v15"], SOLVERS["control"]: [version, "v18"]}
    desk.control = runpy.run_path(str(REFS / SOLVERS["control"] / version / "solver.py"))["solve"]
    scene = dict(CONFIG, upper_z_m=-.163, overhang_bottom_z_m=-.185)
    run = await desk.run(**dict(REAL, scene_config=scene))
    if not ok:
        assert run.stage == "execution_error" and not desk.driver.motors
        return
    assert run.episode.verdict.success
    assert run.episode.verdict.judge_evidence["held_band"] == pytest.approx([.0286, .0666])
    close, = [a for stage, tool, a in desk.driver.motors if (stage, tool) == ("grasp", "gripper")]
    assert (close["side"], close["opening_mm"], close["hold_band_mm"]) == ("right", 24.6, [28.6, 66.6])
    assert run.telemetry["gripper_trajectory"]["held_gap_mm"] == 34.362


async def test_soft_pet_raw_42_passes_motion_and_judge(desk):
    desk.radius = .031
    desk.driver.held_gap = 37.979  # raw 42 on sh-tron2
    episode = (await desk.run(**REAL)).episode
    assert episode.verdict.success
    assert episode.verdict.judge_evidence["held_band"] == pytest.approx([.028, .066])
    assert episode.telemetry_summary["gripper_trajectory"]["held_gap_mm"] == 37.979


@pytest.mark.parametrize("gap", [24., 24.6, 27.9])
async def test_pet_miss_stops_before_lifting(desk, gap):
    desk.radius = .031
    desk.driver.held_gap = gap
    run = await desk.run(**REAL)
    assert not run.episode.verdict.success and run.operator_required
    stage, tool, close = desk.driver.motors[-1]
    assert (stage, tool) == ("grasp", "gripper")
    assert close["opening_mm"] == 24 and close["hold_band_mm"] == [28, 66]
    assert desk.driver.status["holding"] is None
    assert not run.telemetry["gripper_trajectory"]["lift_samples"]


async def test_refuses_occupied_or_unconfirmed_visual(desk):
    desk.bad_slot, desk.occupied = True, [[.63, .20]]
    assert (await desk.run(**REAL)).stage == "no_slot"
    assert not desk.driver.motors
    desk.bad_slot, desk.visible = False, False
    assert (await desk.run(**REAL)).episode.verdict.failure_tag == "placement_failed"
    assert (await desk.runtime.status())["operator_paused"]


async def test_wrong_home_and_payload_fail_before_mutation(desk):
    desk.home.write_text("{}")
    assert (await desk.run(**REAL)).stage == "execution_error"
    assert not desk.driver.motors and not desk.plans
    desk.home.write_text(json.dumps(dict(accid=desk.serial, target_q=desk.driver.q[:14])))
    original = desk.control

    def smaller(inputs):
        result = original(inputs)
        result["held_object"]["radius"] = .026
        result["contactable_object"]["half_extents_or_radius_height"][0] = .026
        return result

    desk.control = smaller
    assert (await desk.run(**REAL)).stage == "execution_error"
    assert not desk.driver.motors and len(desk.plans) == 1


async def test_wrong_robot_and_latch_mid_transfer(desk):
    desk.serial = "DACH_UNEXPECTED"
    assert not (await desk.run(**REAL)).episode.verdict.success and not desk.driver.motors
    desk.serial, desk.latch_at = "DACH_TRON2A_379", "pull_out_clear"
    run = await desk.run(**dict(REAL, mode="deliver_all", max_episodes=3))
    assert run.episode.latched and run.completed == 1
    assert desk.driver.status["holding"]["shape"] == "cylinder"
    assert desk.driver.motors[-1][0] == "lift_under_overhang"
    assert (await desk.runtime.status())["operator_paused"]
    assert not any(a == "clear_latch" for _, _, a in desk.calls)


EVOLVE = dict(REAL, mode="rsi_evolve", max_episodes=2)
GOOD = GateResult(True, True, 4, 0)


@pytest.mark.parametrize("gate_pass", [False, True])
async def test_native_evolution_stage_gate_reset_and_regression_rollback(desk, gate_pass):
    async def propose(diagnosis):
        assert diagnosis["sr"] == 1
        desk.score = .45  # a worse staged locator, evaluated only after both gates
        return {"candidates": [dict(operator="L3_SOLVER", version="v4",
                                    changes=dict(kind="perception", solver_name=SOLVERS["perception"]))]}

    desk.runtime.proposer = propose
    desk.runtime.sim_gate = AsyncMock(return_value=GOOD if gate_pass else GateResult(True, True, 4, 1))
    run = await desk.run(**dict(EVOLVE, scene_config={"max_iterations": 1}))
    assert isinstance(run.loop, RSILoopOrchestrator) and run.loop.resetter
    events = [e["event"] for e in run.events]
    assert "REFLECT" in events and "OFFLINE_AND_SIM_GATE" in events
    assert desk.versions[SOLVERS["perception"]][0] == "v3"
    assert desk.ledger.recent()[-1].telemetry_summary["return"]["verified"]
    assert "return_grasp" in desk.ledger.recent()[-1].keyframes
    arm = [(stage, a["joint"]) for stage, tool, a in desk.driver.motors if tool == "arm_control"]
    assert len(arm) == 24
    for moves, data, direction in [(arm[:12], desk.plans[0], "plan"), (arm[12:], desk.plans[1], "reverse")]:
        steps = desk.control(data)[direction]
        expected = [(step["action"], q[:14]) for step in steps if "q_waypoints" in step
                    for q in step.get("via_waypoints", step["q_waypoints"][-1:])]
        assert moves == expected
    admin = [a for _, _, a in desk.calls if a in ("validate", "activate", "rollback")]
    if gate_pass:
        assert admin == ["validate", "validate", "activate", "rollback"]
        assert "ROLLED_BACK" in events and run.completed == 2
        assert run.episode.verdict.failure_tag == "low_confidence"
        assert not run.episode.telemetry_summary["mutated"]
    else:
        assert admin == ["validate"] and "GATE_REJECTED" in events and run.completed == 1


async def test_stop_during_closure_syncs_payload_without_another_motor_call(desk):
    async def stop_after_close(mid, tool, args):
        result = await desk.call(mid, tool, args)
        if tool == "gripper" and args.get("hold_band_mm") == [26, 64]:
            desk.runtime._frontdesk.stop_requested = True
        return result

    desk.runtime.loader.call = stop_after_close
    run = await desk.run(**REAL)
    assert run.stage == "stopped" and run.operator_required
    assert desk.driver.status["holding"]["shape"] == "cylinder"
    assert desk.driver.motors[-1][1] == "gripper" and desk.driver.gap == 48


async def test_candidate_aborted_by_stop_restores_pointer(desk):
    async def stop_on_activation(mid, tool, args):
        response = await desk.call(mid, tool, args)
        if args.get("action") == "activate":
            desk.runtime._frontdesk.stop_requested = True
        return response

    desk.runtime.loader.call = stop_on_activation
    desk.runtime.sim_gate = AsyncMock(return_value=GOOD)
    desk.runtime.proposer = AsyncMock(return_value={"candidates": [dict(operator="L3_SOLVER", version="v4",
        changes=dict(kind="control", solver_name=SOLVERS["control"]))]})
    run = await desk.run(**EVOLVE)
    assert run.stage == "stopped" and run.completed == 1
    assert desk.versions[SOLVERS["control"]][0] == "v3"
    assert any(event["event"] == "ROLLED_BACK" for event in run.events)


async def test_l2_promotion_never_tunes_guard_or_motion(desk):
    desk.score = .625
    desk.runtime.sim_gate = AsyncMock(return_value=GOOD)
    run = await desk.run(**EVOLVE)
    e, failed = desk.ledger.recent()
    assert failed.verdict.failure_tag == "low_confidence" and not failed.aborted
    assert failed.telemetry_summary["diagnosis"]["failures"]["low_confidence"]["count"] == 1
    assert e.verdict.success and e.telemetry_summary["return"]["verified"]
    assert desk.runtime.frontdesk_params == ("confidence60", .60)
    assert any(ev.get("promote") is True for ev in run.events)
    assert not any(action == "activate" for _, _, action in desk.calls)


async def test_no_evidence_no_promotion_and_no_reverse_on_obstructed_source(desk):
    desk.score = .625
    run = await desk.run(**dict(EVOLVE, scene_config={"max_iterations": 1}))
    assert any(ev["event"] == "GATE_REJECTED" for ev in run.events)
    assert desk.runtime.frontdesk_params[1] == .65 and not desk.driver.motors
    desk.score, desk.can_return = .94, False
    halted = await desk.run(**EVOLVE)
    assert halted.loop.paused and halted.completed == 1 and len(desk.plans) == 1
    assert (await desk.runtime.status())["operator_paused"]


async def test_budget_stop_and_dry_evolution_cannot_modify_live_pointers(desk):
    desk.runtime.sim_gate = AsyncMock(return_value=GOOD)
    result = await desk.run(**dict(EVOLVE, dry_run=True, max_episodes=5))
    assert result.completed == 1 and not desk.driver.motors
    assert not any(a in ("activate", "validate", "rollback", "set_holding") for _, _, a in desk.calls)
    desk.runtime.sim_gate.assert_not_awaited()


async def test_driver_lost_after_sensing_keeps_original_binding_and_records_failure(desk):
    def change(label):
        entry = desk.registry.pop("robot")
        desk.registry["substitute"] = entry
        return desk.capture(label)
    desk.runtime.frame_provider = change
    run = await desk.run(**REAL)
    assert run.episode.verdict.failure_tag == "execution_error" and not desk.driver.motors
    assert run.last_error and desk.ledger.recent()[0].keyframes
    with pytest.raises(RuntimeError):
        await desk.runtime.start_loop(**REAL)


@pytest.fixture
def api(desk, monkeypatch):
    import auth

    monkeypatch.setattr(auth, "_auth_enabled", True)
    monkeypatch.setattr(rsi, "get_runtime", lambda: desk.runtime)
    app = FastAPI()
    app.include_router(rsi.router, prefix="/api")
    with TestClient(app) as client:
        yield client


URL = "/api/rsi/loop/"


def test_api_uses_core_auth_and_requires_auth_for_real(desk, monkeypatch):
    import auth

    monkeypatch.setenv("DB_PATH", str(desk.ledger.root / "core.db"))
    monkeypatch.setattr(rsi, "get_runtime", lambda: desk.runtime)
    app = FastAPI()
    app.middleware("http")(auth.auth_middleware)
    app.include_router(rsi.router, prefix="/api")
    monkeypatch.setattr(auth, "_auth_enabled", True)
    monkeypatch.setattr(auth, "_token", "frontdesk-test")
    with TestClient(app) as client:
        assert client.post(URL+"start", json=REAL).status_code == 401
        assert client.post(URL+"stop").status_code == 401
        client.headers["Authorization"] = "Bearer frontdesk-test"
        assert client.post(URL+"stop").status_code == 200
        monkeypatch.setattr(auth, "_auth_enabled", False)
        assert client.post(URL+"start", json=REAL).status_code == 409
    assert not desk.driver.motors


def test_api_fail_closed_and_strict_input(api, desk):
    assert api.get("/api/rsi/status").json()["active_run"] is None
    assert not desk.driver.motors and not desk.captures
    for patch in ({"confirm_operator_present": False}, {"confirm_operator_present": "true"},
                  {"dry_run": 0}, {"max_episodes": True}, {"max_episodes": 21}, {"max_episodes": 0},
                  {"mode": "always"}, {"scene_config": {"calibration_verified": True}},
                  {"scene_config": {"env": "sim"}}, {"scene_config": {"upper_z_m": -.6}}):
        assert api.post(URL+"start", json={**REAL, **patch}).status_code == 422
    assert api.post(URL+"start", json={"mode": "single"}).status_code == 422
    desk.registry["robot"]["online"] = False
    assert api.post(URL+"start", json=REAL).status_code == 409
    desk.registry["robot"]["online"] = True
    desk.driver.status["calibration_verified"] = False
    assert api.post(URL+"start", json=REAL).status_code == 409
    desk.driver.status["recovery"] = "hard_latch"
    assert api.post(URL+"start", json=dict(REAL, dry_run=True)).status_code == 409
    assert not desk.driver.motors and not desk.captures


@pytest.mark.parametrize("mode", ["deliver_all", "tidy_under_desk"])
def test_api_status_stop_race_and_operator_exclusion(api, desk, mode):
    started, release = asyncio.Event(), asyncio.Event()

    async def wait(label):
        started.set()
        await release.wait()
        return desk.capture(label)

    desk.runtime.frame_provider = wait
    response = api.post(URL+"start", json={"mode": mode, "confirm_operator_present": False})
    assert response.status_code == 200 and response.json()["active_run"]["dry_run"] is True
    api.portal.call(asyncio.wait_for, started.wait(), 3)
    run = desk.runtime._frontdesk
    try:
        status = api.get("/api/rsi/status").json()
        assert status["running"] and status["active_run"]["current_stage"] == "pre_grasp"
        assert status["active_run"]["last_error"] is None and status["active_run"]["episodes_completed"] == 0
        assert api.post(URL+"start", json=REAL).status_code == 409
        assert api.post("/api/rsi/clear-pause", json={"confirm_scene_safe": True}).status_code == 409
        assert api.post("/api/rsi/solvers/control/x/rollback").status_code == 409
        assert api.post(URL+"stop").json()["active_run"]["stop_requested"]
    finally:
        api.portal.call(release.set)
        api.portal.call(asyncio.wait_for, run.task, 3)
    terminal = api.post(URL+"stop").json()
    assert not terminal["running"] and terminal["active_run"] is None
    assert terminal["last_run"]["current_stage"] == "stopped" and not desk.driver.motors


async def test_mjpeg_first_frame_split_headers_no_eof(desk):
    photo = desk.capture("head").jpeg

    class Response:
        status = 200

        async def __aenter__(self):
            self.content = self
            return self

        async def __aexit__(self, *exc):
            pass

        async def iter_chunked(self, size):
            yield b"--camera\r\nContent-type: image/jpeg\r\n\r\n" + photo[:1]
            yield photo[1:-1]
            yield photo[-1:] + b"\r\n--camera\r\n" + photo
            pytest.fail("reader waited for the stream to end")

        def get(self, url, *, params, allow_redirects):
            assert not allow_redirects and params["topic"] == "head"
            return self

    assert await _read(Response(), "http://camera", topic="head") == photo
