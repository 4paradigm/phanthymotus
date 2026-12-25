"""Offline tests: the fake implements only PR #1032 decoded MCP replies."""

import asyncio
import io
import math
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from rsi.frontdesk_frames import Frame
from rsi.frontdesk_motion import OPEN_MM, FrontdeskMotion, _JOINTS


HOME = [0.] * 14 + [.1, -.2]
OTHER = {"name": "other", "center": [.4, -.3, -.31], "half_extents_or_radius_height": [.03, .22],
         "max_gripper_force": 40, "approach_speed_scale": .35}


def solution(reverse=False):
    corridor = ("lift_above_counter pull_out_clear lower_clear push_under_overhang" if reverse else
                "lift_under_overhang pull_out_clear lift_above_counter cross_to_place")
    stages = f"pre_grasp grasp verify_grasp {corridor} lower_place release retreat home"
    path, q = [], HOME
    for i, stage in enumerate(stages.split()):
        step = {"action": stage}
        if stage not in ("verify_grasp", "release"):
            target = HOME if stage == "home" else [.008 * (i + 1), *HOME[1:]]
            step["q_waypoints"] = [q, target]
            q = target
        path.append(step)
    pick = [.42, .10, -.33]
    return {"reverse" if reverse else "plan": path, "target_pose": pick, "place_pose": [.66, .10, -.065],
            "contactable_object": {**OTHER, "name": "transfer_bottle", "center": pick},
            "held_object": {"arm": "left", "shape": "cylinder", "half_length": .11, "radius": .03,
                            "axis_in_tcp": [1, 0, 0], "offset_in_tcp": [0, 0, -.041]}}


class Driver:
    def __init__(self, fault=None):
        self.arm = "left"
        self.fault = fault
        self.q, self.gap, self.clock = HOME, 0, 0
        self.open_gap, self.rake_gap, self.held_gap = 76., 15., 48.
        self.force_limit = 20
        self.status = dict(recovery="idle", busy=False, intrusion={"intruded": False},
                           calibration_verified=True, manual_unload_required=False,
                           motion_uncertain=False, static_obstacles=["desk"], holding=None,
                           contactable=[OTHER])
        self.calls, self.captures, self.motors, self.checks = [], [], [], []
        self.stage = self.active = None
        self.telemetry = {"safety_aborts": []}
        self.motion = FrontdeskMotion(self.call, self.checkpoint, self.capture)

    async def capture(self, label):
        self.captures.append(label)

    async def checkpoint(self, stage):
        self.stage = stage
        if self.fault == "stop" and stage == "release":
            raise RuntimeError("stop")

    async def call(self, tool, **args):
        self.clock += 1
        action = args.get("action")
        self.calls.append((tool, action))
        if tool == "safety_guard":
            if action == "check_safety":
                self.checks.append(args)
                if self.fault == "collision" and len(self.checks) == 9:
                    return dict(safe=False, kind="external_collision", min_clearance_m=-.01,
                                closest_pair=["wrist", "desk"])
                return dict(safe=True, kind="safe", recommended_speed_scale=.25, max_gripper_force=self.force_limit)
            if action in ("set_contactable", "set_holding"):
                assert self.stage and not self.active and self.telemetry["operator_required"]
                if action == "set_contactable":
                    assert args["objects"][0] == OTHER
                    self.status["contactable"] = args["objects"]
                elif self.fault != "ignore_holding":
                    self.status["holding"] = args["holding"]
                self.stage = None
            else:
                assert action == "status"
            return deepcopy(self.status)
        if tool == "joints":
            assert action == "info"
            data = dict(names=_JOINTS[::-1], q=self.q[::-1], position_unit="rad", robot_timestamp=self.clock)
            return {"sample": dict(data=data, accid="DACH_01", connected=True, available=True,
                                   sample_status="recently_received",
                                   reception_age_seconds=1 if self.fault == "stale" else .01)}
        assert tool in ("arm_control", "gripper")
        arm = tool == "arm_control"
        if action == "info":
            state = dict(state="ready", motion=None)
            if arm:
                state.update(motion_readiness={"ready": True})
            else:
                assert args == {"action": "info", "side": self.arm}
                state.update(available=True, can_accept_motion=True, reception_age_seconds=0, side=self.arm,
                             data={"vendor_timestamp_ms": 1 if self.fault == "frozen" else self.clock,
                                   self.arm: dict(speed=0, opening_mm_estimate=self.gap)})
            if self.active:
                owner, motion = self.active
                assert owner == tool
                if self.fault == "pending":
                    self.fault = None
                    return dict(state="moving", motion={"action_id": motion["action_id"]})
                self.active = None
                state["motion"] = motion
            return state
        assert not self.active and self.stage and self.telemetry["operator_required"]
        minimum = 16 if self.stage.startswith("extract_") else 19
        assert len(self.checks) >= minimum and len(self.checks[-1]["q_waypoints"]) in (1, 2)
        self.motors.append((self.stage, tool, args))
        self.stage = None
        reply = dict(action_id="same" if self.fault == "replay" else str(self.clock), state="moving",
                     motion_sent=True, completion_protocol="acp")
        if arm:
            assert action == "move" and len(args["joint"]) == 14
            assert abs(self.q[0] - args["joint"][0]) <= .25 * .25 * args["time"]
            self.q = args["joint"] + self.q[-2:]
            reply.update(status="accepted", action="move")
        else:
            stage = self.motors[-1][0]
            closing = stage == "grasp"
            assert set(args) - {"hold_band_mm"} == {"side", "speed", "force", "opening_mm"}
            assert args["side"] == self.arm
            if stage == "extract_entry":
                assert args["opening_mm"] == 15. and args["hold_band_mm"] == [12., 18.]
                self.gap = self.rake_gap
            else:
                assert args["opening_mm"] < 76 if closing else args["opening_mm"] == 76
                self.gap = self.held_gap if closing else self.open_gap
            assert 0 < args["speed"] <= 25 and 0 < args["force"] <= 22
            assert self.force_limit is None or args["force"] <= self.force_limit
            reply.update(side=self.arm, target_opening_mm=args["opening_mm"])
            if self.fault == "slip" and closing:
                self.gap = 0
        result = dict(reply, status="completed", callback_delivered=self.fault != "callback",
                      motion_may_continue=False, vendor_acknowledged=True, arrival_verified=True,
                      target_opening_verified=True)
        if self.fault == "wrong_id":
            result["action_id"] = "previous"
        self.active = tool, result
        return reply

    def run(self, reverse=False, dry=False, plan=None):
        asyncio.run(self.motion.execute(plan or solution(reverse), reverse=reverse, dry_run=dry,
                                        telemetry=self.telemetry))


@pytest.mark.parametrize("reverse", [False, True])
def test_read_only_preflight_includes_both_ends_and_entire_carry(reverse):
    d = Driver()
    d.status["calibration_verified"] = False
    d.run(reverse, dry=True)
    plan = solution(reverse)
    start, end = ("place_pose", "target_pose") if reverse else ("target_pose", "place_pose")
    assert len(d.checks) == 18 and d.checks[::2] == d.checks[1::2]  # two-point fixture
    assert all(c["objects"][0]["center"] == plan[start] for c in d.checks[:4])
    assert all(c["holding"] == plan["held_object"] for c in d.checks[4:14])
    assert all(c["objects"][0]["center"] == plan[end] for c in d.checks[14:])
    assert all(action in {"info", "status", "check_safety"} for _, action in d.calls)
    assert not d.captures and not d.motors


@pytest.mark.parametrize("reverse", [False, True])
def test_verified_transfer(reverse):
    d = Driver()
    if reverse:
        d.gap = 85
    assert asyncio.run(d.motion.joints()) == HOME
    d.run(reverse)
    assert d.captures == ["grasp", "hover_marble"]
    assert d.status["holding"] is None and d.status["contactable"] == [OTHER]
    assert d.q == HOME and d.gap == OPEN_MM == 76
    assert [a["opening_mm"] for _, tool, a in d.motors if tool == "gripper"] == (
        [22, 76] if reverse else [76, 22, 76])
    assert [tool for stage, tool, _ in d.motors if stage == "grasp"] == ["arm_control", "gripper"]
    assert d.telemetry == {"operator_required": False, "safety_aborts": [],
                           "gripper_trajectory": {"held_gap_mm": 48., "hold_band_mm": [26., 64.],
                                                  "lift_samples": [.048] * 5, "released_at_end": True}}


def test_pending_is_not_completion():
    d = Driver("pending")
    d.gap = 85
    d.run()
    assert d.fault is None and not d.active


@pytest.mark.parametrize("fault", ["collision", "stale", "hard_latch", "uncalibrated", "loaded",
                                   "conflict", "unsafe_stage", "bad_joint", "intrusion"])
def test_no_mutation_when_preflight_fails(fault):
    d, plan = Driver(fault), solution()
    if fault == "hard_latch":
        d.status["recovery"] = "hard_latch"
    if fault == "uncalibrated":
        d.status["calibration_verified"] = False
    if fault == "loaded":
        d.gap = 56
    if fault == "conflict":
        d.status["contactable"] = [plan["contactable_object"]]
    if fault == "unsafe_stage":
        plan["plan"].pop(2)
    if fault == "bad_joint":
        plan["plan"][-1]["q_waypoints"][-1] = [float("nan")] * 16
    if fault == "intrusion":
        d.status["intrusion"]["intruded"] = True
    with pytest.raises(RuntimeError):
        d.run(plan=plan)
    assert all(action in {"info", "status", "check_safety"} for _, action in d.calls)
    assert d.telemetry["safety_aborts"]
    if fault == "hard_latch":
        assert d.telemetry["hard_latch"] is True
    if fault == "collision":
        assert d.telemetry["safety_aborts"][0]["closest_pair"] == ["wrist", "desk"]


@pytest.mark.parametrize("fault,count", [("wrong_id", 1), ("callback", 1), ("frozen", 0),
                                         ("slip", 4), ("ignore_holding", 4), ("stop", 9), ("replay", 2)])
def test_uncertainty_never_retries_or_releases(fault, count):
    d = Driver(fault)
    with pytest.raises(RuntimeError):
        d.run()
    assert len(d.motors) == count
    assert d.telemetry["operator_required"] and d.telemetry["safety_aborts"]
    assert d.telemetry["gripper_trajectory"]["released_at_end"] is False
    if fault == "stop":
        assert d.gap == 48 and d.status["holding"] is not None


def test_quantized_open_uses_driver_band_without_recording_a_grasp():
    d = Driver()
    d.open_gap = 83 * 85 / 94  # LimX settles at raw 83 for the 76 mm command.
    dispatch = d.motion._dispatch

    async def check_open(*args, **kwargs):
        result = await dispatch(*args, **kwargs)
        if kwargs.get("jaw_mm") == OPEN_MM:
            assert result is None
        return result

    d.motion._dispatch = check_open
    d.run()
    assert [(stage, a["opening_mm"], a["hold_band_mm"]) for stage, tool, a in d.motors if tool == "gripper"] == [
        ("pre_grasp", 76., [73., 79.]), ("grasp", 22., [26., 64.]), ("release", 76., [73., 79.])]


@pytest.mark.parametrize("initial", [72., 76., 78.7, 80.5, 85., 86.])
def test_already_open_jaw_needs_no_initial_command(initial):
    d = Driver()
    d.gap = initial
    d.open_gap = 79.  # upper edge after a 76 mm command
    d.run()
    assert d.motors[0][1] == "arm_control" and d.gap == 79.


@pytest.mark.parametrize("initial,opened", [(71.9, 76), (86.1, 76), (0, 72.9), (0, 79.1)])
def test_jaw_too_narrow_or_open_miss_blocks_approach(initial, opened):
    d = Driver()
    d.gap, d.open_gap = initial, opened
    with pytest.raises(RuntimeError, match="jaw"):
        d.run()
    assert all(tool == "gripper" for _, tool, _ in d.motors)


@pytest.mark.parametrize("r,command,band,actual", [
    (.026, 18, [22, 56], 22), (.03, 22, [26, 64], 42), (.031, 24, [28, 66], 37.979),
    (.031, 24, [28, 66], 42.5), (.031, 24, [28, 66], 52), (.032, 26, [30, 68], 56),
    (.031321433258480746, 24.6, [28.6, 66.6], 34.362), (.036, 34, [38, 76], 55),
])
def test_compliant_grip_uses_measured_gap(r, command, band, actual):
    d, plan = Driver(), solution()
    plan["contactable_object"]["half_extents_or_radius_height"] = [r, .22]
    plan["held_object"]["radius"] = r
    d.held_gap = actual
    d.run(plan=plan)
    close, = [a for stage, tool, a in d.motors if tool == "gripper" and stage == "grasp"]
    assert close["opening_mm"] == command and close["hold_band_mm"] == band
    assert band[0] - command == pytest.approx(4.)
    assert d.telemetry["gripper_trajectory"]["held_gap_mm"] == actual
    assert d.telemetry["gripper_trajectory"]["lift_samples"] == [actual/1000]*5


@pytest.mark.parametrize("guard,expected", [(None, 22), (40, 22), (18, 18)])
def test_pet_force_respects_lower_guard_limit(guard, expected):
    d = Driver()
    d.force_limit = guard
    d.run()
    assert [a["force"] for _, tool, a in d.motors if tool == "gripper"] == [expected]*3


@pytest.mark.parametrize("actual,fault", [(25.9, None), (64.1, None), (48, "speed"), (48, "unverified")])
def test_grip_requires_stopped_verified_in_band_feedback(actual, fault):
    d = Driver()
    d.held_gap = actual

    async def feedback(tool, **args):
        reply = await d.call(tool, **args)
        if tool == "gripper" and reply.get("motion") and reply["motion"]["target_opening_mm"] == 22:
            if fault == "speed":
                reply["data"]["left"]["speed"] = 1
            if fault == "unverified":
                reply["motion"]["target_opening_verified"] = False
        return reply

    d.motion.call = feedback
    with pytest.raises(RuntimeError):
        d.run()
    assert d.motors[-1][:2] == ("grasp", "gripper")


@pytest.mark.parametrize("held,next_gap", [(48., 52.1), (28., 25.9), (62., 64.1)])
def test_loaded_gap_cannot_drift_or_leave_band(held, next_gap):
    d = Driver()
    d.held_gap = held

    async def slip(tool, **args):
        result = await d.call(tool, **args)
        if tool == "arm_control" and args["action"] == "move" and d.status["holding"]:
            d.gap = next_gap
        return result

    d.motion.call = slip
    with pytest.raises(RuntimeError, match="slipped"):
        d.run()
    assert d.motors[-1][0] == "lift_under_overhang" and d.status["holding"]


@pytest.mark.parametrize("next_gap,ok", [(52., True), (52.1, False)])
def test_gap_monitored_while_movej_is_pending(next_gap, ok):
    d = Driver()
    seen = False

    async def pending(tool, **args):
        nonlocal seen
        if d.active and d.active[0] == "arm_control" and d.status["holding"] and not seen:
            if tool == "arm_control":
                return dict(state="moving", motion={"action_id": d.active[1]["action_id"]})
            if tool == "gripper":
                seen = True
                return dict(available=True, side="left", reception_age_seconds=0,
                            data=dict(vendor_timestamp_ms=d.clock+1, left=dict(speed=0, opening_mm_estimate=next_gap)))
        return await d.call(tool, **args)

    d.motion.call = pending
    if ok:
        d.run()
        assert d.q == HOME
    else:
        with pytest.raises(RuntimeError, match="slipped"):
            d.run()
        assert d.motors[-1][0] == "lift_under_overhang" and d.status["holding"]
    assert seen


@pytest.mark.parametrize("sample", [1, 2], ids=["arrival", "before_next_command"])
@pytest.mark.parametrize("stage,degrees,ok", [("pre_grasp", 1.02, False), ("lift_under_overhang", 1.02, True),
                                             ("lift_under_overhang", 2.2, True), ("lift_under_overhang", 2.21, False)])
def test_sag_tolerance_only_while_loaded(sample, stage, degrees, ok):
    d = Driver()
    reads = 0

    async def sag(tool, **args):
        nonlocal reads
        result = await d.call(tool, **args)
        if tool == "joints" and d.motors and d.motors[-1][:2] == (stage, "arm_control"):
            reads += 1
            if reads == sample:
                result["sample"]["data"]["q"][-2] += math.radians(degrees)
        return result

    d.motion.call = sag
    if ok:
        d.run()
        assert reads >= sample and d.q == HOME
    else:
        with pytest.raises(RuntimeError, match="arrival" if sample == 1 else "drift"):
            d.run()
        assert d.motors[-1][0] == stage


def test_safe_dense_path_does_not_authorize_an_unsafe_movej_chord():
    d, plan = Driver(), solution()
    path = plan["plan"][3]["q_waypoints"]
    path.insert(1, [.015, .03, *HOME[2:]])

    async def guard(tool, **args):
        result = await d.call(tool, **args)
        if args.get("q_waypoints") == path[::2]:
            assert args["holding"] == plan["held_object"]
            return dict(safe=False, kind="held_object_collision")
        return result

    d.motion.call = guard
    with pytest.raises(RuntimeError, match="held_object_collision"):
        d.run(plan=plan)
    assert d.checks[-2]["q_waypoints"] == path and not d.motors
    assert d.status["contactable"] == [OTHER] and not d.status["holding"]


@pytest.mark.parametrize("via", [[], [[0.]*15, HOME], [[.01]*16, HOME], [HOME, HOME]])
def test_invalid_via_never_reaches_motors(via):
    d, plan = Driver(), solution()
    plan["plan"][-1]["via_waypoints"] = via
    with pytest.raises(RuntimeError):
        d.run(plan=plan)
    assert not d.motors


def test_overlap_rejected_before_driver_call():
    d = Driver()

    async def overlap(stage):
        with pytest.raises(RuntimeError, match="active"):
            await d.motion.execute(solution(), dry_run=False, telemetry={})
        await d.checkpoint(stage)

    d.motion.checkpoint = overlap
    d.run()
    assert len(d.motors) == 12


def extraction():
    stages = [("extract_entry", [.04, .08]), ("extract_reach", [.12]), ("extract_engage", [.16]),
              ("extract_pull", [.12, .08]), ("extract_clear", [.04]), ("home", [.02, 0.])]
    steps, q = [], HOME
    for stage, stops in stages:
        via = [[x, *HOME[1:]] for x in stops]
        steps.append(dict(action=stage, q_waypoints=[q.copy(), *deepcopy(via)], via_waypoints=via))
        q = via[-1]
    return dict(mode="extract", pose_type="fallen", extract_plan=steps)


def extract(d, plan, *, dry=False):
    asyncio.run(d.motion.execute_extract(plan, dry_run=dry, telemetry=d.telemetry))


def test_extraction_preflights_every_dense_path_and_chord_without_scene_changes():
    d, plan = Driver(), extraction()
    d.status["calibration_verified"] = False
    extract(d, plan, dry=True)
    expected, q = [], HOME
    for step in plan["extract_plan"]:
        expected.append(step["q_waypoints"])
        for via in step["via_waypoints"]:
            expected.append([q, via])
            q = via
    assert d.checks == [dict(action="check_safety", q_waypoints=path) for path in expected]
    assert not d.motors and not d.captures and not d.telemetry.get("operator_required")
    assert all(action in {"info", "status", "check_safety"} for _, action in d.calls)


@pytest.mark.parametrize("initial", [0., 12., 15., 18., 76., 85.])
def test_extract_rakes_narrow_and_reopens_only_after_home(initial):
    d, plan = Driver(), extraction()
    d.gap = initial
    extract(d, plan)
    moves = [(stage, a) for stage, tool, a in d.motors if tool == "arm_control"]
    assert [(s, a["joint"]) for s, a in moves] == [
        (step["action"], via[:14]) for step in plan["extract_plan"] for via in step["via_waypoints"]]
    previous = HOME
    for stage, move in moves:
        speed = .16 if stage in ("extract_engage", "extract_pull") else .25
        assert move["time"] == pytest.approx(max(.5, abs(previous[0] - move["joint"][0]) / (.25*speed)))
        previous = move["joint"]
    jaw = [(stage, a["opening_mm"], a["hold_band_mm"]) for stage, tool, a in d.motors if tool == "gripper"]
    close = [] if 12. <= initial <= 18. else [("extract_entry", 15., [12., 18.])]
    assert jaw == close + [("home", 76., [73., 79.])]
    assert d.motors[-2][:2] == ("home", "arm_control") and d.motors[-1][1] == "gripper"
    assert all(tool == "arm_control" for _, tool, _ in d.motors[len(close):-1])
    assert d.q == HOME and d.gap == OPEN_MM and d.captures == ["extract"]
    assert not d.telemetry["operator_required"] and not any(a.startswith("set_") for _, a in d.calls if a)
    assert all("objects" not in c and "holding" not in c for c in d.checks)


@pytest.mark.parametrize("rake, opened", [(12., 73.), (18., 79.)])
def test_extract_accepts_quantized_gaps_without_treating_rake_as_a_grasp(rake, opened):
    d = Driver()
    d.rake_gap, d.open_gap = rake, opened
    extract(d, extraction())
    assert d.gap == opened and d.captures == ["extract"]
    assert "gripper_trajectory" not in d.telemetry and not d.status["holding"]


@pytest.mark.parametrize("rake, opened", [(11.9, 76.), (18.1, 76.), (15., 72.9), (15., 79.1)])
def test_extract_missed_jaw_target_blocks_motion_or_capture(rake, opened):
    d = Driver()
    d.rake_gap, d.open_gap = rake, opened
    with pytest.raises(RuntimeError, match="jaw missed target"):
        extract(d, extraction())
    if rake != 15.:
        assert len(d.motors) == 1 and d.motors[0][:2] == ("extract_entry", "gripper")
    else:
        assert d.motors[-1][:2] == ("home", "gripper") and d.q == HOME
    assert not d.captures and d.telemetry["operator_required"]


def test_rake_gap_does_not_authorize_an_ordinary_transfer():
    d = Driver()
    d.gap = 15.
    with pytest.raises(RuntimeError, match="possibly loaded"):
        d.run()
    assert not d.motors


@pytest.mark.parametrize("initial", [11.9, 18.1, 48.])
def test_extract_rejects_a_potentially_loaded_jaw(initial):
    d = Driver()
    d.gap = initial
    with pytest.raises(RuntimeError, match="possibly loaded"):
        extract(d, extraction())
    assert not d.motors and not d.captures


def test_rake_gap_drift_after_entry_stops_before_reach():
    d = Driver()
    call = d.motion.call

    async def drift(tool, **args):
        reply = await call(tool, **args)
        if tool == "arm_control" and args.get("action") == "move" and args["joint"][0] == .08:
            d.gap = 20.
        return reply

    d.motion.call = drift
    with pytest.raises(RuntimeError, match="unexpected jaw gap"):
        extract(d, extraction())
    assert d.motors[-1][:2] == ("extract_entry", "arm_control")
    assert not d.captures and d.telemetry["operator_required"]


@pytest.mark.parametrize("fault", ["mode", "sequence", "step", "short", "long", "head", "right", "start",
                                   "end", "discontinuity", "empty_via", "many_via", "via_order", "collision"])
def test_extraction_preflight_rejects_unsafe_plan(fault):
    d, plan = Driver(fault), extraction()
    steps = plan["extract_plan"]
    pull = steps[3]
    if fault == "mode":
        plan["mode"] = "transfer"
    elif fault == "sequence":
        steps[1]["action"] = "grasp"
    elif fault == "step":
        pull["q_waypoints"].insert(1, [.25, *HOME[1:]])
    elif fault in ("short", "long"):
        pull["q_waypoints"] = [HOME] * (1 if fault == "short" else 65)
    elif fault in ("head", "right"):
        pull["q_waypoints"][1][14 if fault == "head" else 7] += .01
    elif fault == "start":
        steps[0]["q_waypoints"][0][0] += .02
    elif fault == "end":
        steps[-1]["q_waypoints"][-1][0] = steps[-1]["via_waypoints"][-1][0] = .01
    elif fault == "discontinuity":
        steps[2]["q_waypoints"][0][0] += .01
    elif fault == "empty_via":
        pull["via_waypoints"] = []
    elif fault == "many_via":
        pull["via_waypoints"] *= 2
    elif fault == "via_order":
        pull["via_waypoints"].insert(0, pull["via_waypoints"][-1])
    with pytest.raises(RuntimeError):
        extract(d, plan)
    assert not d.motors and not d.captures and d.telemetry["safety_aborts"]


def test_extract_does_not_retry_an_uncertain_command():
    d = Driver("callback")
    d.gap = OPEN_MM
    with pytest.raises(RuntimeError, match="unverified completion"):
        extract(d, extraction())
    assert len(d.motors) == 1 and not d.captures and d.telemetry["operator_required"]
    with pytest.raises(RuntimeError, match="unresolved"):
        d.run()


def fallen_transfer():
    plan = solution()
    plan.update(pose_type="fallen", mode="transfer", bottle_yaw_rad=0.)
    plan["target_pose"][2] = -.410
    plan["contactable_object"]["half_extents_or_radius_height"] = [.11, .03, .03]
    return plan


def test_fallen_transfer_checks_source_box_carries_cylinder_and_places_upright():
    d, plan = Driver(), fallen_transfer()
    d.run(plan=plan)
    assert all(c["objects"][0] == plan["contactable_object"] for c in d.checks[:4])
    assert all(c["holding"] == plan["held_object"] for c in d.checks[4:14])
    assert all(c["objects"][0] == {**plan["contactable_object"], "center": plan["place_pose"],
                                  "half_extents_or_radius_height": [.03, .22]} for c in d.checks[14:18])
    assert d.status["holding"] is None and d.status["contactable"] == [OTHER]


@pytest.mark.parametrize("bad", ["reverse", "axis", "vertical", "narrow", "wide", "nan", "short"])
def test_fallen_payload_fails_closed_before_motion(bad):
    d, plan = Driver(), fallen_transfer()
    if bad == "axis":
        plan["held_object"]["axis_in_tcp"] = [0, 0, 1]
    elif bad != "reverse":
        plan["contactable_object"]["half_extents_or_radius_height"] = {
            "vertical": [.11, .03, .032], "narrow": [.029, .11, .03], "wide": [.03, .141, .03],
            "nan": [.11, float("nan"), .03], "short": [.03, .22],
        }[bad]
    with pytest.raises(RuntimeError):
        d.run(reverse=bad == "reverse", plan=plan)
    assert not d.motors and not d.checks


def pinch_plan():
    solver = Path(__file__).parents[1] / "src/rsi/reference_solvers/tron2_bottle_grasp/v16/solver.py"
    home = [-.6843, 1.0382, -1.0475, -1.0402, .526085, -.5214, -.5249,
            -.6919, -1.038, 1.0546, -1.0505, -.5177, -.5199, .5189, -.783827, 0.]
    return runpy.run_path(str(solver))["solve"](dict(
        target_pose=[.6171, .1109, -.409], bottle_yaw_rad=.3934, pose_type="fallen",
        bottle_height_m=.178, bottle_radius_m=.031, q_start=home, table_z_m=-.440,
        upper_z_m=-.163, overhang_bottom_z_m=-.185, place_pose=[.665, .200, -.074]))


class PinchDriver(Driver):
    def __init__(self, plan, fault=None):
        super().__init__(fault)
        self.arm = plan.get("arm", "left")
        self.q = plan["extract_plan"][0]["q_waypoints"][0].copy()
        self.gap = OPEN_MM

    async def capture(self, label):
        await super().capture(label)
        if label != "pinch_clearance":
            return
        # Downward-looking head, 1 m above the table, 1 mm per table pixel.
        rows, cols = np.mgrid[-100:100, -100:100]
        depth = np.ones((200, 200), np.float32)
        yaw = .3934 if self.arm == "left" else -.3934
        along = cols*math.cos(yaw) - rows*math.sin(yaw)
        across = -cols*math.sin(yaw) - rows*math.cos(yaw)
        if self.fault != "missing_target":
            depth[(abs(along) < 80) & (abs(across) < 30)] = .94
        if self.fault in ("neighbor", "occluded"):
            depth[(abs(along) < 70) & (across < -45)] = .95 if self.fault == "neighbor" else np.nan
        cal = dict(K=[[1000., 0., 100.], [0., 1000., 100.], [0., 0., 1.]],
                   T_base_from_cam=[[1, 0, 0, .6171], [0, -1, 0, .1109 if self.arm == "left" else -.1109],
                                    [0, 0, -1, .56], [0, 0, 0, 1]])
        encoded = io.BytesIO()
        np.save(encoded, depth, allow_pickle=False)
        return Frame(b"", None if self.fault == "no_depth" else encoded.getvalue(), cal)


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("dry", [True, False])
def test_pinch_reuses_guarded_carry_with_horizontal_destination(dry, arm):
    plan = pinch_plan()
    sign = 1 if arm == "left" else -1
    if arm == "right":
        plan["arm"] = plan["held_object"]["arm"] = arm
        plan["target_pose"][1] *= -1
        plan["contactable_object"]["center"] = plan["target_pose"].copy()
        plan["bottle_yaw_rad"] = math.pi - plan["bottle_yaw_rad"]
        plan["held_object"]["axis_in_tcp"][1] *= -1
        right_path(plan["extract_plan"])
        for step in plan["extract_plan"]:
            if "center" in step:
                step["center"][1] *= -1
    d = PinchDriver(plan)
    original = deepcopy(plan)
    extract(d, plan, dry=dry)
    assert original == plan
    checks = iter(d.checks)
    for step in plan["extract_plan"]:
        if "q_waypoints" not in step:
            continue
        path = step["q_waypoints"]
        via = [path[0], *step["via_waypoints"]]
        for expected in [path] + [[a, b] for a, b in zip(via, via[1:])]:
            checked = next(checks)
            assert checked["q_waypoints"] == expected
            if step["action"] in ("pre_grasp", "grasp"):
                assert checked["objects"] == [plan["contactable_object"]]
            elif step["action"] in ("retreat", "home"):
                dest, = checked["objects"]
                assert dest["center"] == pytest.approx([.415, sign*.1109, -.409])
                extent = math.hypot(.089, .031)
                assert dest["half_extents_or_radius_height"] == pytest.approx([extent, extent, .031])
            else:
                held = checked["holding"]
                assert held["arm"] == arm
                assert math.hypot(*held["axis_in_tcp"]) == pytest.approx(1., abs=1e-8)
                assert held["axis_in_tcp"] == pytest.approx(plan["held_object"]["axis_in_tcp"], abs=1e-6)
    assert d.status["contactable"] == [OTHER] and d.status["holding"] is None
    assert d.q == plan["extract_plan"][-1]["q_waypoints"][-1] and d.gap == OPEN_MM
    if dry:
        assert next(checks, None) is None and not d.motors and d.captures == ["pinch_clearance"]
        assert all(action in {"info", "status", "check_safety"} for _, action in d.calls)
        return
    assert d.captures == ["pinch_clearance", "grasp", "extract"]
    assert [(s, args["opening_mm"]) for s, tool, args in d.motors if tool == "gripper"] == [
        ("grasp", 24.), ("release", OPEN_MM)]
    assert [(s, a["joint"]) for s, tool, a in d.motors if tool == "arm_control"] == [
        (step["action"], q[:14]) for step in plan["extract_plan"] for q in step.get("via_waypoints", [])]
    assert [action for _, action in d.calls if action in ("set_contactable", "set_holding")] == [
        "set_contactable", "set_holding", "set_contactable", "set_contactable", "set_holding", "set_contactable"]
    assert d.telemetry["gripper_trajectory"]["released_at_end"] and not d.telemetry["operator_required"]


@pytest.mark.parametrize("fault", ["collision", "neighbor", "missing_target", "occluded", "no_depth", "rake_gap"])
def test_pinch_fails_before_motion_or_scene_mutation(fault):
    plan = pinch_plan()
    d = PinchDriver(plan, fault)
    if fault == "rake_gap":
        d.gap = 15.
    with pytest.raises(RuntimeError, match="pinch|safety guard|loaded jaw"):
        extract(d, plan)
    assert not d.motors and all(action in {"info", "status", "check_safety"} for _, action in d.calls)


@pytest.mark.parametrize("fault", ["slip", "ignore_holding"])
def test_failed_pinch_never_advances_to_lift_or_release(fault):
    plan = pinch_plan()
    d = PinchDriver(plan, fault)
    with pytest.raises(RuntimeError):
        extract(d, plan)
    assert d.telemetry["operator_required"]
    assert d.motors[-1][:2] == ("grasp", "gripper")


@pytest.mark.parametrize("bad", [
    {"mode": "transfer"}, {"pose_type": "upright"}, {"extract_strategy": "unknown"},
    {"extract_plan": extraction()["extract_plan"]}, {"bottle_yaw_rad": 1.},
    {"bottle_height_m": .2}, {"bottle_radius_m": .035}, {"target_pose": [.617, 0, -.409]},
    {"held_object": {"arm": "right"}}, {"held_object": {"shape": "capsule"}},
    {"held_object": {"offset_in_tcp": [0., 0., -.042]}}, {"held_object": {"axis_in_tcp": [1., 0.]}},
    {"held_object": {"axis_in_tcp": [math.nan, 0., 0.]}}, {"held_object": {"axis_in_tcp": [1.01, 0., 0.]}},
    {"held_object": {"radius": .03}}, {"held_object": {"half_length": .09}},
    {"contactable_object": {"half_extents_or_radius_height": [.031, .178]}},
    {"contactable_object": {"half_extents_or_radius_height": [.089, .031, .031]}},
    {"contactable_object": {"approach_speed_scale": 1.}}, {"contactable_object": {"max_gripper_force": 80}},
])
def test_invalid_pinch_payload_never_reaches_driver(bad):
    plan = pinch_plan()
    d = PinchDriver(plan)
    for key, value in bad.items():
        if isinstance(value, dict):
            plan[key].update(value)
        else:
            plan[key] = value
    with pytest.raises(RuntimeError):
        extract(d, plan)
    assert not d.calls and not d.captures


def right_path(steps):
    # Driver fixture: change which seven joints move, leaving the head alone.
    for step in steps:
        for key in ("q_waypoints", "via_waypoints"):
            if key in step:
                step[key] = [q[7:14] + q[:7] + q[14:] for q in step[key]]


@pytest.mark.parametrize("fallen", [False, True])
@pytest.mark.parametrize("arm", ["left", "right"])
def test_tidy_row_uses_selected_jaw_and_upright_destination(arm, fallen):
    d, plan = Driver(), fallen_transfer() if fallen else solution()
    d.arm = arm
    plan.update(arm=arm, place_surface="low", place_pose=[.58, .12 if arm == "left" else -.12, -.35])
    plan["held_object"].update(arm=arm, half_length=.09)
    plan["target_pose"][2] = -.41 if fallen else -.35
    plan["contactable_object"]["half_extents_or_radius_height"] = [.09, .03, .03] if fallen else [.03, .18]
    plan["plan"][5]["action"] = "align_slot"
    plan["plan"][6]["action"] = "push_under_overhang"
    if arm == "right":
        right_path(plan["plan"])
    d.run(plan=plan)
    assert d.captures == ["grasp", "hover_marble"] and d.q == HOME
    assert all(check["holding"]["arm"] == arm for check in d.checks[4:14])
    for check in d.checks[14:18]:
        dest, = check["objects"]
        assert dest["center"] == plan["place_pose"] and dest["half_extents_or_radius_height"] == [.03, .18]


def test_right_rake_rejects_parked_left_arm_movement():
    d, plan = Driver(), extraction()
    d.arm = plan["arm"] = "right"
    with pytest.raises(RuntimeError, match="parked"):
        extract(d, plan)
    assert not d.motors
    right_path(plan["extract_plan"])
    d = Driver()
    d.arm = "right"
    extract(d, plan)
    assert [a["opening_mm"] for _, tool, a in d.motors if tool == "gripper"] == [15., 76.]
    assert d.q == HOME and d.captures == ["extract"]


@pytest.mark.parametrize("bad", [{"arm": "both"}, {"arm": None}, {"arm": "right"},
                                 {"place_surface": "low"}, {"place_surface": "floor"}])
def test_wrong_arm_payload_or_surface_corridor_fails_before_mutation(bad):
    d = Driver()
    with pytest.raises(RuntimeError):
        d.run(plan={**solution(), **bad})
    assert not d.calls and not d.motors
