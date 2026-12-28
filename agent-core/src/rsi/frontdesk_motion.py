"""Guarded front-desk transfer via the pinned TRON2 driver MCP only."""

import asyncio
import io
import json
import math
import os
import time
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import NamedTuple

import numpy as np


OPEN_MM = 76.0
OPEN_BAND_MM = [OPEN_MM - 3., OPEN_MM + 3.]
EXTRACT_JAW_MM = 15.0
EXTRACT_JAW_BAND_MM = [EXTRACT_JAW_MM - 3., EXTRACT_JAW_MM + 3.]
_FORWARD = ("lift_under_overhang", "pull_out_clear", "lift_above_counter", "cross_to_place")
_LOW_PLACE = ("lift_under_overhang", "pull_out_clear", "align_slot", "push_under_overhang")
_REVERSE = ("lift_above_counter", "pull_out_clear", "lower_clear", "push_under_overhang")
_EXTRACT = ("extract_entry", "extract_reach", "extract_engage", "extract_pull", "extract_clear", "home")
_PINCH_EXTRACT = ("pre_grasp", "grasp", "verify_grasp", "lift_under_overhang", "pull_out_clear",
                  "lower_place", "release", "retreat", "home")
_JOINTS = [f"{part}_{side}_Joint" for side in "LR" for part in (
    "proximal_pitch", "proximal_roll", "proximal_yaw", "elbow", "wrist_yaw", "wrist_pitch",
    "wrist_roll")] + ["head_pitch_Joint", "head_yaw_Joint"]


def _require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(q, size=16):
    _require(isinstance(q, list) and len(q) == size and all(map(_number, q)), "invalid vector")
    return q


def _delta(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _check_pinch_space(frame, pick, yaw, radius):
    """Rake isolation checks the pull corridor, not the two open-jaw flanks."""
    _require(frame is not None, "missing pinch frame")
    cal = frame.calibration or json.loads(os.environ.get("RSI_FRONTDESK_CALIBRATION", "null"))
    _require(frame.depth is not None and isinstance(cal, dict), "pinch requires calibrated depth")
    z = np.load(io.BytesIO(frame.depth), allow_pickle=False)
    k = np.asarray(cal["K"], float).reshape(3, 3)
    tf = np.asarray(cal["T_base_from_cam"], float).reshape(4, 4)
    rot = tf[:3, :3]
    _require(z.ndim == 2 and z.dtype.kind == "f" and z.size <= 8_500_000
             and z.shape == (cal.get("height", z.shape[0]), cal.get("width", z.shape[1]))
             and np.isfinite(k).all() and np.isfinite(tf).all() and min(k[0, 0], k[1, 1]) > 0
             and np.allclose(k[2], [0., 0., 1.]) and np.allclose(tf[3], [0., 0., 0., 1.])
             and np.allclose(rot.T @ rot, np.eye(3), atol=.001) and np.linalg.det(rot) > 0,
             "invalid pinch depth or calibration")
    rows, cols = np.nonzero((z > 0.) & (z < 3.))
    rays = rot @ np.linalg.inv(k)
    delta = tf[:3, 3] - pick + z[rows, cols, None] * (
        cols[:, None]*rays[:, 0] + rows[:, None]*rays[:, 1] + rays[:, 2])
    c, s = math.cos(yaw), math.sin(yaw)
    along = np.abs(delta[:, :2] @ [c, s])
    across = delta[:, :2] @ [-s, c]
    height = delta[:, 2] + radius
    # Require fresh surface returns on the bottle and table on BOTH sides.
    body = (along < .045) & (abs(across) < radius) & (height > radius) & (height < 2*radius+.015)
    _require(np.count_nonzero(body) >= 10, "pinch target not visible")
    for side in (-1, 1):
        flank = (along < .060) & (side*across > radius+.016) & (side*across < .084)
        _require(np.count_nonzero(flank & (abs(height) < .018)) >= 10
                 and np.count_nonzero(flank & (height > .024) & (height < .180)) < 10,
                 "pinch jaw corridor blocked or unobserved")


def _arm(solution):
    arm = solution.get("arm", "left")
    _require(arm in ("left", "right"), "invalid arm")
    return arm


def _pinch_payload(solution, steps):
    arm = _arm(solution)
    pick = _vector(solution.get("target_pose"), 3)
    r, h, yaw = _vector([solution.get(k) for k in (
        "bottle_radius_m", "bottle_height_m", "bottle_yaw_rad")], 3)
    source, held = solution.get("contactable_object"), solution.get("held_object")
    _require(solution.get("pose_type") == "fallen" and .460 < pick[0] <= .640
             and .026 <= r <= .036 and .155 <= h <= .245
             and isinstance(source, dict) and isinstance(held, dict), "invalid pinch payload")
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    bounds = _vector(source.get("half_extents_or_radius_height"), 3)
    expected = [c*h/2 + s*r, s*h/2 + c*r, r]
    _require(source.get("name") == "transfer_bottle" and source.get("center") == pick
             and _delta(bounds, expected) <= 5.01e-6 and source.get("approach_speed_scale", .35) == .35
             and source.get("max_gripper_force", 40) == 40, "invalid pinch contact box")
    source = {"approach_speed_scale": .35, "max_gripper_force": 40, **source}
    axis = _vector(held.get("axis_in_tcp"), 3)
    length = math.hypot(*axis)
    _require(held.get("arm") == arm and held.get("shape") == "cylinder"
             and held.get("radius") == r and held.get("half_length") == h/2
             and _vector(held.get("offset_in_tcp"), 3) == [0., 0., -.041]
             and abs(length - 1.) <= .001, "invalid pinch cylinder")
    # Solver angles are transported to six decimals; the driver requires 1e-8.
    held = {**held, "axis_in_tcp": [v/length for v in axis]}
    drop = _vector(steps[5].get("center"), 3)
    sign = 1 if arm == "left" else -1
    drop_y = sign * min(.16, max(.04, sign * pick[1]))
    _require(_delta(drop, [.415, drop_y, pick[2]+.028]) <= 1e-6,
             "invalid pinch drop")
    # Bound every possible horizontal landing yaw on the LOW table, never the goal slot.
    reach = math.hypot(h/2, r)
    dest = {**source, "center": [*drop[:2], pick[2]], "half_extents_or_radius_height": [reach, reach, r]}
    return source, dest, held


class _Grip(NamedTuple):
    held_gap_mm: float
    low: float
    high: float

    def check(self, gap):
        _require(self.low <= gap <= self.high and abs(gap - self.held_gap_mm) <= 4.,
                 "bottle slipped or jaw left hold band")


class FrontdeskMotion:
    def __init__(self, call, checkpoint, capture):
        self.call, self.checkpoint, self.capture = call, checkpoint, capture
        self._lock = asyncio.Lock()
        self._serial = self._stamp = None
        self._jaw_stamp = {}

    async def joints(self) -> list[float]:
        sample = (await self.call("joints", action="info"))["sample"]
        age, serial = sample["reception_age_seconds"], sample["accid"]
        _require(sample["connected"] is True and sample["available"] is True
                 and sample["sample_status"] == "recently_received" and _number(age)
                 and 0 <= age <= .75 and isinstance(serial, str) and serial
                 and self._serial in (None, serial), "stale or changed joint source")
        data = sample["data"]
        stamp = data["robot_timestamp"]
        _require(_number(stamp) and stamp >= 0 and data["position_unit"] == "rad",
                 "invalid joint feedback")
        now = time.monotonic()
        if self._stamp is None or stamp > self._stamp:
            self._stamp, self._stamp_at = stamp, now - age
        _require(stamp == self._stamp and now - self._stamp_at <= .75, "frozen joint feedback")
        self._serial = serial
        q, names = _vector(data["q"]), data["names"]
        if names == []:
            return q.copy()
        _require(isinstance(names, list) and sorted(names) == sorted(_JOINTS), "unknown joint order")
        return [q[names.index(name)] for name in _JOINTS]

    def _abort(self, kind, result):
        self._telemetry["safety_aborts"].append({
            "kind": kind, "closest_pair": result.get("closest_pair"),
            "min_clearance_m": result.get("min_clearance_m"),
        })
        if kind == "hard_latch":
            self._telemetry["hard_latch"] = True
        raise RuntimeError(f"safety guard: {kind}")

    async def _status(self, action="status", **args):
        status = await self.call("safety_guard", action=action, **args)
        if status["recovery"] == "hard_latch":
            self._abort("hard_latch", status.get("last_abort") or {})
        _require(status["recovery"] == "idle" and status["busy"] is False
                 and status["motion_uncertain"] is False and status["manual_unload_required"] is False
                 and status["intrusion"]["intruded"] is False and status["static_obstacles"]
                 and (self._dry or status["calibration_verified"] is True), "guard not ready")
        if self._objects is None:
            _require(isinstance(status["contactable"], list), "unknown scene")
            self._objects = deepcopy(status["contactable"])
            self._obstacles = status["static_obstacles"]
        _require(status["contactable"] == self._objects and status["holding"] == self._holding
                 and status["static_obstacles"] == self._obstacles, "unexpected safety scene")

    async def _scene(self, stage, **change):
        await self.checkpoint(stage)
        await self._status()
        if "objects" in change:
            self._objects = change["objects"]
            await self._status("set_contactable", **change)
        else:
            self._holding = change["holding"]
            await self._status("set_holding", **change)

    async def _check(self, path, **overlay):
        result = await self.call("safety_guard", action="check_safety", q_waypoints=path, **overlay)
        if result["safe"] is not True or result["kind"] != "safe":
            self._abort(result["kind"], result)
        scale = result["recommended_speed_scale"]
        _require(_number(scale) and 0 < scale <= 1, "invalid guard speed")
        force = result.get("max_gripper_force")
        _require(force is None or type(force) is int and force > 0, "invalid guard force")
        return scale, min(22, force or 22)

    async def _jaw(self, arm="left"):
        _require(arm in ("left", "right"), "invalid arm")
        state = await self.call("gripper", action="info", side=arm)
        age, data = state["reception_age_seconds"], state["data"]
        _require(state["available"] is True and state["side"] == arm and _number(age)
                 and 0 <= age <= .75, "stale gripper")
        stamp, jaw = data["vendor_timestamp_ms"], data[arm]
        _require(_number(stamp) and stamp > self._jaw_stamp.get(arm, -1) and stamp >= 0,
                 "frozen gripper feedback")
        self._jaw_stamp[arm] = stamp
        gap = jaw["opening_mm_estimate"]
        _require(_number(gap) and 0 <= gap <= 91 and _number(jaw["speed"]), "bad gripper gap")
        return state, gap, jaw["speed"]

    async def _idle(self, expected=None, arm="left", *, extracting=False):
        controller = await self.call("arm_control", action="info")
        jaw, gap, speed = await self._jaw(arm)
        _require(controller["state"] == jaw["state"] == "ready" and controller["motion_readiness"]["ready"] is True
                 and jaw["can_accept_motion"] is True and speed == 0, "motion owner not ready")
        if expected is None:
            # Only extraction can start with the jaw already set for the rake.
            rake = extracting and EXTRACT_JAW_BAND_MM[0] <= gap <= EXTRACT_JAW_BAND_MM[1]
            _require(gap <= 1 or 72. <= gap <= 86. or rake, "possibly loaded jaw")
        elif isinstance(expected, _Grip):
            expected.check(gap)
        else:
            tolerance = 3. if expected in (OPEN_MM, EXTRACT_JAW_MM) else 1.
            _require(abs(gap - expected) <= tolerance, "unexpected jaw gap")
        return gap

    async def _dispatch(self, stage, target, gap, *, arm="left", jaw_mm=None, hold_band_mm=None, max_rad_s=.25):
        # Never resend an uncertain request. The driver retains its owner through ACP delivery.
        await self._idle(gap, arm)
        measured = await self.joints()
        is_arm = jaw_mm is None
        tolerance = math.radians(2.2 if self._holding is not None else 1.)
        _require(_delta(measured, self._expected) <= tolerance, "joint drift")
        scale, force = await self._check([measured, target] if is_arm else [measured])
        if is_arm:
            duration = max(.5, _delta(measured, target) / (max_rad_s * scale))
            _require(duration <= 60, "unsafe duration")
            tool, args = "arm_control", dict(action="move", joint=target[:14], time=duration)
        else:
            speed = min(25, int(100 * scale))
            _require(speed > 0, "invalid jaw speed")
            tool, args = "gripper", dict(side=arm, opening_mm=jaw_mm, speed=speed, force=force)
            if hold_band_mm is not None:
                args["hold_band_mm"] = hold_band_mm
            elif jaw_mm == OPEN_MM:
                # Let the driver verify a stable quantized opening, not a grasp.
                args["hold_band_mm"] = OPEN_BAND_MM
            elif jaw_mm == EXTRACT_JAW_MM:
                args["hold_band_mm"] = EXTRACT_JAW_BAND_MM
        await self.checkpoint(stage)
        await self._status()
        reply = await self.call(tool, **args)
        action_id = reply["action_id"]
        _require(isinstance(action_id, str) and action_id and action_id not in self._ids
                 and reply["completion_protocol"] == "acp"
                 and reply["motion_sent"] is True and reply["state"] == "moving", "unconfirmed admission")
        self._ids.add(action_id)
        if is_arm:
            _require(reply["status"] == "accepted" and reply["action"] == "move", "MoveJ not accepted")
        else:
            _require(reply["target_opening_mm"] == jaw_mm and reply["side"] == arm, "wrong jaw command")
        deadline = time.monotonic() + (duration + 25 if is_arm else 40)
        while time.monotonic() < deadline:
            await self._status()
            if is_arm:
                info = await self.call(tool, action="info")
            else:
                info, actual, speed = await self._jaw(arm)
            motion = info["motion"]
            _require(motion and motion["action_id"] == action_id, "motion identity changed")
            if info["state"] == "ready":
                verified = "arrival_verified" if is_arm else "target_opening_verified"
                _require(motion["status"] == "completed" and motion[verified] is True
                         and motion["callback_delivered"] is True and motion["vendor_acknowledged"] is True
                         and motion["motion_sent"] is True and motion["motion_may_continue"] is False,
                         "unverified completion")
                if is_arm:
                    before = self._stamp
                    _require(_delta(await self.joints(), target) <= tolerance
                             and self._stamp > before, "unconfirmed arrival")
                    self._expected = target
                else:
                    _require(motion["target_opening_mm"] == jaw_mm and motion["side"] == arm
                             and speed == 0, "unconfirmed jaw stop")
                    if hold_band_mm is not None:
                        _require(hold_band_mm[0] <= actual <= hold_band_mm[1], "jaw outside hold band")
                        return _Grip(actual, *hold_band_mm)
                    _require(abs(actual - jaw_mm) <= 3., "jaw missed target opening")
                return
            _require(info["state"] in ("moving", "reporting"), "motion blocked")
            await asyncio.sleep(.15)
            if is_arm and isinstance(gap, _Grip):
                _, actual, speed = await self._jaw(arm)
                _require(speed == 0, "jaw moving during carry")
                gap.check(actual)
        raise TimeoutError("motion completion not confirmed")

    @asynccontextmanager
    async def _session(self, dry_run, telemetry):
        _require(not self._lock.locked(), "transfer already active")
        _require(type(dry_run) is bool, "invalid execution flags")
        _require(not telemetry.get("operator_required") and not telemetry.get("hard_latch")
                 and telemetry.setdefault("safety_aborts", []) == [], "previous transfer unresolved")
        async with self._lock:
            self._telemetry, self._dry = telemetry, dry_run
            self._objects = self._holding = None
            self._ids = set()
            try:
                yield
            except Exception:
                if not telemetry["safety_aborts"]:
                    telemetry["safety_aborts"].append({"kind": "motion_interlock",
                                                       "closest_pair": None, "min_clearance_m": None})
                raise

    async def _preflight(self, steps, *, source=None, dest=None, held=None, arm="left"):
        _require(arm in ("left", "right"), "invalid arm")
        parked = slice(7, 14) if arm == "left" else slice(0, 7)
        await self._status()
        if source is not None:
            _require(all(o["name"] != source["name"] for o in self._objects), "conflicting payload")
        self._expected = previous = await self.joints()
        # Overlay-only checks keep the live scene unchanged until every segment passes.
        for index, step in enumerate(steps):
            stage, path = step["action"], step.get("q_waypoints", [])
            if stage in ("verify_grasp", "release"):
                _require(not path and "via_waypoints" not in step, "unexpected motion")
                continue
            _require(isinstance(path, list) and 2 <= len(path) <= 64, "invalid waypoint count")
            if index == 0:
                home = _vector(path[0])
            for i, q in enumerate(path):
                _require(_vector(q)[parked] == home[parked] and q[14:] == home[14:],
                         "unexpected parked arm or head change")
                _require(not i or _delta(path[i - 1], q) <= .080001, "oversized waypoint step")
            if index == 0:
                _require(_delta(previous, home) <= math.radians(1), "wrong start pose")
                path[0] = previous
            else:
                _require(previous == path[0], "discontinuous trajectory")
            if source is None:
                overlay = {}  # The closed-jaw rake has no payload or contact exemptions.
            elif stage in ("pre_grasp", "grasp"):
                overlay = {"objects": [source]}
            elif stage in ("retreat", "home"):
                overlay = {"objects": [dest]}
            else:
                overlay = {"holding": held}
            await self._check(path, **overlay)
            # MoveJ interpolates in joint space, not along the dense Cartesian IK path.
            # Keep exactly the checked targets on our private copy for dispatch.
            targets = step.setdefault("via_waypoints", [path[-1]])
            _require(isinstance(targets, list) and 1 <= len(targets) <= 3 and targets[-1] == path[-1],
                     "invalid MoveJ targets")
            remaining = iter(path[1:])
            for target in targets:
                _require(_vector(target) in remaining, "MoveJ targets must follow dense path order")
                await self._check([previous, target], **overlay)
                previous = target
        _require(previous == home, "missing home return")
        await self._status()
        return await self._idle(arm=arm, extracting=source is None)

    async def execute_extract(self, solution: dict, *, dry_run: bool, telemetry: dict) -> None:
        async with self._session(dry_run, telemetry):
            solution = deepcopy(solution)
            arm = _arm(solution)
            strategy = solution.get("extract_strategy", "rake")
            steps = solution.get("extract_plan")
            _require(solution.get("mode") == "extract" and strategy in ("rake", "pinch")
                     and isinstance(steps, list) and all(isinstance(s, dict) for s in steps)
                     and tuple(s.get("action") for s in steps) == (
                         _PINCH_EXTRACT if strategy == "pinch" else _EXTRACT), "invalid extraction sequence")
            if strategy == "pinch":
                source, dest, held = _pinch_payload(solution, steps)
                await self._carry(steps, source, dest, held, arm=arm, pinch_yaw=solution["bottle_yaw_rad"])
                return
            gap = await self._preflight(steps, arm=arm)
            if dry_run:
                return
            telemetry["operator_required"] = True
            if not EXTRACT_JAW_BAND_MM[0] <= gap <= EXTRACT_JAW_BAND_MM[1]:
                await self._dispatch("extract_entry", None, gap, arm=arm, jaw_mm=EXTRACT_JAW_MM)
            for step in steps:
                stage = step["action"]
                speed = .16 if stage in ("extract_engage", "extract_pull") else .25
                for target in step["via_waypoints"]:
                    await self._dispatch(stage, target, EXTRACT_JAW_MM, arm=arm, max_rad_s=speed)
            await self._dispatch("home", None, EXTRACT_JAW_MM, arm=arm, jaw_mm=OPEN_MM)
            await self._idle(OPEN_MM, arm)
            await self.capture("extract")
            telemetry["operator_required"] = False

    async def execute(self, solution: dict, *, dry_run: bool, telemetry: dict,
                      reverse: bool = False) -> None:
        _require(type(reverse) is bool, "invalid execution flags")
        async with self._session(dry_run, telemetry):
            await self._transfer(deepcopy(solution), reverse)

    async def _transfer(self, solution, reverse):
        arm = _arm(solution)
        surface = solution.get("place_surface", "upper")
        _require(surface == "upper" or surface == "low" and not reverse, "invalid placement surface")
        pose_type = solution.get("pose_type", "upright")
        _require(pose_type == "upright" or pose_type == "fallen" and not reverse, "invalid transfer pose")
        steps = solution["reverse" if reverse else "plan"]
        corridor = _REVERSE if reverse else _LOW_PLACE if surface == "low" else _FORWARD
        stages = ("pre_grasp", "grasp", "verify_grasp", *corridor, "lower_place",
                  "release", "retreat", "home")
        _require(tuple(s["action"] for s in steps) == stages, "invalid transfer sequence")
        held = solution["held_object"]
        contact = {"approach_speed_scale": .35, "max_gripper_force": 40, **solution["contactable_object"]}
        pick, place = _vector(solution["target_pose"], 3), _vector(solution["place_pose"], 3)
        bounds = contact["half_extents_or_radius_height"]
        if pose_type == "fallen":
            hx, hy, hz = _vector(bounds, 3)
            radius, half = _vector([held["radius"], held["half_length"]], 2)
            height = 2 * half
            _require(abs(hz - radius) <= 1e-6 and all(radius - 1e-6 <= d <= half + radius + 1e-4
                                                     for d in (hx, hy)), "invalid fallen bottle box")
        else:
            radius, height = _vector(bounds, 2)
        _require(held["arm"] == arm and held["shape"] == "cylinder" and contact["center"] == pick
                 and .026 <= radius <= .036 and held["radius"] == radius
                 and .155 <= height <= .245 and held["half_length"] == height / 2
                 and held["axis_in_tcp"] == [1, 0, 0] and held["offset_in_tcp"] == [0, 0, -.041],
                 "inconsistent payload")
        source, dest = ({**contact, "center": p} for p in ((place, pick) if reverse else (pick, place)))
        if pose_type == "fallen":
            dest["half_extents_or_radius_height"] = [radius, height]
        await self._carry(steps, source, dest, held, arm=arm, reverse=reverse)

    async def _carry(self, steps, source, dest, held, *, arm="left", reverse=False, pinch_yaw=None):
        diameter_mm = held["radius"] * 2000
        # Allow soft PET to compress, but keep a free-air close 4 mm below the hold band.
        close_mm = max(18., round(diameter_mm - 38., 1))
        hold_band_mm = [max(22., round(diameter_mm - 34., 1)), round(diameter_mm + 4., 1)]
        initial = await self._preflight(steps, source=source, dest=dest, held=held, arm=arm)
        if pinch_yaw is not None:
            _require(OPEN_BAND_MM[0] <= initial <= OPEN_BAND_MM[1], "pinch requires open jaw")
            frame = await self.capture("pinch_clearance")
            _check_pinch_space(frame, source["center"], pinch_yaw, held["radius"])
        base = self._objects
        if self._dry:
            return

        self._telemetry["operator_required"] = True
        trajectory = self._telemetry["gripper_trajectory"] = {
            "hold_band_mm": hold_band_mm, "lift_samples": [], "released_at_end": False}
        await self._scene("pre_grasp", objects=base + [source])
        gap = initial
        if initial <= 1:
            await self._dispatch("pre_grasp", None, 0, arm=arm, jaw_mm=OPEN_MM)
            gap = OPEN_MM
        for step in steps:
            stage = step["action"]
            if stage == "verify_grasp":
                await self.checkpoint(stage)
                await self._idle(gap, arm)
                await self._scene(stage, holding=held)
                await self._scene(stage, objects=base)
                await self.capture("grasp")
                continue
            if stage == "release":
                await self._dispatch(stage, None, gap, arm=arm, jaw_mm=OPEN_MM)
                await self._scene(stage, objects=base + [dest])
                await self._scene(stage, holding=None)
                gap = OPEN_MM
                continue
            for q in step["via_waypoints"]:
                await self._dispatch(stage, q, gap, arm=arm)
                if self._holding:
                    trajectory["lift_samples"].append(await self._idle(gap, arm) / 1000)
            if stage == "grasp":
                gap = await self._dispatch(stage, None, gap, arm=arm, jaw_mm=close_mm,
                                           hold_band_mm=hold_band_mm)
                trajectory["held_gap_mm"] = gap.held_gap_mm
            if stage == "align_slot" or stage == ("lift_above_counter" if reverse else "cross_to_place"):
                await self.capture("hover_marble")
        await self._idle(OPEN_MM, arm)
        await self._scene("home", objects=base)
        if pinch_yaw is not None:
            await self.capture("extract")
        trajectory["released_at_end"] = True
        self._telemetry["operator_required"] = False

    def _general_payload(self, plan):
        pick, place, source, dest, held = (plan.get(key) for key in (
            "pick", "place", "contactable_pick", "contactable_place", "held_object"))
        _require(all(isinstance(o, dict) for o in (pick, place, source, dest, held)),
                 "missing general payload")
        orientation = pick.get("orientation", "upright")
        _require(orientation in ("upright", "horizontal")
                 and place.get("orientation", "upright") in ("upright", "horizontal"),
                 "invalid object orientation")
        horizontal = orientation == "horizontal"
        r = pick.get("radius_m")
        length = pick.get("length_m" if horizontal else "height_m")
        _require(_number(r) and 20 < 2000 * r <= OPEN_MM and _number(length) and length > 0,
                 "unsupported jaw or object dimensions")
        axis = _vector(held.get("axis_in_tcp"), 3)
        norm = math.hypot(*axis)
        _require(held.get("arm") == plan["arm"] and held.get("shape") == "cylinder"
                 and held.get("radius") == r and held.get("half_length") == length/2
                 and 1. - 1e-6 <= norm <= 1. + 1e-6
                 and _vector(held.get("offset_in_tcp"), 3) == [0., 0., -.041],
                 "inconsistent held object")
        # Driver requires a tighter 1e-8 unit tolerance, including for pitched grasps.
        held = {**held, "axis_in_tcp": [v/norm for v in axis]}
        name = source.get("name")
        _require(isinstance(name, str) and name.strip() and name == dest.get("name"),
                 "inconsistent contact name")
        for obj, pose, default_yaw in ((source, pick, None), (dest, place, pick.get("yaw_rad", 0.))):
            shape = [r, length]
            if pose.get("orientation", "upright") == "horizontal":
                yaw = pose.get("yaw_rad", default_yaw)
                _require(_number(yaw), "invalid horizontal yaw")
                c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
                shape = [c*length/2 + s*r, s*length/2 + c*r, r]
            scale = obj.setdefault("approach_speed_scale", .35)
            force = obj.setdefault("max_gripper_force", 40)
            dims = _vector(obj.get("half_extents_or_radius_height"), len(shape))
            _require(_vector(obj.get("center"), 3) == _vector(pose.get("center_m"), 3)
                     and _delta(dims, shape) <= 1e-6 and _number(scale) and 0 < scale <= .35
                     and type(force) is int and 0 < force <= 40, "inconsistent contactable object")
        return source, dest, held

    async def execute_general(self, plan: dict, *, dry_run: bool, telemetry: dict) -> None:
        """Admit the entire plan before making any change to the scene or robot."""
        async with self._session(dry_run, telemetry):
            plan = deepcopy(plan)
            _require(isinstance(plan, dict) and plan.get("ok") is True and "arm" in plan,
                     "invalid general plan")
            arm = _arm(plan)
            source, dest, held = self._general_payload(plan)
            steps = plan.get("steps")
            _require(isinstance(steps, list) and all(isinstance(s, dict) for s in steps),
                     "invalid general steps")
            actions = [s.get("action") for s in steps]
            phases = [a for i, a in enumerate(actions) if not i or actions[i-1] != a]
            _require(phases == ["approach", "grasp", "carry", "retreat"] and actions.count("grasp") == 1,
                     "invalid general sequence")
            wrist = 5 if arm == "left" else 12
            for step in steps:
                path = step.get("q_waypoints")
                _require(isinstance(path, list) and 2 <= len(path) <= 64 and "via_waypoints" in step,
                         "invalid general waypoints")
                for i, q in enumerate(path):
                    _vector(q)
                    _require(abs(q[wrist]) + abs(q[wrist+1]) <= 1.45 + 1e-9
                             and (not i or _delta(path[i-1], q) <= .075000001), "unsafe general waypoint")
            # Use the existing preflight overlays, continuity, parked joints and Home checks.
            mapped = [dict(s, action="pre_grasp") if s["action"] == "approach" else s for s in steps]
            gap = await self._preflight(mapped, source=source, dest=dest, held=held, arm=arm)
            if dry_run:
                return

            diameter = 2000 * held["radius"]
            close = max(16., round(diameter - 40., 1))
            band = [max(20., round(diameter - 36., 1)), round(diameter + 6., 1)]
            trajectory = telemetry["gripper_trajectory"] = {
                "hold_band_mm": band, "lift_samples": [], "released_at_end": False}
            base = self._objects
            telemetry["operator_required"] = True
            await self._scene("approach", objects=base + [source])
            if gap < OPEN_BAND_MM[0]:
                await self._dispatch("approach", None, gap, arm=arm, jaw_mm=OPEN_MM)
                gap = await self._idle(OPEN_MM, arm)
            last_carry = actions.index("retreat") - 1
            for i, step in enumerate(steps):
                stage = step["action"]
                for q in step["via_waypoints"]:
                    await self._dispatch(stage, q, gap, arm=arm)
                    if stage == "carry":
                        trajectory["lift_samples"].append(await self._idle(gap, arm) / 1000)
                if stage == "grasp":
                    grip = await self._dispatch(stage, None, gap, arm=arm, jaw_mm=close, hold_band_mm=band)
                    # Large objects can have a hold band overlapping the open band.
                    _require(grip.held_gap_mm < gap, "jaw did not close")
                    gap = grip
                    trajectory["held_gap_mm"] = grip.held_gap_mm
                    await self._idle(gap, arm)
                    await self._scene("verify_grasp", holding=held)
                    await self._scene("verify_grasp", objects=base)
                elif i == last_carry:
                    await self._dispatch("release", None, gap, arm=arm, jaw_mm=OPEN_MM)
                    # A width in the open band alone does not prove a large payload was released.
                    before = max(gap.held_gap_mm, 1000 * trajectory["lift_samples"][-1])
                    _require(await self._idle(OPEN_MM, arm) > before, "jaw did not open")
                    await self._scene("release", objects=base + [dest])
                    await self._scene("release", holding=None)
                    gap = OPEN_MM
            await self._idle(OPEN_MM, arm)
            await self._scene("home", objects=base)
            trajectory["released_at_end"] = True
            telemetry["operator_required"] = False
