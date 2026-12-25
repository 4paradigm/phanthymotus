"""One supervised Shanghai desk run; the native runtime owns concurrency and lifetime."""
from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
import tempfile
import time
import uuid
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .frontdesk_frames import Frame, FrameProvider, camera_frame
from .frontdesk_motion import FrontdeskMotion
from .judge import AutoJudge, VLMJudgeResult
from .ledger import Episode, Verdict
from .reflector import RSIReflector
from .runtime import MCPError, _latched

SOLVERS = {"perception": "tron2_bottle_locator", "control": "tron2_bottle_grasp"}
TASK = "shanghai_frontdesk"
DIMENSIONS = ("bottle_height_m", "bottle_radius_m")
TARGET_FIELDS = (*DIMENSIONS, "target_pose", "place_pose")


class Scene(BaseModel):
    """Only geometry/camera data and bounded budgets, never safety or device overrides."""
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    table_z_m: float = -.440
    upper_z_m: float = -.175
    overhang_x_m: float = .560
    overhang_bottom_z_m: float = -.191
    slots_xy_m: list[list[float]] = Field(default=[[.63, .20], [.64, .105], [.64, .01], [.63, -.08]],
                                          min_length=1, max_length=12)
    calibration: dict | None = None
    batch_size: int = Field(default=1, ge=1, le=20)
    max_iterations: int = Field(default=10, ge=1, le=20)


class EndRun(Exception):
    """Cooperative stop. Native orchestration still rolls back an unfinished trial."""


class FrontdeskRunner:
    def __init__(self, runtime, *, mode, dry_run, confirm_operator_present, max_episodes, scene_config):
        if (mode not in ("single", "deliver_all", "tidy_under_desk", "rsi_evolve") or type(dry_run) is not bool
                or type(confirm_operator_present) is not bool or not (dry_run or confirm_operator_present)
                or type(max_episodes) is not int or not 1 <= max_episodes <= 20):
            raise ValueError("invalid run or missing operator confirmation")
        config = Scene.model_validate({} if scene_config is None else scene_config)
        tidy = mode == "tidy_under_desk"
        if tidy and "slots_xy_m" not in config.model_fields_set:
            config.slots_xy_m = [[.58, y] for y in (.20, .12, .04, -.04, -.12, -.20)]
        x_min, x_max = (.45, .66) if tidy else (.3, .7)
        if (not -1 < config.table_z_m < config.overhang_bottom_z_m < config.upper_z_m < 1
                or not .3 <= config.overhang_x_m <= .65
                or any(len(p) != 2 or not (x_min <= p[0] <= x_max and -.3 <= p[1] <= .3) for p in config.slots_xy_m)):
            raise ValueError("invalid scene")
        self.runtime, self.loader, self.ledger = runtime, runtime.loader, runtime.ledger
        self.mode, self.dry_run, self.env = mode, dry_run, runtime.frontdesk_env
        self.limit = 1 if mode == "single" or dry_run else max_episodes
        self.config = config
        self.geometry = config.model_dump(exclude={"slots_xy_m", "batch_size", "max_iterations", "calibration"})
        if tidy:
            self.geometry["place_surface"] = "low"
        self.calibration = config.calibration or json.loads(os.environ.get("RSI_FRONTDESK_CALIBRATION", "null"))
        self.frames: FrameProvider = runtime.frame_provider or camera_frame
        self.frame_root = Path(os.environ.get("RSI_FRAME_ROOT", runtime.root.parent))
        self.run_id = uuid.uuid4().hex
        self.task = self.loop = self.last_error = self.episode = None
        self.completed, self.stage = 0, "starting"
        self.stop_requested = self.operator_required = False
        self.reserved, self.events, self.versions = [], [], {}
        self.motion = FrontdeskMotion(self._driver, self._checkpoint, self._capture)

    def summary(self):
        return dict(run_id=self.run_id, mode=self.mode, dry_run=self.dry_run, episodes_completed=self.completed,
                    current_stage=self.stage, stop_requested=self.stop_requested, last_error=self.last_error,
                    last_episode_id=self.episode.episode_id if self.episode else None, events=self.events[-12:])

    async def prepare(self):
        devices = self.runtime._devices()
        if devices["offline_guard"] or devices["safety_guard"] != [self.runtime._guard_id]:
            raise RuntimeError("missing, changed or offline safety guard")
        try:
            self.ids = {k: self.loader.binding(k) for k in ("safety_guard", *SOLVERS)}
            self.endpoints = {k: self.loader.endpoint(mid) for k, mid in self.ids.items()}
            if self.env == "real" and not self.dry_run:
                schema = self.loader.input_schema(self.ids["safety_guard"], "gripper")
                if "hold_band_mm" not in schema.get("properties", {}):
                    raise RuntimeError("driver must advertise gripper hold_band_mm before motion")
            await self._check_idle()
            for kind, name in SOLVERS.items():
                self.versions[kind] = await self.loader.active_version(self.ids[kind], name)
        except (ValueError, MCPError, EndRun) as exc:
            raise RuntimeError("frontdesk MCP binding unavailable or not ready") from exc
        if self.mode == "rsi_evolve":
            from .frontdesk_evolution import FrontdeskEvolution
            self.loop = FrontdeskEvolution(self).build()

    def _pinned(self, kind):
        if (self.loader.binding(kind) != self.ids[kind]
                or self.loader.endpoint(self.ids[kind]) != self.endpoints[kind]
                or kind == "safety_guard" and self.runtime._devices()["offline_guard"]):
            raise MCPError("MCP binding changed")
        return self.ids[kind]

    async def _trace(self, name, fn, *args, **kwargs):
        start, error = time.monotonic(), None
        try:
            return await fn(*args, **kwargs)
        except (Exception, asyncio.CancelledError) as exc:
            error = type(exc).__name__
            raise
        finally:
            if self.episode:
                self.episode.trace.append(dict(kind="tool", name=name, error=error,
                                               latency_ms=(time.monotonic()-start)*1000))

    async def _driver(self, tool, **args):
        # No arbitrary solver-supplied MCP names, device IDs, URLs or actuator arguments.
        action = args.get("action", "command")
        if action not in ("info", "status", "check_safety"):
            # An already admitted jaw command must finish updating the guard.
            # A stop never admits another motor call, not even to open the jaw.
            sync_payload = (tool == "safety_guard" and action in ("set_holding", "set_contactable")
                            and self.stage in ("verify_grasp", "release"))
            if self.dry_run or self.stop_requested and not sync_payload:
                raise EndRun("stopped")
            self.telemetry["mutated"] = True
        result = await self._trace(f"{tool}.{action}", self.loader.request, self._pinned("safety_guard"),
                                   tool, **args)
        if tool == "joints" and self.env == "real" and not self.dry_run:
            if result["sample"]["accid"] != "DACH_TRON2A_379":
                raise RuntimeError("unexpected Shanghai robot identity")
        if tool == "safety_guard" and action != "check_safety" and _latched(result) is not False:
            if self.episode:
                self.operator_required = True
                self.telemetry["hard_latch"] = _latched(result) is True
            raise RuntimeError("safety guard latched or unavailable")
        return result

    async def _check_idle(self):
        status = await self._driver("safety_guard", action="status")
        if (status.get("holding") is not None or not isinstance(status.get("intrusion"), dict)
                or status["intrusion"].get("intruded") is not False
                or not self.dry_run and status.get("calibration_verified") is not True):
            raise RuntimeError("guard loaded, intruded or scene not verified")

    async def _checkpoint(self, stage):
        if self.stop_requested and stage not in ("verify_grasp", "release"):
            raise EndRun("stopped")
        self.stage = stage
        if self.episode:
            stages = self.telemetry["stages"]
            if not stages or stages[-1] != stage:
                stages.append(stage)

    async def _capture(self, label) -> Frame:
        await self._checkpoint(label)
        result = self.frames(label)
        frame = await result if inspect.isawaitable(result) else result
        frame.validate()
        key = self.prefix + label
        if label in ("extract", "post_extract") and key in self.images:
            key += "_2"
        self.images[key] = frame.jpeg
        return frame

    async def _solve(self, kind, inputs, **extra):
        reply = await self._trace(SOLVERS[kind], self.loader.run, self._pinned(kind), SOLVERS[kind],
                                  inputs=inputs, **extra)
        if reply["version"] != self.versions[kind] or not isinstance(reply["result"], dict):
            raise MCPError("solver changed during evaluation")
        return reply["result"]

    async def _scan(self, frame, **options):
        calibration = frame.calibration or self.calibration
        if not calibration:
            raise ValueError("camera calibration required")
        # Both containers mount this volume. Never pass an HTTP-provided path to Perception.
        self.frame_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.frame_root, prefix="rsi-frame-") as tmp:
            jpeg = Path(tmp) / "head.jpg"
            jpeg.write_bytes(frame.jpeg)
            paths = {"path": str(jpeg)}
            if frame.depth is not None:
                depth = jpeg.with_suffix(".npy")
                depth.write_bytes(frame.depth)
                paths["depth_path"] = str(depth)
            inputs = dict(self.geometry, slots_xy_m=self.config.slots_xy_m,
                          reserved_slots_xy_m=self.reserved, **options)
            return await self._solve("perception", inputs, frame=paths, calibration=calibration)

    async def _plan(self, *, reverse=False):
        await self._checkpoint("reverse_plan" if reverse else "plan")
        q = await self.motion.joints()
        if self.env == "real" and not self.dry_run:
            # arm_control.info identifies Home by digest only. Use the same read-only
            # deployment mount; do not reset blindly or call an arbitrary start Home.
            home = (await self._driver("arm_control", action="info"))["home"]
            path = os.environ.get("RSI_FRONTDESK_HOME_FILE", "/config/tron2/home.json")
            with open(path, "rb") as f:
                raw = f.read(16385)
            if (len(raw) > 16384 or home.get("configured") is not True
                    or home.get("pose_sha256") != sha256(raw).hexdigest()):
                raise RuntimeError("unconfirmed driver Home")
            pose = json.loads(raw)
            if (pose["accid"] != "DACH_TRON2A_379" or len(pose["target_q"]) != 14
                    or not all(abs(a-b) <= math.radians(1) for a, b in zip(q[:14], pose["target_q"]))):
                raise RuntimeError("operator must start at verified Home")
            q[:14] = pose["target_q"]
        plan = await self._solve("control", dict(self.geometry, **self.target, q_start=q))
        arm = self.target.get("arm", "left")
        if (any(plan.get(k) != self.target[k] for k in TARGET_FIELDS)
                or plan.get("arm", "left") != arm
                or plan.get("place_surface", "upper") != self.geometry.get("place_surface", "upper")):
            raise ValueError("solver changed target, arm or surface")
        pose = self.target.get("pose_type", "upright")
        if (plan.get("pose_type", "upright") != pose
                or pose == "fallen" and plan.get("bottle_yaw_rad") != self.target["bottle_yaw_rad"]):
            raise ValueError("solver changed bottle orientation")
        if plan.get("mode") != "extract" or "held_object" in plan:
            held = plan["held_object"]
            if (held["arm"] != arm or held["half_length"] != self.target["bottle_height_m"]/2
                    or held["radius"] != self.target["bottle_radius_m"]):
                raise ValueError("solver changed payload")
        if self.raised_pull and not reverse:
            # Older left-only planners may accept this target but pull through its neighbor.
            min_z = self.target["target_pose"][2] + .057 - 1e-6
            if not all(plan["plan"][i]["center"][2] >= min_z for i in (3, 4)):
                raise ValueError("insufficient lift over clutter")
        return plan

    async def _transfer(self, reverse=False):
        plan = await self._plan(reverse=reverse)
        if plan.get("mode", "transfer") != "transfer":
            raise ValueError("unexpected transfer mode")
        await self._checkpoint("preflight")
        await self.motion.execute(plan, dry_run=self.dry_run, telemetry=self.telemetry, reverse=reverse)
        await self._check_idle()
        if self.dry_run:
            self.telemetry["preflight_passed"] = True
            return self._failed("dry_run")
        end = await self._capture("post_place")
        goal = self.target["target_pose" if reverse else "place_pose"]
        diameter = 2*self.target["bottle_radius_m"]

        async def visual(start_frames, end_frames, spec):
            result = await self._scan(end, mode="verify", verify_pose=goal,
                                      **{k: self.target[k] for k in DIMENSIONS})
            self.telemetry["post_place"] = result
            pose = result.get("target_pose")
            on_target = (result.get("status") == "verified" and isinstance(pose, list)
                         and len(pose) == 3 and math.dist(pose, goal) <= .025)
            return VLMJudgeResult(result.get("upright") is True, on_target, False, "head: calibrated upright fit")

        held_low_mm = max(22., round(diameter * 1000 - 34., 1))
        held_high_mm = round(diameter * 1000 + 4., 1)
        judge = AutoJudge(visual, held_band=(held_low_mm / 1000, held_high_mm / 1000))
        return await judge.judge(telemetry_summary=self.telemetry, stage_reached=self.stage,
                                 start_frames={"pre_grasp": self.images[self.prefix+"pre_grasp"]},
                                 end_frames={"post_place": end.jpeg}, task_spec={"target_pose": goal},
                                 cycle_time_s=time.monotonic()-self.clock)

    def _failed(self, tag):
        return Verdict(False, self.stage, tag, time.monotonic()-self.clock)

    def _select_target(self, detection):
        if detection.get("status") in ("no_target", "no_slot", "blocked"):
            return self._failed(detection["status"])
        pose = detection.get("pose_type", "upright")
        arm = detection.get("arm", "left")
        if (arm not in ("left", "right") or pose not in ("upright", "fallen")
                or detection.get("status") not in (None, "ok")
                or detection.get("place_surface", "upper") != self.geometry.get("place_surface", "upper")
                or not all(detection.get(key) is True for key in ("reachable", "isolated", "clearance_ok"))
                or detection.get("table_z_m") != self.geometry["table_z_m"]):
            return self._failed("localization_error")
        if not self.runtime.frontdesk_params[1] <= detection["confidence"] <= 1:
            return self._failed("low_confidence")
        self.target = {k: detection[k] for k in TARGET_FIELDS}
        self.raised_pull = detection.get("needs_raised_pull", False)
        if arm == "right":
            self.target["arm"] = arm
        for key in ("pose_type", "bottle_yaw_rad"):
            if key in detection:
                self.target[key] = detection[key]
        if pose == "fallen":
            yaw = detection.get("bottle_yaw_rad")
            if (type(yaw) not in (float, int) or not math.isfinite(yaw)
                    or not isinstance(detection.get("needs_extract"), bool)):
                return self._failed("localization_error")
            if (hook_y := detection.get("hook_y_m")) is not None:
                lo, hi = (-.02, .24) if arm == "left" else (-.24, .02)
                if type(hook_y) not in (float, int) or not lo <= hook_y <= hi or not math.isfinite(hook_y):
                    return self._failed("localization_error")
                self.target["hook_y_m"] = float(hook_y)
        xy = self.target["place_pose"][:2]
        excluded = self.reserved + detection["occupied_slots"] + detection["unknown_slots"]
        # A low row has 80 mm pitch. Keep adjacent reservations usable.
        tidy = self.mode == "tidy_under_desk"
        spacing = .075 if tidy else .09
        if (xy not in self.config.slots_xy_m or any(math.dist(xy, slot) < spacing for slot in excluded)
                or tidy and math.dist(xy, self.target["target_pose"][:2]) < .085):
            return self._failed("no_slot")

    async def _attempt(self):
        await self._check_idle()
        # Every extraction ends at Home. Never reuse its target or a previous free-slot decision.
        for attempt in range(3):
            head = await self._capture("post_extract" if attempt else "pre_grasp")
            await self._checkpoint("locate")
            detection = await self._scan(head)
            await self._check_idle()
            if attempt:
                self.telemetry.setdefault("post_extract_detections", []).append(detection)
            else:
                self.telemetry["detection"] = detection
            failure = self._select_target(detection)
            if failure is not None:
                return failure
            if not (detection.get("pose_type") == "fallen" and detection.get("needs_extract") is True):
                break
            if attempt == 2:
                return self._failed("extract_incomplete")
            plan = await self._plan()
            if plan.get("mode") != "extract":
                raise ValueError("expected extraction plan")
            await self._checkpoint("preflight")
            await self.motion.execute_extract(plan, dry_run=self.dry_run, telemetry=self.telemetry)
            await self._check_idle()
            if self.dry_run:
                self.telemetry["preflight_passed"] = True
                return self._failed("dry_run")
        verdict = await self._transfer()
        if verdict.success and self.mode in ("deliver_all", "tidy_under_desk"):
            self.reserved.append(self.target["place_pose"][:2])
        return verdict

    def _fault(self, exc):
        t = self.telemetry
        tag = ("hard_latch" if t.get("hard_latch") else "stopped" if isinstance(exc, EndRun)
               else "safety_abort" if t["safety_aborts"] else "execution_error")
        if t.get("hard_latch") and not t["safety_aborts"]:
            t["safety_aborts"].append(dict(kind=tag, closest_pair=None, min_clearance_m=None))
        t["error"] = type(exc).__name__
        self.last_error = f"{self.stage}: {tag} ({type(exc).__name__})"
        return self._failed(tag)

    async def episode_once(self, iteration=1, candidate=None):
        if self.completed >= self.limit or self.stop_requested:
            raise EndRun("stopped" if self.stop_requested else "max_episodes")
        self.clock, self.prefix, self.images = time.monotonic(), "", {}
        self.last_error = None
        now = time.time()
        params, confidence = self.runtime.frontdesk_params
        versions = {"l2_params": params, "l3_solver": self.version_tag}
        self.telemetry = dict(safety_aborts=[], stages=[], dry_run=self.dry_run, mutated=False,
                              solvers=self.versions.copy(), min_confidence=confidence, scene=self.profile())
        self.episode = e = Episode(f"{self.run_id}-{self.completed+1}", TASK + ("_preflight" if self.dry_run else ""),
                                   f"{self.run_id}:{iteration}", "l3_solver", versions, self.env, now, now,
                                   self.telemetry, self._failed("interrupted"))
        try:
            e.verdict = await self._attempt()
        except (Exception, asyncio.CancelledError) as exc:
            e.verdict = self._fault(exc)
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            e.ended_at = max(e.started_at, time.time())
            if not e.verdict.success and (self.telemetry["mutated"] or e.latched):
                self.operator_required = True
            self.ledger.save(e, self.images)
            self.completed += 1
        tag = e.verdict.failure_tag
        if tag in ("no_target", "no_slot", "blocked", "stopped"):
            raise EndRun(tag)
        if tag and tag != "dry_run":
            self.last_error = self.last_error or tag
            if not self.dry_run:
                # Flatten Counter instances before the ledger recursively copies dataclasses.
                self.telemetry["diagnosis"] = json.loads(json.dumps(RSIReflector.diagnose([e])))
                self.ledger.save(e)
        return e

    async def return_bottle(self, xy):
        """Reobserve both the destination and the source before a guarded return."""
        if self.target.get("pose_type") == "fallen" or self.mode == "tidy_under_desk":
            return False  # Only upright transfers to the upper counter support reversal.
        e = self.episode
        self.clock, self.prefix = time.monotonic(), "return_"
        self.telemetry = e.telemetry_summary["return"] = dict(safety_aborts=[], stages=[], mutated=False)
        try:
            await self._check_idle()
            head = await self._capture("pre_grasp")
            low, high = self.target["target_pose"], self.target["place_pose"]
            if tuple(low[:2]) != xy:
                raise ValueError("reset target changed")
            result = await self._scan(head, mode="verify", verify_pose=high, return_xy_m=list(xy),
                                      **{k: self.target[k] for k in DIMENSIONS})
            self.telemetry["detection"] = result
            if (result.get("return_free") is not True or result.get("upright") is not True
                    or math.dist(high, result["target_pose"]) > .025):
                raise RuntimeError("unconfirmed reverse route")
            self.target["place_pose"] = [*result["target_pose"][:2], high[2]]
            result = await self._transfer(reverse=True)
            self.telemetry["verified"] = result.success
            return result.success
        except (Exception, asyncio.CancelledError) as exc:
            self._fault(exc)
            raise
        finally:
            if self.telemetry.get("hard_latch"):
                e.telemetry_summary["hard_latch"] = True
            e.telemetry_summary["safety_aborts"].extend(self.telemetry["safety_aborts"])
            self.ledger.save(e, self.images)

    def profile(self, versions=None):
        # Simulation receipts are meaningful only for the same scene and immutable bundles.
        hashes = self.runtime.bundle_hashes(versions or self.versions, SOLVERS)
        return dict(self.geometry, slots_xy_m=self.config.slots_xy_m, bundle_sha256=hashes)

    async def run(self):
        self.version_tag = "+".join(self.versions.values())
        try:
            if self.loop:
                self.stage = (await self.loop.run()).reason
            else:
                while self.completed < self.limit:
                    e = await self.episode_once(self.completed+1)
                    if not e.verdict.success:
                        self.stage = e.verdict.failure_tag
                        return
                self.stage = "completed"
        except EndRun as end:
            self.stage = str(end)
