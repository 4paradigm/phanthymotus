"""Physical evidence is mandatory. A VLM may veto, never override it."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Awaitable, Callable, Mapping

from .ledger import Telemetry, Verdict, hard_latch


@dataclass(frozen=True)
class VLMJudgeResult:
    upright: bool
    on_target: bool
    knocked_over: bool
    evidence: str = ""


Frames = Mapping[str, object]
VLMJudge = Callable[[Frames, Frames, dict], Awaitable[VLMJudgeResult]]


class AutoJudge:
    def __init__(self, vlm_judge: VLMJudge, *, held_band: tuple[float, float]):
        low, high = held_band
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError("invalid held band")
        self.vlm_judge, self.held_band = vlm_judge, held_band

    async def judge(self, *, telemetry_summary: Telemetry, stage_reached: str,
                    start_frames: Frames, end_frames: Frames, task_spec: dict,
                    cycle_time_s: float, recovery_count: int = 0) -> Verdict:
        t = telemetry_summary
        gripper = t.get("gripper_trajectory") or {}
        lift = gripper.get("lift_samples", [])
        low, high = self.held_band
        held = isinstance(lift, list) and bool(lift) and all(
            type(sample) in (float, int) and low <= sample <= high for sample in lift)
        checks = {
            "hard_latch": not hard_latch(t),
            "safety_abort": t.get("safety_aborts") == [],
            "knocked_over": not t.get("knocked_over"),
            "out_of_bounds": not t.get("out_of_bounds"),
            "not_held": held,
            "stage_not_reached": bool(stage_reached) and stage_reached == task_spec.get("target_stage", "post_place"),
            "not_released": gripper.get("released_at_end") is True,
            "missing_frames": bool(start_frames and end_frames),
        }
        failures = [tag for tag, passed in checks.items() if not passed]
        evidence = {"physical_failures": failures, "held_band": list(self.held_band)}
        failure = failures[0] if failures else None
        if failure is None:
            try:
                visual = await self.vlm_judge(start_frames, end_frames, task_spec)
                if not isinstance(visual, VLMJudgeResult):
                    raise ValueError("invalid VLM judgment")
                evidence["visual"] = asdict(visual)
                if visual.knocked_over is not False:
                    failure = "knocked_over"
                elif visual.upright is not True or visual.on_target is not True:
                    failure = "placement_failed"
            except Exception as exc:
                failure = "vlm_error"
                evidence["error"] = str(exc)
        return Verdict(failure is None, stage_reached, failure, cycle_time_s, recovery_count, evidence)
