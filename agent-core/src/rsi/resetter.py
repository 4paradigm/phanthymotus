"""Return a verified placement once, or leave the station paused for an operator."""
from __future__ import annotations

import asyncio
import math
import random
from typing import Awaitable, Callable

from .ledger import Episode

READY_FOR_NEXT = "READY_FOR_NEXT"
OPERATOR_ASSIST_REQUIRED = "OPERATOR_ASSIST_REQUIRED"
Point = tuple[float, float]


class HybridResetter:
    def __init__(self, return_primitive: Callable[[Point], Awaitable[bool]], *,
                 x_bounds: Point, y_bounds: Point, alert: Callable[[dict], None]):
        self.bounds = (x_bounds, y_bounds)
        for lo, hi in self.bounds:
            if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi or not math.isfinite(hi - lo):
                raise ValueError("invalid low-table bounds")
        self.return_primitive = return_primitive
        self.alert = alert
        self.paused = False

    async def reset(self, episode: Episode) -> str:
        if self.paused:
            return OPERATOR_ASSIST_REQUIRED
        # Block overlapping requests and stay paused if the return is cancelled.
        self.paused = True
        t, verdict = episode.telemetry_summary, episode.verdict
        if episode.latched:
            reason = "hard_latch"
        elif episode.env != "real":
            reason = "not_real"
        elif t.get("knocked_over") or t.get("out_of_bounds"):
            reason = "knocked_over" if t.get("knocked_over") else "out_of_bounds"
        elif verdict.success is not True or verdict.failure_tag or t.get("safety_aborts") != []:
            reason = verdict.failure_tag or "unconfirmed_placement"
        else:
            target = tuple(random.uniform(lo, hi) for lo, hi in self.bounds)
            reason = "return_failed"
            try:
                if await self.return_primitive(target) is True:
                    self.paused = False
                    return READY_FOR_NEXT
            except asyncio.CancelledError:
                self.alert({"event": OPERATOR_ASSIST_REQUIRED, "episode_id": episode.episode_id,
                            "reason": "return_interrupted"})
                raise
            except Exception:
                # Unknown physical outcome is not permission to repeat the motion.
                reason = "return_error"
        self.alert({"event": OPERATOR_ASSIST_REQUIRED, "episode_id": episode.episode_id, "reason": reason})
        return OPERATOR_ASSIST_REQUIRED
