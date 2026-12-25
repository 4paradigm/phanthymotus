"""Guarded RSI iteration. Hooks own the task-specific LLM, simulation and devices."""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Awaitable, Callable, Literal, Protocol, Sequence

from .ledger import Episode, EpisodeLedger, Scorecard, scorecard
from .resetter import HybridResetter, OPERATOR_ASSIST_REQUIRED, READY_FOR_NEXT

DEFAULT_BUDGETS = {
    "max_iterations": 10, "max_wall_clock_s": 14400,
    "max_consecutive_safety_aborts": 3, "max_consecutive_no_gain": 3,
}


class Operator(str, Enum):
    # Declaration order is increasing cost, not a preference learned by the LLM.
    L1_SOP = "L1_SOP"
    L2_PARAMS = "L2_PARAMS"
    L3_SOLVER = "L3_SOLVER"
    L4_POLICY = "L4_POLICY"


@dataclass(frozen=True)
class Candidate:
    operator: Operator
    version: str
    changes: dict

    @property
    def slot(self) -> str:
        return "l4_model" if self.operator == Operator.L4_POLICY else self.operator.value.lower()


@dataclass(frozen=True)
class GateResult:
    unit_tests_passed: bool
    sim_passed: bool
    sim_trials: int
    collisions: int

    @property
    def passed(self) -> bool:
        return (self.unit_tests_passed is True and self.sim_passed is True
                and type(self.sim_trials) is int and self.sim_trials > 0
                and type(self.collisions) is int and self.collisions == 0)


class HotLoader(Protocol):
    """Activate atomically; promotion keeps the new version. Rollback restores the
    pre-activation snapshot, including on an interrupted/partially applied load."""
    async def activate(self, candidate: Candidate) -> bool: ...
    async def rollback(self, candidate: Candidate) -> bool: ...


def compare_scorecards(baseline: Scorecard, candidate: Scorecard) -> bool:
    """Promote only a clean candidate. Tied SR requires at least 10% faster success."""
    if (candidate.safety_abort_rate != 0 or min(baseline.total_episodes, candidate.total_episodes) < 1
            or not 0 <= baseline.sr <= 1 or not 0 <= candidate.sr <= 1):
        return False
    if candidate.sr > baseline.sr:
        return True
    old, new = baseline.mean_cycle_time_s, candidate.mean_cycle_time_s
    return (candidate.sr > 0 and abs(candidate.sr - baseline.sr) <= 1e-6
            and old is not None and new is not None and math.isfinite(old) and 0 < new <= 0.9 * old)


@dataclass(frozen=True)
class LoopReport:
    reason: str
    iterations: int
    events: list[dict]


class _Halt(Exception):
    pass


class RSILoopOrchestrator:
    """Runner yields one judged episode per call, never a pre-executed batch.

    None selects the currently promoted baseline. Reflector returns only viable
    proposals. A real runner must be paired with an explicit, calibrated resetter.
    """
    def __init__(self, *, ledger: EpisodeLedger,
                 runner: Callable[[int, Candidate | None], Awaitable[Episode]],
                 reflector: Callable[[list[Episode]], Awaitable[Sequence[Candidate]]],
                 gate: Callable[[Candidate], Awaitable[GateResult]], loader: HotLoader,
                 env: Literal["real", "sim"] = "sim", resetter: HybridResetter | None = None,
                 emit: Callable[[dict], None] | None = None, batch_size: int = 1,
                 max_iterations: int = DEFAULT_BUDGETS["max_iterations"],
                 max_wall_clock_s: float = DEFAULT_BUDGETS["max_wall_clock_s"],
                 max_consecutive_safety_aborts: int = DEFAULT_BUDGETS["max_consecutive_safety_aborts"],
                 max_consecutive_no_gain: int = DEFAULT_BUDGETS["max_consecutive_no_gain"]):
        if env not in ("real", "sim") or (env == "real" and resetter is None):
            raise ValueError("real evaluation requires a resetter")
        counts = (batch_size, max_iterations, max_consecutive_safety_aborts, max_consecutive_no_gain)
        if (any(type(n) is not int or n < 1 for n in counts)
                or not math.isfinite(max_wall_clock_s) or max_wall_clock_s <= 0):
            raise ValueError("budgets must be positive and finite")
        self.ledger, self.runner, self.reflector, self.gate, self.loader = ledger, runner, reflector, gate, loader
        self.env, self.resetter, self.emit = env, resetter, emit
        self.batch_size, self.max_iterations, self.max_wall_clock_s = batch_size, max_iterations, max_wall_clock_s
        self.abort_limit, self.no_gain_limit = max_consecutive_safety_aborts, max_consecutive_no_gain
        self._running = self._paused = False
        # Operator RPCs can yield while the loop is idle. Block startup until they finish.
        self.operator_lock = asyncio.Lock()

    @property
    def running(self) -> bool:
        return self._running

    @property
    def paused(self) -> bool:
        return self._paused or bool(self.resetter and self.resetter.paused)

    @property
    def budgets(self) -> dict:
        return {"max_iterations": self.max_iterations, "max_wall_clock_s": self.max_wall_clock_s,
                "max_consecutive_safety_aborts": self.abort_limit, "max_consecutive_no_gain": self.no_gain_limit}

    def _record(self, event: str, **details) -> None:
        entry = {"event": event, "iteration": self.iteration, **details}
        self.events.append(entry)
        if event == OPERATOR_ASSIST_REQUIRED:
            self._paused = True
            if self.resetter:
                self.resetter.paused = True
                if not self.emit:
                    self.resetter.alert(entry)
        if self.emit:
            self.emit(entry)

    def _remaining(self) -> float:
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise asyncio.TimeoutError
        return seconds

    async def _call(self, hook, *args):
        remaining = self._remaining()
        return await asyncio.wait_for(hook(*args), timeout=remaining)

    async def _batch(self, candidate: Candidate | None, baseline: Episode | None = None) -> list[Episode]:
        batch = []
        expected = None
        if candidate and baseline:
            expected = {**baseline.candidate_version, candidate.slot: candidate.version}
        for _ in range(self.batch_size):
            if self.resetter and self.resetter.paused:
                raise _Halt(OPERATOR_ASSIST_REQUIRED)
            episode = await self._call(self.runner, self.iteration, candidate)
            if episode.latched:
                self._record(OPERATOR_ASSIST_REQUIRED, reason="hard_latch", episode_id=episode.episode_id)
            if episode.episode_id in self.seen:
                raise _Halt("duplicate_episode")
            self.seen.add(episode.episode_id)
            self.ledger.save(episode)
            if episode.latched:
                raise _Halt("hard_latch")
            self.aborts = self.aborts + 1 if episode.aborted else 0
            if self.aborts >= self.abort_limit:
                raise _Halt("max_consecutive_safety_aborts")
            if baseline is None:
                baseline, expected = episode, episode.candidate_version
            if (episode.env != self.env or episode.task_id != baseline.task_id
                    or episode.candidate_version != expected):
                raise _Halt("incomparable_batch")
            # Real runs always require a reset; simulations must opt in explicitly.
            if self.env == "real" or (self.resetter and self.env in self.resetter.allowed_envs):
                if await self._call(self.resetter.reset, episode) != READY_FOR_NEXT:
                    raise _Halt(OPERATOR_ASSIST_REQUIRED)
            batch.append(episode)
        return batch

    async def _evaluate(self) -> bool:
        self._record("RUN_BATCH")
        batch = await self._batch(None)
        baseline = scorecard(batch)
        self._record("REFLECT", baseline=asdict(baseline))
        proposals = await self._call(self.reflector, batch)
        candidate = next((p for op in Operator for p in proposals if p.operator == op
                          and p.version and p.version != batch[0].candidate_version.get(p.slot)), None)
        self._record("ROUTE", operator=candidate.operator.value if candidate else None,
                     version=candidate.version if candidate else None)
        if candidate is None:
            return False
        self._record("OFFLINE_AND_SIM_GATE")
        result = await self._call(self.gate, candidate)
        if not isinstance(result, GateResult) or not result.passed:
            self._record("GATE_REJECTED")
            return False
        self._remaining()
        self._record("HOT_LOAD")
        self.pending = candidate
        if await self._call(self.loader.activate, candidate) is not True:
            raise _Halt("activation_failed")
        self._record("EVAL_CANDIDATE")
        evaluated = await self._batch(candidate, batch[0])
        trial = scorecard(evaluated)
        self._remaining()
        promote = compare_scorecards(baseline, trial)
        self._record("PROMOTE_OR_ROLLBACK", promote=promote, candidate=asdict(trial))
        if promote:
            self.pending = None
        return promote

    async def _rollback(self) -> None:
        # Cleanup has a separate, bounded grace period even when evaluation timed out.
        try:
            if await asyncio.wait_for(self.loader.rollback(self.pending), timeout=5) is not True:
                raise RuntimeError("rollback not confirmed")
        except Exception as exc:
            self._record(OPERATOR_ASSIST_REQUIRED, reason="rollback_failed", error=str(exc))
            raise _Halt("rollback_failed") from exc
        self._record("ROLLED_BACK")
        self.pending = None

    def clear_operator_pause(self) -> None:
        """Acknowledge operator recovery without clearing any driver-side latch."""
        if self._running:
            raise RuntimeError("cannot clear operator pause while the RSI loop is running")
        self._paused = False
        if self.resetter is not None:
            self.resetter.paused = False

    async def run(self) -> LoopReport:
        # Reject re-entry from a gate already holding this non-reentrant lock.
        if self.operator_lock.locked():
            raise RuntimeError("RSI operator action in progress")
        async with self.operator_lock:
            if self._running:
                raise RuntimeError("RSI loop already running")
            if self.paused:
                raise RuntimeError("operator assistance required before restarting")
            self._running = True
        self.seen: set[str] = set()
        self.events: list[dict] = []
        self.deadline = time.monotonic() + self.max_wall_clock_s
        self.aborts = no_gain = 0
        self.pending: Candidate | None = None
        reason = "max_iterations"
        try:
            for self.iteration in range(1, self.max_iterations + 1):
                try:
                    improved = await self._evaluate()
                finally:
                    if self.pending is not None:
                        cleanup = asyncio.create_task(self._rollback())
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError:
                            await cleanup
                            raise
                no_gain = 0 if improved else no_gain + 1
                if no_gain >= self.no_gain_limit:
                    reason = "max_consecutive_no_gain"
                    self._record("DEEP_REVIEW_REQUIRED", consecutive_no_gain=no_gain,
                                 decisions=[e for e in self.events if e["event"] in
                                            ("REFLECT", "ROUTE", "GATE_REJECTED", "PROMOTE_OR_ROLLBACK")])
                    break
        except _Halt as exc:
            reason = str(exc)
        except asyncio.TimeoutError:
            reason = "max_wall_clock_s"
        finally:
            self._running = False
        self._record("HALT", reason=reason)
        return LoopReport(reason, self.iteration, self.events)
