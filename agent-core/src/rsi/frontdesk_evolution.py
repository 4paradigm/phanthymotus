"""Frontdesk hooks for the native RSI loop. No network-supplied trial approvals."""
from __future__ import annotations

from .frontdesk_runner import EndRun, SOLVERS, TASK
from .orchestrator import GateResult, Operator, RSILoopOrchestrator
from .reflector import RSIReflector
from .resetter import HybridResetter


class FrontdeskEvolution:
    def __init__(self, run):
        self.run, self.runtime = run, run.runtime
        self.reflect = RSIReflector(run.ledger, self.runtime.proposer or self._propose)
        self.before = None

    def build(self):
        run = self.run
        self.resetter = HybridResetter(run.return_bottle, x_bounds=(.30, .66), y_bounds=(-.05, .30),
                                       allowed_envs=(run.env,), alert=run.events.append,
                                       unchanged=self._unchanged)
        return RSILoopOrchestrator(ledger=run.ledger, runner=self._episode, env=run.env,
                                   reflector=self.reflect, resetter=self.resetter, gate=self.gate,
                                   loader=self, emit=run.events.append, batch_size=run.config.batch_size,
                                   max_iterations=min(run.limit, run.config.max_iterations),
                                   max_consecutive_safety_aborts=1)

    async def _episode(self, iteration, candidate):
        e = await self.run.episode_once(iteration, candidate)
        if e.verdict.success:
            x, y, _ = self.run.target["target_pose"]
            self.resetter.bounds = ((x, x), (y, y))  # return only to the just-vacated, rechecked spot
        return e

    async def _unchanged(self, episode):
        if (episode is not self.run.episode or self.run.stop_requested
                or episode.verdict.failure_tag not in ("dry_run", "localization_error", "low_confidence")):
            return False
        await self.run._check_idle()
        return True

    async def _propose(self, diagnosis):
        # Route a failed stage to the next staged bundle, not generated code.
        failures = diagnosis["failures"]
        if "low_confidence" in failures and self.runtime.frontdesk_params[1] > .60:
            return {"candidates": [dict(operator="L2_PARAMS", version="confidence60",
                                        changes={"min_confidence": .60})]}
        kind = ("perception" if set(failures) & {"low_confidence", "localization_error", "placement_failed"}
                else "control")
        versions = next((s["versions"] for s in self.runtime.solvers() if s["kind"] == kind
                         and s["solver_name"] == SOLVERS[kind]), [])
        active = self.run.versions[kind]
        if not active.startswith("v") or not active[1:].isdigit():
            return {"candidates": []}
        options = sorted((int(v[1:]), v) for v in versions if v.startswith("v") and v[1:].isdigit()
                         and int(v[1:]) > int(active[1:]))
        return {"candidates": [dict(operator="L3_SOLVER", version=v,
                                    changes=dict(kind=kind, solver_name=SOLVERS[kind])) for _, v in options]}

    async def gate(self, candidate):
        run = self.run
        denied = GateResult(False, False, 0, 0)
        if run.dry_run or run.stop_requested or run.completed + run.config.batch_size > run.limit:
            return denied
        await run._checkpoint("candidate_gate")
        await run._check_idle()
        versions, confidence = run.versions.copy(), self.runtime.frontdesk_params[1]
        if candidate.operator == Operator.L3_SOLVER:
            kind = candidate.changes["kind"]
            if candidate.changes["solver_name"] != SOLVERS[kind] or versions[kind] == candidate.version:
                return denied
            run._pinned(kind)
            await run.loader.validate(candidate)
            versions[kind] = candidate.version
        elif candidate.operator == Operator.L2_PARAMS:
            confidence = candidate.changes.get("min_confidence")
            if (set(candidate.changes) != {"min_confidence"} or type(confidence) not in (float, int)
                    or not .60 <= confidence <= .95):
                return denied
        else:
            return denied
        if self.runtime.sim_gate:
            return await self.runtime.sim_gate(candidate)
        # Use only native, physically reset sim trials of the exact deployment profile.
        profile = run.profile(versions)
        if not profile["bundle_sha256"]:
            return denied
        trials = [e for e in run.ledger.recent(TASK, env="sim", mode="l3_solver")
                  if e.telemetry_summary.get("solvers") == versions
                  and e.telemetry_summary.get("scene") == profile
                  and e.telemetry_summary.get("min_confidence") == confidence
                  and e.telemetry_summary.get("dry_run") is False]
        failures = sum(e.aborted or not e.verdict.success or not e.telemetry_summary.get("return", {}).get("verified")
                       for e in trials)
        return GateResult(True, bool(trials) and not failures, len(trials), sum(e.aborted for e in trials))

    async def activate(self, candidate):
        run = self.run
        self.before = None
        await run._checkpoint("hot_load")
        await run._check_idle()
        for kind, name in SOLVERS.items():
            if await run.loader.active_version(run._pinned(kind), name) != run.versions[kind]:
                raise RuntimeError("incumbent changed since gate")
        if run.stop_requested:
            raise EndRun("stopped")
        self.before = (self.runtime.frontdesk_params, run.versions.copy(), run.version_tag)
        if candidate.operator == Operator.L2_PARAMS:
            self.runtime.frontdesk_params = (candidate.version, candidate.changes["min_confidence"])
        else:
            kind = candidate.changes["kind"]
            run._pinned(kind)
            await run.loader.activate(candidate)
            run.versions[kind] = run.version_tag = candidate.version
        return True

    async def rollback(self, candidate):
        if self.before is None:
            return True
        if candidate.operator == Operator.L3_SOLVER and not await self.run.loader.rollback(candidate):
            return False
        self.runtime.frontdesk_params, self.run.versions, self.run.version_tag = self.before
        self.before = None
        return True
