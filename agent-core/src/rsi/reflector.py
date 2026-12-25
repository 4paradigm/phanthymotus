"""Reflect on measured failures. Proposals never execute code or touch the driver."""
from __future__ import annotations

import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Awaitable, Callable

from jsonschema import Draft7Validator, SchemaError

from .ledger import Episode, EpisodeLedger, scorecard
from .orchestrator import Candidate, Operator

KINDS = ("control", "perception")
MAX_BYTES = 1 << 20


def component(name: str) -> str:
    if (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", name)
            or name in (".", "..")):
        raise ValueError("invalid solver name or version")
    return name


def solver_dir(root: Path, name: str, version: str | None = None) -> Path:
    path = root / component(name)
    if version is not None:
        path /= component(version)
        if version == "active.json":
            raise ValueError("reserved solver pointer name")
    if root.is_symlink() or path.resolve() != root.resolve() / path.relative_to(root):
        raise ValueError("symlinked solver path")
    return path


def stage_l3_solver(solvers_root: str | Path, solver_name: str, version: str, manifest: dict,
                    solver_code: str, test_code: str | None = None) -> Path:
    """Publish an immutable, complete version, never an active pointer. Root is per kind."""
    dest = solver_dir(Path(solvers_root), solver_name, component(version))
    if dest.exists():
        raise FileExistsError("stage a new solver version")
    if (not isinstance(manifest, dict) or manifest.get("name") != solver_name
            or (dest.parent.parent.name in KINDS and dest.parent.parent.name != manifest.get("kind"))
            or manifest.get("version") != version or manifest.get("kind") not in KINDS
            or not isinstance(manifest.get("entrypoint"), str)
            or not re.fullmatch(r"(?:solver(?:\.py)?:)?[A-Za-z_]\w*", manifest["entrypoint"])
            or type(manifest.get("timeout_s")) not in (int, float) or not 0 < manifest["timeout_s"] <= 60
            or not isinstance(manifest.get("schema"), dict)):
        raise ValueError("invalid solver manifest")
    files = {"manifest.json": json.dumps(manifest, indent=2, allow_nan=False) + "\n",
             "solver.py": solver_code}
    if test_code is not None:
        files["test_solver.py"] = test_code
    if any(not isinstance(s, str) or not s.strip() or len(s.encode()) > MAX_BYTES for s in files.values()):
        raise ValueError("empty or oversized solver file")
    try:
        Draft7Validator.check_schema(manifest["schema"])
    except SchemaError as exc:
        raise ValueError("invalid input schema") from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    # The tilde keeps incomplete directories out of SolverRuntime.list_versions.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix="~staging-") as tmp:
        for filename, text in files.items():
            (Path(tmp) / filename).write_text(text, encoding="utf-8")
        Path(tmp).rename(dest)
    return dest


class RSIReflector:
    def __init__(self, ledger: EpisodeLedger, llm_call: Callable[[dict], Awaitable[dict]]):
        self.ledger, self.llm_call = ledger, llm_call

    @staticmethod
    def diagnose(batch: list[Episode]) -> dict:
        groups = {}
        for e in batch:
            v = e.verdict
            if v.success and not e.aborted:
                continue
            tag = "hard_latch" if e.latched else v.failure_tag or ("safety_abort" if e.aborted else "unknown")
            group = groups.setdefault(tag, {"count": 0, "safety_aborts": Counter(), "stage_reached": Counter(),
                                           "cycle_time_s": [], "keyframes": Counter()})
            group["count"] += 1
            group["safety_aborts"].update(a["kind"] for a in e.telemetry_summary["safety_aborts"])
            group["stage_reached"][v.stage_reached] += 1
            group["cycle_time_s"].append(v.cycle_time_s)
            group["keyframes"].update(e.keyframes.keys())
        return {"episodes": len(batch), "task_ids": sorted({e.task_id for e in batch}),
                "failures": groups, "sr": scorecard(batch).sr,
                "operator_order": [op.value for op in Operator],
                "request": "Return {candidates: [{operator, version, changes}]} for viable changes only. "
                           "L3_SOLVER changes must name a staged kind and solver_name."}

    async def recent(self, task_id: str, *, env: str, limit: int = 50) -> list[Candidate]:
        return await self(self.ledger.recent(task_id, env=env, limit=limit))

    async def __call__(self, batch: list[Episode]) -> list[Candidate]:
        if not batch:
            return []
        reply = await self.llm_call(self.diagnose(batch))
        if not isinstance(reply, dict) or set(reply) != {"candidates"} or not isinstance(reply["candidates"], list):
            raise ValueError("expected a candidates array")
        proposals = []
        for item in reply["candidates"]:
            if (not isinstance(item, dict) or set(item) != {"operator", "version", "changes"}
                    or not isinstance(item["changes"], dict) or not item["changes"]):
                raise ValueError("invalid candidate")
            op, version, changes = Operator(item["operator"]), component(item["version"]), item["changes"]
            try:
                if json.loads(json.dumps(changes, allow_nan=False)) != changes:
                    raise ValueError("expected JSON candidate changes")
            except TypeError as exc:
                raise ValueError("expected JSON candidate changes") from exc
            if op == Operator.L3_SOLVER:
                if set(changes) != {"kind", "solver_name"} or changes["kind"] not in KINDS:
                    raise ValueError("invalid L3 solver reference")
                component(changes["solver_name"])
            proposals.append(Candidate(op, version, changes))
        return sorted(proposals, key=lambda p: list(Operator).index(p.operator))
