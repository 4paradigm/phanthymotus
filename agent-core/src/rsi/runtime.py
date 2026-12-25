"""RSI service shared by the dashboard and the task-specific loop owner."""
from __future__ import annotations

import asyncio
import difflib
import json
import os
import re
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Awaitable, Callable

from .ledger import EpisodeLedger, scorecard
from .orchestrator import DEFAULT_BUDGETS, Candidate, GateResult, Operator, RSILoopOrchestrator
from .reflector import KINDS, MAX_BYTES, component, solver_dir

Caller = Callable[[str, str, dict], Awaitable[dict]]


class MCPError(RuntimeError):
    """An unavailable, ambiguous or unconfirmed MCP operation."""


def _bindings(registry: dict | None) -> dict:
    # Both bundles advertise the same tool name. Never select the first match.
    categories = {}
    if registry is None:
        import config
        import mcp_client
        registry = mcp_client.registry
        categories = {m["id"]: m.get("category") for m in config.main.get("services", {}).get("mcp", [])}
    devices = {"safety_guard": [], "offline_guard": [], "control": [], "perception": [], "vop": []}
    for mid, entry in registry.items():
        if entry.get("transport") in ("peer", "internal"):
            continue
        tools = entry.get("tools") or []
        if entry.get("online") and "vop" in tools:
            devices["vop"].append(mid)
        if "safety_guard" in tools:
            devices["safety_guard" if entry.get("online") else "offline_guard"].append(mid)
        if entry.get("online") and "solver_runner" in tools:
            category = categories.get(mid) or entry.get("category") or entry.get("name", "").lower()
            if category in ("actucore", "control"):
                devices["control"].append(mid)
            elif category in ("perception", "perception stack"):
                devices["perception"].append(mid)
    return devices


async def _mcp_call(mid: str, tool: str, args: dict) -> dict:
    import mcp_client
    # PR #1032 exposes this lifecycle read outside the gripper command schema.
    # Never send motor parameters on the read-only path.
    if (tool == "gripper" and set(args) == {"action", "side"} and args["action"] == "info"
            and args["side"] in ("left", "right")):
        state = await mcp_client.call_tool_direct(mid, "gripper", args)
        if not isinstance(state, dict) or state.get("read_only") is not True or state.get("motion_sent") is not False:
            raise MCPError("unconfirmed gripper status")
        return state
    # Direct heartbeat calls time out after 5s, shorter than solver validation.
    name = f"mcp__{mid}__{tool}"
    if tool == "arm_control" and args.get("action") == "move":
        # Split cards register ACP completion and resource metadata on __move.
        split = mcp_client.registry[mid].get("split_map", {})
        if name + "__move" in split:
            name += "__move"
    reply = await mcp_client.call_tool(name, args)
    if isinstance(reply, mcp_client.ToolCallError) or not isinstance(reply, str):
        raise MCPError(f"{tool} call failed")
    return json.loads(reply)


class MCPHotLoader:
    """The orchestrator owns the sim gate. Only the selected card can flip its pointer."""
    def __init__(self, mcp_call: Caller = _mcp_call, registry: dict | None = None):
        self.call = mcp_call
        self.registry = registry
        self._prior = None

    def binding(self, kind: str) -> str:
        matches = _bindings(self.registry)[kind]
        if len(matches) != 1:
            raise MCPError(f"expected exactly one online {kind} device")
        return matches[0]

    def _entry(self, mid: str) -> dict:
        registry = self.registry
        if registry is None:
            import mcp_client
            registry = mcp_client.registry
        return registry.get(mid) or {}

    def endpoint(self, mid: str):
        entry = self._entry(mid)
        return entry.get("transport"), entry.get("url")

    def input_schema(self, mid: str, tool: str) -> dict:
        return self._entry(mid).get("input_schemas", {}).get(f"mcp__{mid}__{tool}", {})

    async def request(self, mid: str, tool: str, **args) -> dict:
        token = None
        if tool == "solver_runner" and args["action"] in ("validate", "activate", "rollback"):
            token = os.environ.get("RSI_SOLVER_ADMIN_TOKEN")
        elif tool == "safety_guard" and args["action"] == "clear_latch":
            token = os.environ.get("SAFETY_OPERATOR_TOKEN")
        if token:
            args["operator_token"] = token
        try:
            reply = await self.call(mid, tool, args)
        except (OSError, ValueError, RuntimeError, asyncio.TimeoutError) as exc:
            raise MCPError(f"{tool} unavailable or invalid reply") from exc
        if (not isinstance(reply, dict) or "error" in reply or reply.get("success") is False
                or (tool in ("safety_guard", "solver_runner")
                    and "state" in reply and reply["state"] not in ("idle", "ok"))):
            # Actuator states (moving, reporting, ready) require ACP verification.
            raise MCPError(f"{tool} {args.get('action', 'command')} failed")
        return reply

    async def _solver(self, mid: str, name: str, action: str, **args) -> dict:
        reply = await self.request(mid, "solver_runner", action=action, solver_name=component(name), **args)
        if reply.get("solver_name") != name or reply.get("state") != ("idle" if action == "info" else "ok"):
            raise MCPError(f"unconfirmed solver {action}")
        if action == "info":
            if reply.get("busy") is not False or not {"active", "previous"} <= reply.keys():
                raise MCPError("solver busy or unknown pointer")
        elif "version" not in reply or ("version" in args and reply["version"] != args["version"]):
            raise MCPError("solver version mismatch")
        return reply

    def _target(self, candidate: Candidate) -> tuple[str, str, str]:
        if candidate.operator != Operator.L3_SOLVER:
            raise ValueError("only L3_SOLVER can use the MCP solver loader")
        kind, name = candidate.changes["kind"], component(candidate.changes["solver_name"])
        if kind not in KINDS:
            raise ValueError("unknown solver kind")
        return self.binding(kind), name, component(candidate.version)

    async def validate(self, candidate: Candidate) -> dict:
        mid, name, version = self._target(candidate)
        return await self._solver(mid, name, "validate", version=version)

    async def activate(self, candidate: Candidate) -> bool:
        self._prior = None
        mid, name, version = self._target(candidate)
        before = await self._solver(mid, name, "info")
        await self._solver(mid, name, "validate", version=version)
        if self._target(candidate) != (mid, name, version):
            raise MCPError("solver binding changed during validation")
        self._prior = (candidate, mid, before["active"])
        await self._solver(mid, name, "activate", version=version)
        return True

    async def rollback(self, candidate: Candidate) -> bool:
        # Validation can fail before activation. Never roll back the incumbent.
        if self._prior is None:
            return True
        loaded, mid, original = self._prior
        if loaded != candidate or self.binding(candidate.changes["kind"]) != mid:
            return False
        name = candidate.changes["solver_name"]
        info = await self._solver(mid, name, "info")
        if info["active"] == original:
            return True
        if info["active"] != candidate.version or info["previous"] != original:
            return False
        return (await self._solver(mid, name, "rollback"))["version"] == original

    async def revert(self, kind: str, name: str) -> dict:
        return await self._solver(self.binding(kind), name, "rollback")

    async def run(self, mid: str, name: str, **args) -> dict:
        return await self._solver(mid, name, "run", **args)

    async def active_version(self, mid: str, name: str) -> str:
        return component((await self._solver(mid, name, "info"))["active"])


def _latched(status: dict) -> bool | None:
    if any(status.get(k) is True for k in ("hard_latch", "latched", "manual_unload_required", "motion_uncertain")):
        return True
    if status.get("recovery") in ("unconfirmed", "hard_latch"):
        return True
    if status.get("busy", False) is not False:
        return None
    if "recovery" in status:
        # Tron2Safety.status() is returned verbatim by clear_latch. An idle
        # string alone is not a confirmation of the other interlocks.
        flags = ("busy", "manual_unload_required", "motion_uncertain")
        if status["recovery"] != "idle" or not all(status.get(k) is False for k in flags):
            return None
        return False
    if status.get("hard_latch") is False or status.get("latched") is False:
        return False
    return None


def _verified_home(home: dict, q: list[float]) -> list[float]:
    import math

    path = os.environ.get("RSI_FRONTDESK_HOME_FILE", "/config/tron2/home.json")
    with open(path, "rb") as f:
        raw = f.read(16385)
    if (len(raw) > 16384 or home.get("configured") is not True
            or home.get("pose_sha256") != sha256(raw).hexdigest()):
        raise RuntimeError("unconfirmed driver Home")
    pose = json.loads(raw)
    target = pose["target_q"]
    if (pose["accid"] != "DACH_TRON2A_379" or not isinstance(target, list) or len(target) != 14
            or not all(type(b) in (int, float) and abs(a - b) <= math.radians(1)
                       for a, b in zip(q[:14], target, strict=True))):
        raise RuntimeError("operator must start at verified Home")
    return target + q[14:]


def _file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("missing or unsafe solver file")
    with path.open("rb") as handle:
        data = handle.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("file too large")
    return data.decode("utf-8")


def _versions(folder: Path, staged: list[str]) -> dict:
    pointer = folder / "active.json"
    empty = {"active": None, "previous": None}
    if not pointer.exists() and not pointer.is_symlink():
        return empty
    try:
        state = json.loads(_file(pointer))
        if not isinstance(state, dict) or "active" not in state:
            raise ValueError("invalid pointer")
        versions = {}
        for key in empty:
            ref = state.get(key)
            if ref is not None and (not isinstance(ref, dict) or ref.get("version") not in staged):
                raise ValueError("unknown version")
            versions[key] = ref and ref["version"]
        return versions
    except (OSError, ValueError):
        return {**empty, "pointer_error": True}


def _manifest_text(src: Path) -> str:
    text = _file(src / "manifest.json")
    manifest = json.loads(text)
    if (not isinstance(manifest, dict) or manifest.get("kind") != src.parent.parent.name
            or manifest.get("name") != src.parent.name or manifest.get("version") != src.name):
        raise ValueError("solver identity mismatch")
    return text


def _export_files(src: Path) -> dict[str, str]:
    files = {"manifest.json": _manifest_text(src), "solver.py": _file(src / "solver.py")}
    test = src / "test_solver.py"
    if test.exists() or test.is_symlink():
        files[test.name] = _file(test)
    return files


def _version_key(name: str) -> tuple:
    match = re.fullmatch(r"v([0-9]+)", name)
    return (0, int(match[1]), name) if match else (1, name)


def _predecessor(src: Path) -> tuple[str | None, dict[str, str]]:
    folder = src.parent
    staged = [p.name for p in folder.iterdir() if not p.is_symlink() and p.is_dir()]
    state = _versions(folder, staged)
    key = _version_key(src.name)
    candidates = sorted((v for v in staged if _version_key(v) < key), key=_version_key, reverse=True)
    if state["active"] == src.name and state["previous"] not in (None, src.name):
        candidates.insert(0, state["previous"])
    for version in candidates:
        try:
            return version, _export_files(solver_dir(folder.parent, folder.name, version))
        except (OSError, ValueError):
            continue  # Skip incomplete, unsafe or misidentified predecessor snapshots.
    return None, {}


class RSIRuntime:
    def __init__(self, ledger: EpisodeLedger | None = None, solvers_root: str | Path | None = None, *,
                 mcp_call: Caller = _mcp_call, registry: dict | None = None,
                 orchestrator: RSILoopOrchestrator | None = None, frame_provider=None,
                 frontdesk_env: str = "real", proposer=None, sim_gate=None):
        if frontdesk_env not in ("real", "sim"):
            raise ValueError("invalid deployment environment")
        self.frame_provider, self.frontdesk_env = frame_provider, frontdesk_env
        self.proposer, self.sim_gate = proposer, sim_gate
        self.frontdesk_params = ("default", .65)  # version, minimum detection confidence
        self._frontdesk = self._last_run = None
        self._operator_pause = False
        self.ledger = ledger or (orchestrator.ledger if orchestrator else EpisodeLedger())
        self.orchestrator = None
        self.loader = MCPHotLoader(mcp_call, registry)
        self._mutating = asyncio.Lock()
        self._guard_id = None
        if orchestrator:
            self.attach_loop(orchestrator)
        base = Path(os.environ.get("MODELS_PATH", "/opt/embodied/models")) / "solvers"
        if Path("/models/solvers").is_dir():
            base = Path("/models/solvers")
        self.root = Path(solvers_root or os.environ.get("RSI_SOLVERS_ROOT", base)).resolve()

    def attach_loop(self, loop: RSILoopOrchestrator) -> None:
        """Task owners attach to get_runtime() with its ledger and their real sim gate."""
        if (loop.ledger is not self.ledger or self.orchestrator or self._mutating.locked()
                or self._frontdesk or self._operator_pause or loop.running):
            raise RuntimeError("cannot attach RSI loop")
        self.orchestrator = loop

    def _devices(self) -> dict:
        devices = _bindings(self.loader.registry)
        guards = devices["safety_guard"]
        if self._guard_id is None and len(guards) == 1:
            self._guard_id = guards[0]
        return devices

    def scorecards(self, task_id: str | None = None) -> list[dict]:
        groups = defaultdict(list)
        for e in self.ledger.recent(task_id, limit=-1):
            groups[e.task_id, e.env, e.mode, json.dumps(e.candidate_version, sort_keys=True)].append(e)
        return [{"task_id": task, "env": env, "mode": mode, "candidate_version": json.loads(version),
                 **asdict(scorecard(batch))} for (task, env, mode, version), batch in groups.items()]

    def bundle_hashes(self, versions, names):
        # Same file ordering and identity as both SolverRuntime workers. Missing
        # shared mounts do not prevent observation, but cannot prove a sim gate.
        try:
            hashes = {}
            for kind, version in versions.items():
                path = solver_dir(self.root / kind, names[kind], version)
                files = _export_files(path)
                hashes[kind] = sha256(b"".join(sha256(s.encode()).digest() for s in files.values())).hexdigest()
            return hashes
        except (OSError, ValueError):
            return None

    def solvers(self) -> list[dict]:
        result = []
        for kind in KINDS:
            root = self.root / kind
            if not root.is_dir() or root.is_symlink():
                continue
            for folder in sorted(root.iterdir()):
                if not folder.is_dir() or folder.is_symlink():
                    continue
                versions = []
                for path in sorted(folder.iterdir()):
                    try:
                        solver_dir(root, folder.name, path.name)
                        _manifest_text(path)
                        code = path / "solver.py"
                        if code.is_file() and not code.is_symlink():
                            versions.append(path.name)
                    except (OSError, ValueError):
                        continue
                if versions or (folder / "active.json").exists():
                    result.append({"kind": kind, "solver_name": folder.name, "versions": versions,
                                   **_versions(folder, versions)})
        return result

    async def status(self) -> dict:
        devices = self._devices()
        loop = self.orchestrator
        latch = None
        if devices["safety_guard"] == [self._guard_id] and not devices["offline_guard"]:
            try:
                latch = _latched(await self.loader.request(devices["safety_guard"][0], "safety_guard", action="status"))
            except MCPError:
                pass  # Unknown is not safe.
        return {"running": bool(self._frontdesk or (loop and loop.running)),
                "active_run": self._frontdesk.summary() if self._frontdesk else None,
                "last_run": self._last_run,
                "operator_paused": self._operator_pause or bool(loop and loop.paused),
                "hard_latch": latch, "budgets": loop.budgets if loop else DEFAULT_BUDGETS,
                "safety_guard": len(devices["safety_guard"]) == 1,
                "solver_runner": {kind: len(devices[kind]) == 1 for kind in KINDS},
                "active_solvers": [s for s in self.solvers() if s["active"]]}

    def _idle_lock(self) -> asyncio.Lock:
        loop = self.orchestrator
        lock = loop.operator_lock if loop else self._mutating
        if self._frontdesk or lock.locked() or (loop and loop.running):
            raise RuntimeError("RSI loop or operator action in progress")
        return lock

    async def perceive_3d(self, classes: list[str] | None = None, confidence: float = .35) -> dict:
        from .perceive_3d import perceive_3d_objects

        async with self._idle_lock():
            return await perceive_3d_objects(self, classes=classes, confidence=confidence)

    async def pick_and_place(self, pick: dict, place: dict, obstacles=(), arm: str = "auto",
                             dry_run: bool = True, confirm_operator_present: bool = False) -> dict:
        from .frontdesk_motion import FrontdeskMotion
        from .motion_planner import plan_pick_and_place
        from .tron2_kinematics import LocalCollisionModel, load_scene_obstacles

        if (type(dry_run) is not bool or type(confirm_operator_present) is not bool
                or not (dry_run or confirm_operator_present) or arm not in ("auto", "left", "right")):
            raise ValueError("invalid arm or missing operator confirmation")

        async with self._idle_lock():
            if self.orchestrator or self._operator_pause:
                raise RuntimeError("RSI loop attached or operator assistance required")
            mid = self.loader.binding("safety_guard")
            endpoint = self.loader.endpoint(mid)
            live = self.frontdesk_env == "real" and not dry_run
            telemetry = dict(safety_aborts=[], stages=[], dry_run=dry_run, mutated=False)

            async def driver(tool, **args):
                devices = self._devices()
                if (devices["offline_guard"] or devices["safety_guard"] != [mid]
                        or self._guard_id != mid or self.loader.endpoint(mid) != endpoint):
                    raise MCPError("safety guard unavailable or changed")
                action = args.get("action")
                if action not in ("info", "status", "check_safety"):
                    if dry_run:
                        raise RuntimeError("dry run cannot mutate the driver")
                    telemetry["mutated"] = True
                reply = await self.loader.request(mid, tool, **args)
                if tool == "joints" and live and reply["sample"]["accid"] != "DACH_TRON2A_379":
                    raise RuntimeError("unexpected robot identity")
                if tool == "safety_guard" and action != "check_safety" and _latched(reply) is not False:
                    self._operator_pause = True
                    raise RuntimeError("safety guard latched or unavailable")
                return reply

            async def checkpoint(stage):
                telemetry["stages"].append(stage)

            def plan_transfer(q):
                model = LocalCollisionModel(load_scene_obstacles())
                return plan_pick_and_place(model, q, pick=pick, place=place, obstacles=obstacles, arm=arm)

            motion = FrontdeskMotion(driver, checkpoint, None)
            completed = False
            try:
                status = await driver("safety_guard", action="status")
                if (status["holding"] is not None or status["intrusion"]["intruded"] is not False
                        or not dry_run and status.get("calibration_verified") is not True):
                    raise RuntimeError("guard loaded, intruded or scene not verified")
                q = await motion.joints()
                if live:
                    schema = self.loader.input_schema(mid, "gripper")
                    if "hold_band_mm" not in schema.get("properties", {}):
                        raise RuntimeError("driver lacks gripper hold verification")
                    home = (await driver("arm_control", action="info"))["home"]
                    q = await asyncio.to_thread(_verified_home, home, q)
                plan = await asyncio.to_thread(plan_transfer, q)
                if plan["ok"] is True:
                    await motion.execute_general(plan, dry_run=dry_run, telemetry=telemetry)
                    if telemetry.get("operator_required") or telemetry.get("hard_latch"):
                        raise RuntimeError("operator assistance required")
                completed = True
                return {**plan, "dry_run": dry_run, "telemetry": telemetry}
            except (KeyError, TypeError, IndexError, OSError, OverflowError) as exc:
                raise RuntimeError("missing or invalid planning or driver data") from exc
            finally:
                if (not completed and telemetry["mutated"] or telemetry.get("hard_latch")
                        or telemetry.get("operator_required")):
                    self._operator_pause = True

    async def start_loop(self, *, mode: str, confirm_operator_present: bool, dry_run: bool = True,
                         max_episodes: int = 1, scene_config: dict | None = None) -> dict:
        from .frontdesk_runner import FrontdeskRunner

        async with self._idle_lock():
            if self.orchestrator or self._operator_pause:
                raise RuntimeError("RSI loop attached or operator assistance required")
            run = FrontdeskRunner(self, mode=mode, dry_run=dry_run, max_episodes=max_episodes,
                                  confirm_operator_present=confirm_operator_present, scene_config=scene_config)
            self._frontdesk = run
            try:
                await run.prepare()
                self.orchestrator = run.loop
                run.task = asyncio.create_task(self._serve(run), name="rsi-frontdesk")
            except BaseException:
                self._frontdesk = self.orchestrator = None
                raise
            return {"running": True, "active_run": run.summary()}

    async def _serve(self, run) -> None:
        try:
            await run.run()
        except (Exception, asyncio.CancelledError) as exc:
            run.last_error = run.last_error or type(exc).__name__
            run.stage = "stopped" if run.stop_requested else "failed"
        finally:
            self._operator_pause = run.operator_required or bool(run.loop and run.loop.paused)
            self._last_run = run.summary()
            self._frontdesk = self.orchestrator = None

    async def stop_loop(self) -> dict:
        if self._frontdesk:
            self._frontdesk.stop_requested = True  # never cancel an admitted MoveJ or a rollback
        return await self.status()

    async def clear_operator_pause(self, confirm_scene_safe: bool) -> dict:
        if confirm_scene_safe is not True:
            raise ValueError("operator must explicitly confirm the scene is safe")
        async with self._idle_lock():
            devices = self._devices()
            guard = devices["safety_guard"]
            if devices["offline_guard"] or (self._guard_id is not None and guard != [self._guard_id]):
                raise MCPError("safety guard unavailable or changed")
            if guard:
                mid = self.loader.binding("safety_guard")
                reply = await self.loader.request(mid, "safety_guard", action="clear_latch", confirm_scene_safe=True)
                if _latched(reply) is not False:
                    raise MCPError("driver did not confirm clearance")
            if self.orchestrator:
                self.orchestrator.clear_operator_pause()
            self._operator_pause = False
            return {"operator_paused": False, "driver_cleared": bool(guard)}

    async def switch(self, kind: str, solver_name: str, version: str | None = None) -> dict:
        if kind not in KINDS:
            raise ValueError("unknown solver kind")
        component(solver_name)
        async with self._idle_lock():
            if version is None:
                return await self.loader.revert(kind, solver_name)
            candidate = Candidate(Operator.L3_SOLVER, component(version), {"kind": kind, "solver_name": solver_name})
            # A dashboard switch must not bypass an attached task’s trial gate.
            if self.orchestrator:
                result = await self.orchestrator.gate(candidate)
                if not isinstance(result, GateResult) or not result.passed:
                    raise RuntimeError("offline and simulation gate rejected candidate")
            else:
                devices = self._devices()
                if self._guard_id or devices["safety_guard"] or devices["offline_guard"]:
                    raise RuntimeError("attach a gated RSI loop before activating on a guarded system")
            try:
                await self.loader.activate(candidate)
            except (MCPError, asyncio.CancelledError):
                if not await self.loader.rollback(candidate):
                    raise MCPError("operator intervention required: rollback not confirmed")
                raise
            return {"state": "ok", "solver_name": solver_name, "version": version}

    def export_solver_pr_diff(self, kind: str, solver_name: str, version: str, *,
                              base_version: str | None = None) -> dict:
        if kind not in KINDS:
            raise ValueError("unknown solver kind")
        root = self.root / kind
        src = solver_dir(root, solver_name, version)
        target = _export_files(src)
        if base_version is None:
            base_version, base = _predecessor(src)
        else:
            if base_version == version:
                raise ValueError("base version must differ from target")
            base = _export_files(solver_dir(root, solver_name, base_version))

        dest = f"agent-core/src/rsi/reference_solvers/{solver_name}"
        files = {f"{dest}/{version}/{name}": text for name, text in target.items()}
        diff = []
        for name in ("manifest.json", "solver.py", "test_solver.py"):
            old, new = base.get(name), target.get(name)
            if old == new:
                continue
            left = f"a/{dest}/{base_version if old is not None else version}/{name}"
            right = f"b/{dest}/{version if new is not None else base_version}/{name}"
            diff.append(f"diff --git {left} {right}\n")
            if old is None:
                diff.append("new file mode 100644\n")
                left = "/dev/null"
            elif new is None:
                diff.append("deleted file mode 100644\n")
                right = "/dev/null"
            for line in difflib.unified_diff((old or "").splitlines(keepends=True),
                                             (new or "").splitlines(keepends=True), left, right):
                diff.append(line)
                if not line.endswith("\n"):
                    diff.append("\n\\ No newline at end of file\n")
        return {"files": files, "diff": "".join(diff), "base_version": base_version}


_runtime: RSIRuntime | None = None


def get_runtime() -> RSIRuntime:
    global _runtime
    if _runtime is None:
        _runtime = RSIRuntime(frontdesk_env=os.getenv("RSI_FRONTDESK_ENV", "real"))
    return _runtime


async def shutdown_runtime() -> None:
    if _runtime and _runtime._frontdesk:
        run = _runtime._frontdesk
        run.stop_requested = True
        # A start RPC may still be checking MCP readiness before spawning its task.
        async with _runtime._mutating:
            pass
        if run.task:
            await asyncio.shield(run.task)
    close_runtime()


def close_runtime() -> None:
    global _runtime
    if _runtime is not None:
        _runtime.ledger.close()
        _runtime = None
