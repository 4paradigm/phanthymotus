"""Versioned Python solvers, shared by both MCP bundles (Python 3.8+).

Only the operator can stage code in solvers_root. Subprocesses contain faults,
not hostile code: they are NOT a filesystem, network or privilege boundary.
An entrypoint is solver:solve (or just solve), taking and returning one JSON
object. The manifest schema describes the input (Draft 7). Only the worker
imports staged code. Files and each IPC stream are capped at 1 MiB.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path

_MAX_BYTES = 1024 * 1024
_NAME = re.compile(r"[a-zA-Z0-9._-]+")
_ADMIN_ACTIONS = ("validate", "activate", "rollback")


def _worker() -> None:
    request = json.load(sys.stdin)
    if os.name == "posix":
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        cpu_s = math.ceil(request["timeout_s"]) + 5
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        if sys.platform == "linux":
            resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    schema = request["schema"]
    if schema:
        from jsonschema import Draft7Validator
        Draft7Validator.check_schema(schema)
        if "inputs" in request:
            Draft7Validator(schema).validate(request["inputs"])
    sys.path.insert(0, os.getcwd())
    import solver
    solve = getattr(solver, request["entrypoint"])
    if not callable(solve):
        raise TypeError("solver entrypoint must be callable")
    if "inputs" in request:
        json.dump(solve(request["inputs"]), sys.stdout, allow_nan=False)
    else:
        import pytest
        # No pytest capture files: both streams must go through the cap below.
        status = pytest.main(["-q", "-s", "-p", "no:cacheprovider", "test_solver.py"])
        if status:
            sys.exit(status)
    if "inputs" not in request:
        print("\nvalidation complete")


def _component(value: str) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value) or value in (".", ".."):
        raise ValueError("invalid solver name or version")
    return value


def _read(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_BYTES:
        raise ValueError(f"missing, unsafe or oversized {path.name}")
    with path.open("rb") as f:
        data = f.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError(f"oversized {path.name}")
    return data


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)


def _collect(proc: subprocess.Popen, deadline: float) -> bytes:
    """Drain both pipes concurrently; communicate() buffers unbounded output."""
    out, err = bytearray(), bytearray()
    with selectors.DefaultSelector() as pipes:
        pipes.register(proc.stdout, selectors.EVENT_READ, out)
        pipes.register(proc.stderr, selectors.EVENT_READ, err)
        while pipes.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("solver timeout")
            for key, _ in pipes.select(remaining):
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    pipes.unregister(key.fd)
                elif len(key.data) + len(chunk) > _MAX_BYTES:
                    raise ValueError("solver output limit exceeded")
                else:
                    key.data.extend(chunk)
    try:
        status = proc.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        raise TimeoutError("solver timeout") from None
    if status:
        detail = (err or out)[-512:].decode("utf-8", "replace")
        raise ValueError(f"solver exited {status}: {detail}")
    return bytes(out)


class SolverRuntime:
    """One in-flight operation per card; stop never waits for that operation."""

    def __init__(self, root: str, kind: str):
        self.root = Path(root).resolve()
        self.kind = kind
        self._busy = threading.Lock()
        self._lock = threading.Lock()
        self._proc = None
        self._stopped = self._closed = False

    def stop(self, *, shutdown: bool = False) -> None:
        with self._lock:
            self._stopped = True
            self._closed |= shutdown
            if self._proc is not None:
                _kill(self._proc)

    def _call(self, files: dict, manifest: dict, inputs: dict | None) -> bytes:
        request = {k: manifest[k] for k in ("schema", "entrypoint", "timeout_s")}
        if inputs is not None:
            request["inputs"] = inputs
        payload = json.dumps(request, allow_nan=False).encode()
        if len(payload) > _MAX_BYTES:
            raise ValueError("solver input limit exceeded")
        # Run exactly the reviewed bytes, never import from a mutable version
        # directory (including stale pyc files). A file for stdin avoids a
        # blocked pipe write if the worker dies or loops before reading.
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryFile() as stdin:
            for name, data in files.items():
                (Path(cwd) / name).write_bytes(data)
            stdin.write(payload)
            stdin.seek(0)
            env = {"PATH": os.defpath, "HOME": cwd, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                   "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
            timeout = manifest["timeout_s"] if inputs is not None else 30
            deadline = time.monotonic() + timeout
            with self._lock:
                if self._stopped:
                    raise ValueError("solver stopped")
                self._proc = proc = subprocess.Popen(
                    [sys.executable, "-I", "-B", str(Path(__file__).resolve())],
                    cwd=cwd, env=env, start_new_session=True, stdin=stdin,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            with proc:
                try:
                    return _collect(proc, deadline)
                finally:
                    with self._lock:
                        self._proc = None
                        _kill(proc)

    def _snapshot(self, folder: Path, version: str) -> tuple:
        directory = folder / _component(version)
        if directory.is_symlink():
            raise ValueError("unsafe solver version")
        files = {key: _read(directory / key) for key in ("manifest.json", "solver.py")}
        test = directory / "test_solver.py"
        if test.exists() or test.is_symlink():
            files[test.name] = _read(test)
        m = json.loads(files["manifest.json"])
        if (not isinstance(m, dict) or m.get("name") != folder.name or m.get("version") != version
                or m.get("kind") != self.kind or not isinstance(m.get("schema"), dict)
                or type(m.get("timeout_s")) not in (float, int) or not 0 < m["timeout_s"] <= 60):
            raise ValueError("invalid solver manifest or kind mismatch")
        entry = m.get("entrypoint")
        if not isinstance(entry, str) or not re.fullmatch(r"(?:solver(?:\.py)?:)?[A-Za-z_]\w*", entry):
            raise ValueError("invalid solver entrypoint")
        m["entrypoint"] = entry.split(":")[-1]
        digest = hashlib.sha256(b"".join(hashlib.sha256(b).digest() for b in files.values()))
        return files, m, {"version": version, "sha256": digest.hexdigest()}

    def _publish(self, path: Path, state: dict) -> None:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as tmp:
            json.dump(state, tmp)
        try:
            with self._lock:
                if self._stopped:
                    raise ValueError("solver stopped")
                os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def execute(self, action: str, name: str, version: str = "", inputs: dict | None = None) -> dict:
        folder = self.root / _component(name)
        if folder.is_symlink():
            raise ValueError("unsafe solver directory")
        if action == "list_versions":
            return {"versions": sorted(p.name for p in folder.iterdir()
                                       if _NAME.fullmatch(p.name) and not p.is_symlink()
                                       and (p / "manifest.json").is_file()
                                       and not (p / "manifest.json").is_symlink()) if folder.is_dir() else []}
        if action != "info":
            with self._lock:
                if self._closed:
                    raise ValueError("solver shut down")
                if not self._busy.acquire(blocking=False):
                    raise ValueError("solver busy")
                self._stopped = False
        try:
            pointer = folder / "active.json"
            state = json.loads(_read(pointer)) if pointer.exists() else {}
            active, previous = state.get("active"), state.get("previous")
            if action == "info":
                return {"active": active and active["version"], "previous": previous and previous["version"],
                        "busy": self._busy.locked()}
            if action in ("validate", "activate"):
                files, manifest, new = self._snapshot(folder, version)
                if not files.get("test_solver.py", b"").strip():
                    raise ValueError("non-empty test_solver.py required")
                if active and active["version"] == version and new != active:
                    raise ValueError("active version changed; stage a new version")
                if not self._call(files, manifest, None).endswith(b"\nvalidation complete\n"):
                    raise ValueError("validation interrupted")
                if action == "activate" and new != active:
                    self._publish(pointer, {"active": new, "previous": active})
            elif action in ("run", "rollback"):
                # Reverting the very first activation restores the unloaded state.
                if action == "rollback" and "previous" in state and previous is None:
                    self._publish(pointer, {"active": None})
                    return {"version": None}
                ref = active if action == "run" else previous
                if not ref:
                    raise ValueError("no active solver" if action == "run" else "no previous version")
                version = ref["version"]
                files, manifest, reviewed = self._snapshot(folder, version)
                if ref != reviewed:
                    raise ValueError("solver changed since validation")
                if action == "run":
                    if not isinstance(inputs, dict):
                        raise ValueError("inputs must be an object")
                    result = json.loads(self._call(files, manifest, inputs))
                    json.dumps(result, allow_nan=False)
                    if not isinstance(result, dict):
                        raise ValueError("solver result must be an object")
                    return {"version": version, "result": result}
                self._publish(pointer, {"active": previous})
            else:
                raise ValueError("unknown solver action")
            return {"version": version}
        finally:
            if action != "info":
                self._busy.release()


class SolverCard:
    # ActuCore dispatch splits only once: PREFIX=solver, tool=runner.
    PREFIX = "solver"
    KIND = "control"
    ACTIONS = ("info", "list_versions", "run", "stop", *_ADMIN_ACTIONS)
    EXTRA_INPUTS = {}

    def __init__(self, cfg: dict, executor):
        self.cfg, self.executor = cfg, executor
        self.name = cfg.get("solver_name", "default")
        self.runtime = SolverRuntime(cfg.get("solvers_root", f"/models/solvers/{self.KIND}"), self.KIND)

    def get_tools(self) -> list:
        name = {"type": "string", "pattern": "^[a-zA-Z0-9._-]+$"}
        return [{
            "name": "runner", "type": "processor", "multiInstance": False,
            "description": f"Run a staged {self.KIND} solver on demand; never sends driver commands.",
            "inputSchema": {
                "type": "object", "required": ["action"],
                "properties": {"action": {"type": "string",
                                          "enum": [a for a in self.ACTIONS if a not in _ADMIN_ACTIONS]},
                               "solver_name": name, "inputs": {"type": "object"},
                               **self.EXTRA_INPUTS},
                # Activation, tests and rollback belong to the gated loader, not the LLM.
                "x-action-params": {
                    "info": {"params": ["solver_name"], "readOnly": True},
                    "list_versions": {"params": ["solver_name"], "readOnly": True},
                    "run": {"params": ["solver_name", "inputs", *self.EXTRA_INPUTS]},
                },
            },
            "configSchema": {"type": "object", "properties": {
                "solver_name": {**name, "scope": "shared", "default": self.name},
            }},
        }]

    def dispatch(self, name: str, args: dict) -> dict | None:
        action = args.get("action") or name
        if action not in self.ACTIONS:
            return None
        if action in _ADMIN_ACTIONS:
            expected = os.environ.get("RSI_SOLVER_ADMIN_TOKEN")
            supplied = args.get("operator_token")
            if expected and (not isinstance(supplied, str)
                             or not hmac.compare_digest(supplied.encode(), expected.encode())):
                raise ValueError("admin token required")
        if action == "stop":
            self.runtime.stop()
            return {"state": "stopped"}
        solver = args.get("solver_name", self.name)
        try:
            if action == "run":
                response = self.run(solver, args)
            else:
                response = self.runtime.execute(action, solver, args.get("version", ""))
            return {"state": "idle" if action == "info" else "ok", "solver_name": solver, **response}
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            return {"state": "error", "message": str(exc)[:1024]}

    def shutdown(self) -> None:
        self.runtime.stop(shutdown=True)


if __name__ == "__main__":
    _worker()
