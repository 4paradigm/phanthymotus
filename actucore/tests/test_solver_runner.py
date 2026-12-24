"""Exercise the real worker through ActuCore MCP; no driver, ROS or robot."""
import json
import os
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# The ActuCore images copy these shared modules flat, alongside main.py.
sys.path.insert(0, str(ROOT.parent / "perception" / "utils"))

import solver_runtime
from plugins.solver_runner import SolverRunnerPlugin


def stage(root, version="v1", body=None, tests="def test_ok(): assert True", **overrides):
    folder = root / "pick" / version
    folder.mkdir(parents=True)
    manifest = dict(name="pick", version=version, entrypoint="solver:solve",
                    kind="control", timeout_s=3, schema={})
    manifest.update(overrides)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "solver.py").write_text(body or f"def solve(x): return {{'plan': [{version!r}, x]}}")
    if tests is not None:
        (folder / "test_solver.py").write_text(tests)
    return folder


@pytest.fixture
def call(tmp_path, monkeypatch):
    monkeypatch.delenv("RSI_SOLVER_ADMIN_TOKEN", raising=False)
    plugin = SolverRunnerPlugin({"solvers_root": tmp_path, "solver_name": "pick"}, None)
    return lambda action, **kw: plugin.dispatch("runner", {"action": action, **kw})


def test_disabled_discovery_and_dispatch(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "rclpy.executors", types.ModuleType("rclpy.executors"))
    from main import ActuCoreBundle, _brief
    assert "secret" not in _brief({"operator_token": "secret"})
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())["plugins"]["solver_runner"]
    assert cfg["enabled"] is False
    bundle = ActuCoreBundle({"plugins": {"solver_runner": cfg}}, None)
    assert bundle.get_all_tools() == []
    cfg.update(enabled=True, solvers_root=tmp_path)
    bundle = ActuCoreBundle({"plugins": {"solver_runner": cfg}}, None)
    tool, = bundle.get_all_tools()
    assert tool["name"] == "solver_runner" and tool["type"] == "processor"
    assert tool["configSchema"]["properties"]["solver_name"]["scope"] == "shared"
    schema = tool["inputSchema"]
    assert schema["properties"]["action"]["enum"] == ["info", "list_versions", "run", "stop"]
    assert not {"validate", "activate", "rollback"} & schema["x-action-params"].keys()
    assert "operator_token" not in schema["properties"]
    assert bundle.dispatch("solver_runner", {"action": "info"})["active"] is None
    assert not list(tmp_path.iterdir())
    bundle.shutdown()
    assert "shut down" in bundle.dispatch("solver_runner", {"action": "run"})["message"]


def test_fallen_extraction_requires_a_nonempty_tron2_plan(tmp_path, monkeypatch):
    plugin = SolverRunnerPlugin({"solvers_root": tmp_path}, None)
    result = dict(mode="extract", pose_type="fallen", extract_plan=[{"action": "extract_entry"}])
    monkeypatch.setattr(plugin.runtime, "execute", lambda *a, **kw: {"result": result})
    name = "tron2_bottle_grasp"
    assert plugin.run(name, {})["result"] == result
    with pytest.raises(ValueError, match="plan or target"):
        plugin.run("pick", {})
    for bad in ([], {}, "move", None):
        result["extract_plan"] = bad
        with pytest.raises(ValueError, match="extraction plan"):
            plugin.run(name, {})


def test_admin_token_is_required_only_for_operator_actions(tmp_path, call, monkeypatch):
    stage(tmp_path)
    monkeypatch.setenv("RSI_SOLVER_ADMIN_TOKEN", "operator-test")
    for action in ("validate", "activate", "rollback"):
        for token in (None, "wrong", 42):
            with pytest.raises(ValueError, match="^admin token required$"):
                call(action, version="v1", operator_token=token)
    assert call("info")["active"] is None
    for action in ("validate", "activate"):
        assert call(action, version="v1", operator_token="operator-test")["state"] == "ok"
    assert call("run")["version"] == "v1"
    assert call("rollback", operator_token="operator-test")["version"] is None


@pytest.mark.parametrize("tests", [None, "", "  \n"])
def test_gate_requires_nonempty_tests_before_import(tmp_path, call, tests):
    stage(tmp_path, tests=tests, body="raise AssertionError('must not import')")
    for action in ("validate", "activate"):
        assert "test_solver.py" in call(action, version="v1")["message"]
    assert call("info")["active"] is None


def test_kill_does_not_signal_a_reaped_worker(monkeypatch):
    sent = []
    monkeypatch.setattr(os, "killpg", lambda pid, sig: sent.append(pid))
    solver_runtime._kill(types.SimpleNamespace(pid=123, poll=lambda: 0))
    assert not sent


def test_worker_cpu_limit_and_token_isolation(tmp_path, call, monkeypatch):
    monkeypatch.setenv("RSI_SOLVER_ADMIN_TOKEN", "worker-test")
    stage(tmp_path, timeout_s=1.25, body=(
        "import os, resource\n"
        "def solve(x):\n"
        "    assert 'RSI_SOLVER_ADMIN_TOKEN' not in os.environ\n"
        "    return {'plan': resource.getrlimit(resource.RLIMIT_CPU)}"))
    assert call("activate", version="v1", operator_token="worker-test")["state"] == "ok"
    assert call("run")["result"]["plan"] == [7, 7]


def test_activation_persists_and_rollback_is_exact(tmp_path, call):
    stage(tmp_path, tests="from solver import solve\ndef test_old(): assert solve({})['plan'][0] == 'v1'")
    stage(tmp_path, "v2")
    assert call("list_versions")["versions"] == ["v1", "v2"]
    assert call("validate", version="v1")["state"] == "ok"
    assert call("run")["state"] == "error"
    for v in ("v1", "v2", "v2"):
        assert call("activate", version=v)["state"] == "ok"
        assert call("run", inputs={"goal": 42})["result"] == {"plan": [v, {"goal": 42}]}
    assert call("info")["previous"] == "v1"
    assert call("rollback")["version"] == "v1"
    other = SolverRunnerPlugin({"solvers_root": tmp_path}, None)
    assert other.dispatch("run", {"solver_name": "pick"})["version"] == "v1"


@pytest.mark.parametrize("unsafe", ["", ".", "..", "../x", "/x", "a/b", "a\\b", "a\n", None])
def test_rejects_unsafe_components(call, unsafe):
    assert "invalid" in call("list_versions", solver_name=unsafe)["message"]
    assert "invalid" in call("activate", version=unsafe)["message"]


def test_symlink_and_post_gate_edits_cannot_run(tmp_path, call):
    folder = stage(tmp_path)
    (folder.parent / "alias").symlink_to(folder, target_is_directory=True)
    assert call("list_versions")["versions"] == ["v1"]
    assert call("validate", version="alias")["state"] == "error"
    assert call("activate", version="v1")["state"] == "ok"
    (folder / "solver.py").write_text("def solve(x): return {'target': [0]}")
    assert "changed" in call("run")["message"]
    assert "changed" in call("activate", version="v1")["message"]
    (folder / "test_solver.py").unlink()
    (folder / "test_solver.py").symlink_to(folder / "solver.py")
    assert call("activate", version="v1")["state"] == "error"


@pytest.mark.parametrize("change", [{"kind": "perception"}, {"timeout_s": False},
                                    {"timeout_s": float("nan")}, {"entrypoint": "os:system"},
                                    {"entrypoint": "missing"}, {"schema": {"type": "bad"}}])
def test_bad_manifest_fails_closed(tmp_path, call, change):
    stage(tmp_path, **change)
    assert call("activate", version="v1")["state"] == "error"
    assert call("info")["active"] is None


def test_gate_rejects_failing_tests_and_invalid_inputs(tmp_path, call):
    stage(tmp_path, schema={"type": "object", "required": ["target"]})
    stage(tmp_path, "v2", tests="def test_bad(): assert False")
    assert call("activate", version="v1")["state"] == "ok"
    for action in ("validate", "activate"):
        assert "failed" in call(action, version="v2")["message"]
    assert call("run")["state"] == "error"
    assert call("run", inputs={"target": 1})["version"] == "v1"


@pytest.mark.parametrize("bad,expected", [
    ("os._exit(19)", "exited 19"), ("time.sleep(30)", "timeout"),
    ("print('x' * 2000000)", "limit"), ("print('x' * 2000000, file=sys.stderr)", "limit"),
    ("return {'success': True}", "plan or target"),
])
def test_fault_is_bounded_and_next_request_recovers(tmp_path, call, bad, expected):
    stage(tmp_path, body=("import sys, os, time\ndef solve(x):\n    if x: " + bad +
                          "\n    return {'target': [1,2,3]}"), timeout_s=1)
    assert call("activate", version="v1")["state"] == "ok"
    assert expected in call("run", inputs={"bad": True})["message"]
    assert call("run")["result"] == {"target": [1, 2, 3]}


def test_stop_kills_worker_group_without_locking_out_dispatch(tmp_path, call, monkeypatch):
    stage(tmp_path, body="import time\ndef solve(x): time.sleep(30)", timeout_s=30)
    assert call("activate", version="v1")["state"] == "ok"
    ready = threading.Event()
    collect = solver_runtime._collect

    def observe(proc, deadline):
        assert os.getpgid(proc.pid) == proc.pid
        ready.set()
        return collect(proc, deadline)

    monkeypatch.setattr(solver_runtime, "_collect", observe)
    with ThreadPoolExecutor() as pool:
        run = pool.submit(call, "run")
        assert ready.wait(3)
        assert call("info")["busy"] is True
        assert call("activate", version="v1")["state"] == "error"
        assert call("stop")["state"] == "stopped"
        assert run.result(timeout=3)["state"] == "error"


def test_first_activation_can_be_reverted_to_unloaded(tmp_path, call):
    stage(tmp_path)
    assert call("activate", version="v1")["state"] == "ok"
    assert call("rollback")["version"] is None
    assert call("info")["active"] is None
    assert call("run")["state"] == "error"


def test_stop_during_snapshot_prevents_process_launch(tmp_path, call, monkeypatch):
    stage(tmp_path)
    original = solver_runtime.SolverRuntime._snapshot

    def interrupt(*args):
        snapshot = original(*args)
        call("stop")
        return snapshot

    monkeypatch.setattr(solver_runtime.SolverRuntime, "_snapshot", interrupt)
    assert "stopped" in call("activate", version="v1")["message"]
    assert call("info")["active"] is None


def test_early_success_exit_cannot_bypass_gate(tmp_path, call):
    stage(tmp_path, body="import os; os._exit(0)")
    assert "interrupted" in call("activate", version="v1")["message"]
    assert call("info")["active"] is None
