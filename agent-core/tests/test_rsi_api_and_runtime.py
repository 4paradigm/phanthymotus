"""Native RUA fixtures, dashboard routes and real isolated Python workers; no hardware."""
import io
import json
import math
import shutil
import sqlite3
import subprocess
import sys
from contextlib import asynccontextmanager, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from api import rsi
from rsi import Candidate, Episode, EpisodeLedger, GateResult, HybridResetter, Operator, RSILoopOrchestrator, Verdict
from rsi.reflector import RSIReflector, stage_l3_solver
from rsi.runtime import MCPError, MCPHotLoader, RSIRuntime

ROOT = Path(__file__).resolve().parents[2]
REFS = ROOT / "agent-core/src/rsi/reference_solvers"
sys.path.insert(0, str(ROOT))
try:
    from perception.utils.solver_runtime import SolverRuntime
finally:
    sys.path.pop(0)

ABORT = {"kind": "contact", "closest_pair": ["palm", "table"], "min_clearance_m": -.001}
VERSION = {"l1_sop": "a", "l3_solver": "1"}
CHANGE = {"kind": "control", "solver_name": "pick"}


def sample(idx, *, mode="l3_solver", env="real", version=VERSION, fail=False):
    return Episode(f"e{idx}", "bottle", "batch", mode, version, env, 10+idx, 15+idx,
                   {"safety_aborts": [ABORT] if fail else []},
                   Verdict(not fail, "lift" if fail else "post_place", "collision" if fail else None, 5))


def test_real_agent_db_shape_and_tool_receipts(tmp_path):
    with closing(sqlite3.connect(tmp_path / "agent.db")) as db, closing(EpisodeLedger(tmp_path)) as ledger:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE conversations(id TEXT PRIMARY KEY,title,status,summary,turn_count,tool_call_count,
                                       last_error,created_at,updated_at,total_input_tokens,total_output_tokens);
            CREATE TABLE messages(id,conversation_id,seq,role,turn_index,blocks_json,usage_json,elapsed_s,created_at);
            CREATE TABLE observations(obs_id,conversation_id,camera,width,height,bytes,created_at);
            INSERT INTO conversations VALUES ('a','bottle','idle','',1,2,NULL,10,20,100,5);
            INSERT INTO conversations VALUES ('b','bottle','idle','answer',1,0,NULL,10,20,100,5);
            INSERT INTO conversations VALUES ('c','bottle','running','',1,1,NULL,10,20,100,5);
            INSERT INTO observations VALUES ('o1','a','left',640,480,32768,12);
        """)
        messages = [
            (2, "user", {"type": "tool_result", "tool_use_id": "r1", "result": {"status": "ok"}}, .07),
            (1, "assistant", {"type": "tool_use", "name": "observe", "id": "r1", "input": {}}, .6),
            (3, "assistant", {"type": "tool_use", "name": "transfer_upright", "id": "r2"}, .5),
            (4, "user", {"type": "tool_result", "tool_use_id": "r2", "elapsed_s": .35, "is_error": False,
                         "result": {"status": "completed"}, "verification": {"status": "verified", "reason": "placed"}}, None),
        ]
        for seq, role, block, elapsed in messages:
            db.execute("INSERT INTO messages VALUES (?,'a',?,?,0,?,NULL,?,11)",
                       (seq, seq, role, json.dumps([block]), elapsed))
        assert ledger.import_rua(db) == 2
        e = ledger.get("rua:a")
        assert e.mode == "rua" and e.env == "real" and e.duration_s == 10
        assert [call["name"] for call in e.trace] == ["observe", "transfer_upright"]
        assert [call["latency_ms"] for call in e.trace] == [70, 350]
        assert e.trace[1]["decision_latency_ms"] == 500 and e.verdict.success
        assert e.verdict.judge_evidence["observations"][0]["bytes"] == 32768 and not e.keyframes
        assert ledger.get("rua:b").verdict.failure_tag == "unverified"
        assert ledger.get("rua:c") is None
        db.execute("UPDATE messages SET blocks_json=? WHERE seq=4", (json.dumps([{
            "type": "tool_result", "tool_use_id": "r2", "is_error": True,
            "result": {"status": "error", "code": "guard", "data": {"safety_aborts": [ABORT]}}}]),))
        ledger.import_rua(db, task_id="water", env="sim")
        e = ledger.get("rua:a")
        assert not e.verdict.success and e.aborted and e.trace[1]["error"] == "guard"
        assert len(ledger.recent("water", env="sim", mode="rua")) == 2
        db.commit()
        assert ledger.import_rua(tmp_path / "agent.db") == 2
        with pytest.raises(sqlite3.OperationalError):
            ledger.import_rua(tmp_path / "nonexistent.db")
        assert not (tmp_path / "nonexistent.db").exists()
        assert len(ledger.recent("bottle", env="real", mode="rua")) == 2


async def test_reflector_diagnostics_and_strict_routing(tmp_path):
    with closing(EpisodeLedger(tmp_path)) as ledger:
        ledger.save(sample(1, fail=True), {"pre_grasp": b"image"})
        ledger.save(sample(2))
        proposals = [{"operator": op.name, "version": "v2", "changes": CHANGE if op == Operator.L3_SOLVER
                      else {"target": "revised"}} for op in reversed(list(Operator))]
        llm = AsyncMock(return_value={"candidates": proposals})
        reflector = RSIReflector(ledger, llm)
        choices = await reflector.recent("bottle", env="real")
        assert [c.operator for c in choices] == list(Operator)
        payload, = llm.await_args.args
        assert payload["sr"] == .5
        assert payload["failures"]["collision"] == {"count": 1, "safety_aborts": {"contact": 1},
            "stage_reached": {"lift": 1}, "cycle_time_s": [5], "keyframes": {"pre_grasp": 1}}
        for invalid in ({"operator": "L0"}, {"changes": {}}, {"version": "../v2"}, {"extra": 1},
                        {"changes": {"kind": "other", "solver_name": "x"}}):
            llm.return_value = {"candidates": [{**proposals[1], **invalid}]}
            with pytest.raises(ValueError):
                await reflector([sample(1)])


def stage(root, version="v1", name="pick", code="def solve(x): return {'target': [1]}\n"):
    manifest = {"name": name, "version": version, "entrypoint": "solve", "schema": {},
                "kind": "control", "timeout_s": 3}
    return stage_l3_solver(root, name, version, manifest, code, "def test_ok(): assert True\n")


def test_staging_is_atomic_and_confined(tmp_path, monkeypatch):
    for name in ("..", "a/b", "/other", "bad\n"):
        with pytest.raises(ValueError):
            stage(tmp_path, name=name)
        with pytest.raises(ValueError):
            stage(tmp_path, version=name)
    with pytest.raises(ValueError):
        stage(tmp_path, code="瓶"*400000)
    (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        stage(tmp_path, name="link")
    first = stage(tmp_path)
    with pytest.raises(FileExistsError):
        stage(tmp_path)
    assert set(p.name for p in first.iterdir()) == {"manifest.json", "solver.py", "test_solver.py"}
    def interrupt(*args):
        assert not (first.parent / "v2").exists()
        raise OSError("interrupted")
    monkeypatch.setattr(Path, "rename", interrupt)
    with pytest.raises(OSError):
        stage(tmp_path, "v2")
    assert list(first.parent.iterdir()) == [first]


def devices():
    return {"ac": {"online": True, "tools": ["solver_runner"], "name": "ActuCore"},
            "vision": {"online": True, "tools": ["solver_runner"], "name": "Perception Stack"},
            "guard": {"online": True, "tools": ["safety_guard"]}}


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    root = tmp_path / "solvers"
    stage(root / "control")
    stage(root / "control", "v2")
    worker = SolverRuntime(root / "control", "control")
    calls, state = [], {"motion_uncertain": True, "recovery": "unconfirmed", "busy": True,
                        "manual_unload_required": False}

    async def invoke(mid, tool, args):
        calls.append((mid, tool, args))
        if tool == "safety_guard":
            assert mid == "guard"
            if args["action"] == "clear_latch":
                assert args["confirm_scene_safe"] is True
                if not state.get("blocked"):
                    state.update(motion_uncertain=False, recovery="idle", busy=False)
            return dict(state)
        assert mid == "ac" and tool == "solver_runner"
        action, name = args["action"], args["solver_name"]
        data = worker.execute(action, name, args.get("version", ""))
        return {"state": "idle" if action == "info" else "ok", "solver_name": name, **data}

    @asynccontextmanager
    async def lifespan(app):
        with closing(EpisodeLedger(tmp_path)) as ledger:
            image = io.BytesIO()
            Image.new("RGB", (16, 16), "blue").save(image, format="JPEG")
            ledger.save(sample(1, fail=True), {"start": image.getvalue()})
            ledger.save(sample(2, version=dict(reversed(list(VERSION.items())))))
            ledger.save(sample(3, mode="rua"))
            ledger.save(sample(4, env="sim"))
            ledger.save(sample(5, version={"l3_solver": "2"}))
            robot = HybridResetter(AsyncMock(), x_bounds=(0, 1), y_bounds=(0, 1), alert=lambda e: None)
            robot.paused = True
            loop = RSILoopOrchestrator(ledger=ledger, runner=AsyncMock(), reflector=AsyncMock(),
                                       gate=AsyncMock(return_value=GateResult(True, True, 4, 0)),
                                       loader=AsyncMock(), resetter=robot, max_iterations=7)
            service = RSIRuntime(ledger, root, orchestrator=loop, mcp_call=invoke, registry=devices())
            monkeypatch.setattr(rsi, "get_runtime", lambda: service)
            yield

    api, app = FastAPI(), FastAPI(lifespan=lifespan)
    api.include_router(rsi.router)
    app.mount("/api", api)
    with TestClient(app) as client:
        yield client, calls, state


def test_api_episodes_filters_scorecards_and_keyframes(dashboard, tmp_path):
    client, _, _ = dashboard
    url = "/api/rsi/episodes"
    rows = client.get(url + "?task_id=bottle&mode=l3_solver&env=real&limit=2").json()["episodes"]
    assert [r["episode_id"] for r in rows] == ["e5", "e2"]
    for invalid in ("?limit=0", "?limit=501", "?mode=bogus", "?env=unknown"):
        assert client.get(url + invalid).status_code == 422
    assert client.get(url + "/absent").status_code == 404
    record = client.get(url + "/e1").json()
    assert record["duration_s"] == 5 and record["safety_aborts"] == [ABORT]
    assert {"verdict", "telemetry_summary", "trace"} <= record.keys()
    frame = url + "/e1/keyframe/"
    jpeg = client.get(frame + "start")
    assert jpeg.headers["content-type"] == "image/jpeg" and jpeg.content.startswith(b"\xff\xd8")
    for bad in ("missing", "%2e%2e", "..%2Fsecret", "%5Csecret"):
        assert client.get(frame + bad).status_code == 404
    path = tmp_path / record["keyframes"]["start"]["path"]
    path.write_bytes(b"corrupt")
    assert client.get(frame + "start").status_code == 404
    path.unlink()
    outside = tmp_path / "untrusted.jpg"
    outside.write_bytes(jpeg.content)
    path.symlink_to(outside)
    assert client.get(frame + "start").status_code == 404
    cards = client.get("/api/rsi/scorecards?task_id=bottle").json()["scorecards"]
    assert len(cards) == 4 and sum(row["total_episodes"] for row in cards) == 5
    assert next(c["sr"] for c in cards if c["total_episodes"] == 2) == .5


def test_api_status_and_explicit_clearance(dashboard, monkeypatch):
    monkeypatch.setenv("SAFETY_OPERATOR_TOKEN", "guard-test")
    monkeypatch.setenv("RSI_SOLVER_ADMIN_TOKEN", "solver-test")
    client, calls, state = dashboard
    status = client.get("/api/rsi/status").json()
    assert status["operator_paused"] and status["hard_latch"] and not status["running"]
    assert status["solver_runner"] == {"control": True, "perception": True} and status["safety_guard"]
    assert status["budgets"]["max_iterations"] == 7
    url = "/api/rsi/clear-pause"
    for value in ("true", 1, False, None):
        assert client.post(url, json={"confirm_scene_safe": value}).status_code == 422
    assert len(calls) == 1
    state["blocked"] = True
    assert client.post(url, json={"confirm_scene_safe": True}).status_code == 502
    assert client.get("/api/rsi/status").json()["operator_paused"]
    state["blocked"] = False
    assert client.post(url, json={"confirm_scene_safe": True}).json()["driver_cleared"]
    status = client.get("/api/rsi/status").json()
    assert status["operator_paused"] is status["hard_latch"] is False
    for _, _, args in calls:
        assert args.get("operator_token") == ("guard-test" if args["action"] == "clear_latch" else None)


def test_api_solver_switch_and_applicable_pr_export(dashboard, tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_SOLVER_ADMIN_TOKEN", "solver-test")
    monkeypatch.setenv("SAFETY_OPERATOR_TOKEN", "guard-test")
    client, calls, _ = dashboard
    url = "/api/rsi/solvers/control/pick"
    assert client.post(url + "/activate", json={"version": "../bad"}).status_code == 422
    assert client.post(url + "/activate", json={"version": "v1", "ignore": True}).status_code == 422
    assert not calls
    for v in ("v1", "v2"):
        assert client.post(url + "/activate", json={"version": v}).json()["version"] == v
        assert [args["action"] for _, _, args in calls[-3:]] == ["info", "validate", "activate"]
    card, = client.get("/api/rsi/solvers").json()["solvers"]
    assert card["active"] == "v2" and card["previous"] == "v1" and card["versions"] == ["v1", "v2"]
    assert client.post(url + "/rollback").json()["version"] == "v1"
    for _, _, args in calls:
        assert args.get("operator_token") == (None if args["action"] == "info" else "solver-test")
    assert client.get("/api/rsi/status").json()["active_solvers"][0]["active"] == "v1"
    assert client.get(url + "/v3/export-diff").status_code == 404
    response = client.get(url + "/v1/export-diff").json()
    assert response["base_version"] is None and response["diff"].count("new file mode 100644") == 3
    assert len(response["files"]) == 3 and "active.json" not in response["diff"]
    assert "--- /dev/null" in response["diff"] and "+def solve(x)" in response["diff"]
    if shutil.which("git"):
        subprocess.run(["git", "apply", "--check", "-"], input=response["diff"], text=True, cwd=tmp_path, check=True)
    src = tmp_path / "solvers/control/pick/v1/solver.py"
    src.unlink()
    src.symlink_to(__file__)
    assert client.get(url + "/v1/export-diff").status_code == 404


def test_export_prefers_verified_history_then_natural_predecessor(tmp_path):
    root = tmp_path / "control"
    first = stage(root)
    second = stage(root, "v2", code="def solve(x): return 2")
    stage(root, "v10", code="def solve(x): return 10")
    (stage(root, "v9") / "manifest.json").write_text('{}')
    pointer = first.parent / "active.json"
    with closing(EpisodeLedger(tmp_path)) as ledger:
        service = RSIRuntime(ledger, tmp_path)
        export = service.export_solver_pr_diff
        auto = export("control", "pick", "v10")
        assert auto["base_version"] == "v2"
        assert auto["diff"].count("\\ No newline at end of file") == 2
        assert "/test_solver.py" not in auto["diff"] and len(auto["files"]) == 3
        pointer.write_text(json.dumps({"active": {"version": "v10"}, "previous": {"version": "v1"}}))
        assert export("control", "pick", "v10")["base_version"] == "v1"
        assert export("control", "pick", "v10", base_version="v2") == auto
        pointer.write_text("not json")
        assert export("control", "pick", "v10") == auto
        (second / "test_solver.py").unlink()
        removed = export("control", "pick", "v2")
        assert "deleted file mode 100644" in removed["diff"] and "+++ /dev/null" in removed["diff"]
        assert len(removed["files"]) == 2
        added = export("control", "pick", "v10")
        assert "new file mode 100644" in added["diff"] and "--- /dev/null" in added["diff"]
        assert len(added["files"]) == 3


def test_api_predecessor_export_and_invalid_bases(dashboard, tmp_path):
    client, calls, _ = dashboard
    url = "/api/rsi/solvers/control/pick/v2/export-diff"
    root = tmp_path / "solvers/control/pick"
    (root / "v2/solver.py").write_text("def solve(x): return 2\n")
    result = client.get(url).json()
    assert result["base_version"] == "v1"
    assert client.get(url, params={"base_version": "v1"}).json() == result
    dest = "agent-core/src/rsi/reference_solvers/pick"
    assert f"--- a/{dest}/v1/solver.py\n+++ b/{dest}/v2/solver.py\n@@" in result["diff"]
    assert "-def solve(x)" in result["diff"] and "+def solve(x): return 2" in result["diff"]
    assert "new file mode" not in result["diff"] and len(result["files"]) == 3
    assert client.get(url, params={"base_version": "missing"}).status_code == 404
    (root / "alias").symlink_to(root / "v1", target_is_directory=True)
    (root / "v1/manifest.json").write_text(json.dumps({"name": "pick", "version": "v1", "kind": "perception"}))
    for bad in ("v1", "v2", "alias", "active.json", "../v1", "", "x" * 65):
        assert client.get(url, params={"base_version": bad}).status_code == 422
    assert client.get(url).json()["base_version"] is None
    assert not calls


async def test_loader_does_not_rollback_incumbent_on_failed_validation():
    call = AsyncMock(side_effect=[{"state": "idle", "busy": False, "solver_name": "pick",
                                  "active": "v1", "previous": "v0"}, {"state": "error"}])
    loader = MCPHotLoader(call, devices())
    candidate = Candidate(Operator.L3_SOLVER, "v2", CHANGE)
    with pytest.raises(MCPError):
        await loader.activate(candidate)
    assert await loader.rollback(candidate) and call.await_count == 2


async def test_ambiguous_disconnected_or_unconfirmed_guard_never_clears(tmp_path):
    with closing(EpisodeLedger(tmp_path)) as ledger:
        registry = devices()
        call = AsyncMock(return_value={"recovery": "idle"})
        runtime = RSIRuntime(ledger, tmp_path, registry=registry, mcp_call=call)
        with pytest.raises(MCPError):
            await runtime.clear_operator_pause(True)
        registry["guard"]["online"] = False
        with pytest.raises(MCPError):
            await runtime.clear_operator_pause(True)
        registry["guard"]["online"] = True
        registry["another"] = registry["guard"]
        with pytest.raises(MCPError):
            await runtime.clear_operator_pause(True)
        registry.clear()
        with pytest.raises(MCPError):
            await runtime.clear_operator_pause(True)
        assert call.await_count == 1
        local = RSIRuntime(ledger, tmp_path, registry={})
        assert not (await local.clear_operator_pause(True))["driver_cleared"]


async def test_manual_switch_reuses_gate_and_excludes_loop_start(tmp_path):
    with closing(EpisodeLedger(tmp_path)) as ledger:
        runtime = RSIRuntime(ledger, tmp_path, registry=devices(), mcp_call=AsyncMock())
        with pytest.raises(RuntimeError, match="gated RSI loop"):
            await runtime.switch("control", "pick", "v2")

        async def gate(candidate):
            assert candidate == Candidate(Operator.L3_SOLVER, "v2", CHANGE)
            with pytest.raises(RuntimeError, match="operator action"):
                await loop.run()
            with pytest.raises(RuntimeError, match="in progress"):
                await runtime.clear_operator_pause(True)
            return GateResult(True, True, 2, 1)

        loop = RSILoopOrchestrator(ledger=ledger, runner=AsyncMock(), reflector=AsyncMock(),
                                   gate=gate, loader=runtime.loader)
        runtime.attach_loop(loop)
        with pytest.raises(RuntimeError, match="gate rejected"):
            await runtime.switch("control", "pick", "v2")
        runtime.loader.call.assert_not_awaited()


async def test_startup_checks_pause_under_operator_lock(tmp_path):
    with closing(EpisodeLedger(tmp_path)) as ledger:
        loop = RSILoopOrchestrator(ledger=ledger, runner=AsyncMock(), reflector=AsyncMock(),
                                   gate=AsyncMock(), loader=AsyncMock(), resetter=SimpleNamespace(paused=True))
        lock = loop.operator_lock
        lock.acquire = AsyncMock(wraps=lock.acquire)
        with pytest.raises(RuntimeError, match="operator assistance"):
            await loop.run()
        lock.acquire.assert_awaited_once()
        assert not lock.locked() and not loop.running


async def test_loader_undoes_interrupted_first_activation_and_refuses_drift():
    idle = {"state": "idle", "busy": False, "solver_name": "pick", "active": None, "previous": None}
    ok = {"state": "ok", "solver_name": "pick", "version": "v1"}
    call = AsyncMock(side_effect=[idle, ok, TimeoutError(), dict(idle, active="v1"),
                                  dict(ok, version=None), idle, ok, ok, dict(idle, active="v3")])
    loader = MCPHotLoader(call, devices())
    candidate = Candidate(Operator.L3_SOLVER, "v1", CHANGE)
    with pytest.raises(MCPError):
        await loader.activate(candidate)
    assert await loader.rollback(candidate)
    assert call.await_args.args[2]["action"] == "rollback"
    assert await loader.activate(candidate)
    assert not await loader.rollback(candidate)
    assert call.await_args.args[2]["action"] == "info"


def test_invalid_active_pointer_does_not_hide_other_solvers(tmp_path):
    with closing(EpisodeLedger(tmp_path)) as ledger:
        broken = stage(tmp_path / "control").parent
        stage(tmp_path / "control", name="second")
        (broken / "active.json").write_text("not JSON")
        rows = RSIRuntime(ledger, tmp_path).solvers()
        assert len(rows) == 2 and rows[0]["pointer_error"] and rows[0]["active"] is None
        assert rows[1]["solver_name"] == "second"


async def test_default_singleton_resolves_local_mcp_and_parses_json(monkeypatch, tmp_path):
    monkeypatch.delenv("RSI_SOLVER_ADMIN_TOKEN", raising=False)
    from rsi import runtime

    registry = {"cam": {"name": "custom", "online": True, "tools": ["solver_runner"]},
                "remote": {"online": True, "transport": "peer", "tools": ["safety_guard"]}}
    config = SimpleNamespace(DB_PATH=tmp_path / "core.db", main={"services": {"mcp": [
        {"id": "cam", "category": "perception"}]}})
    call = AsyncMock(return_value=json.dumps({"state": "ok", "solver_name": "locate", "version": "v1"}))
    client = SimpleNamespace(registry=registry, call_tool=call, ToolCallError=type("ToolCallError", (str,), {}))
    monkeypatch.setitem(sys.modules, "mcp_client", client)
    monkeypatch.setitem(sys.modules, "config", config)
    monkeypatch.setenv("RSI_SOLVERS_ROOT", str(tmp_path / "solvers"))
    monkeypatch.setattr(runtime, "_runtime", None)
    try:
        service = runtime.get_runtime()
        assert service is runtime.get_runtime() and service.ledger.root == tmp_path.resolve() / "rsi"
        status = await service.status()
        assert status["solver_runner"] == {"control": False, "perception": True}
        assert not status["safety_guard"] and status["hard_latch"] is None
        candidate = Candidate(Operator.L3_SOLVER, "v1", {"kind": "perception", "solver_name": "locate"})
        await service.loader.validate(candidate)
        call.assert_awaited_once_with("mcp__cam__solver_runner",
                                      {"action": "validate", "solver_name": "locate", "version": "v1"})
        call.return_value = client.ToolCallError("unavailable")
        with pytest.raises(MCPError):
            await service.loader.validate(candidate)
    finally:
        runtime.close_runtime()
    assert runtime._runtime is None


def load_reference(root, kind, name):
    src = REFS / name / "v1"
    stage_l3_solver(root, name, "v1", json.loads((src / "manifest.json").read_text()),
                    (src / "solver.py").read_text(), (src / "test_solver.py").read_text())
    worker = SolverRuntime(root, kind)
    for action in ("validate", "activate"):
        assert worker.execute(action, name, "v1")["version"] == "v1"
    return worker


def test_isolated_reference_solver_chain(tmp_path):
    locator, grasp = "tron2_bottle_locator", "tron2_bottle_grasp"
    vision = load_reference(tmp_path / "perception", "perception", locator)
    control = load_reference(tmp_path / "control", "control", grasp)
    frame = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(frame)
    draw.rectangle([302, 185, 338, 288], outline="gray", width=2)
    draw.rectangle([311, 179, 329, 191], fill="blue")
    frame.save(tmp_path / "frame.jpg")
    c = math.sqrt(.5)
    data = {"frame": {"path": str(tmp_path / "frame.jpg")}, "depth_stats": {"median_m": 0},
            "calibration": {"K": [480, 0, 320, 0, 480, 240, 0, 0, 1],
                            "T_base_from_cam": [[0, -c, c, 0], [-1, 0, 0, 0], [0, -c, -c, .23], [0, 0, 0, 1]]}}
    obj = vision.execute("run", locator, inputs=data)["result"]
    assert obj["method"] == "rgb_plane_ray_fusion" and not obj["depth_fused"]
    assert obj["target_pose"] == pytest.approx([.54, 0, -.32], abs=.02)
    assert 0 < obj["confidence"] <= 1
    args = dict(obj, arm="left", place_pose=[.62, .2, -.09 + obj["bottle_height_m"]/2])
    result = control.execute("run", grasp, inputs=args)["result"]
    assert result["contactable_object"]["max_gripper_force"] == 40
    assert result["held_object"]["radius"] == obj["bottle_radius_m"]
    actions = [s["action"] for s in result["plan"]]
    assert actions.index("retract_under_lip") < actions.index("lift") < actions.index("over_lip")
    retry = control.execute("run", grasp, inputs=dict(args, gripper_obs=.1))["result"]
    assert retry["empty_grasp_detected"] and retry["plan"] == [{"action": "retry_localize_and_grasp"}]
