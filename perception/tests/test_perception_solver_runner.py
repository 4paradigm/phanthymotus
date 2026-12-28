"""Vision solver MCP registration, snapshot lifecycle, gates and isolation."""
import json
from pathlib import Path

import pytest
import yaml

from vision_stubs import PERCEPTION_ROOT, _FakeCompressedImage, _FakeExecutor


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.delenv("RSI_SOLVER_ADMIN_TOKEN", raising=False)
    from main import PerceptionBundle
    cfg = yaml.safe_load((PERCEPTION_ROOT / "config.yaml").read_text())["plugins"]["solver_runner"]
    assert cfg["enabled"] is False
    opts = {"plugins": {"solver_runner": cfg, "echo_cancellation": {"enabled": False},
                        "audio_mixer": {"enabled": False}}}
    assert not PerceptionBundle(opts, None).owns("solver_runner")
    cfg.update(enabled=True, solvers_root=tmp_path, image_roots=[str(tmp_path)])
    return PerceptionBundle(opts, _FakeExecutor())


@pytest.fixture
def call(bundle, tmp_path):
    photo = tmp_path / "latest.jpg"
    photo.write_bytes(b"latest")

    def invoke(action, **kw):
        if action == "run":
            kw.setdefault("frame", {"path": str(photo), "frame_id": "wrist"})
            kw.setdefault("calibration", {"fx": 123})
        return bundle.dispatch("solver_runner", {"action": action, "solver_name": "locate", **kw})
    return invoke


def stage(root, version="v1", test="def test_ok(): assert True"):
    folder = root / "locate" / version
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({
        "name": "locate", "version": version, "entrypoint": "solve", "kind": "perception",
        "timeout_s": 1, "schema": {},
    }))
    (folder / "solver.py").write_text("""
import os, time
from pathlib import Path
def solve(data):
    if data.get("crash"): os._exit(11)
    if data.get("hang"): time.sleep(30)
    frame = data["frame"]
    assert Path(frame["path"]).read_bytes() == b"latest"
    return {"target_pose": [data["calibration"]["fx"], 0, 1],
            "confidence": data.get("confidence", 0.9), "frame": frame}
""")
    if test:
        (folder / "test_solver.py").write_text(test)


def test_native_tool_routes_only_enabled_actions(bundle, call):
    tool, = bundle.get_all_tools()
    assert tool["name"] == "solver_runner" and bundle.owns("solver_runner")
    from main import _brief
    assert "secret" not in _brief({"operator_token": "secret"})
    assert tool["inputSchema"]["properties"]["action"]["enum"] == ["info", "list_versions", "run"]
    assert "operator_token" not in tool["inputSchema"]["properties"]
    assert call("info")["active"] is None
    assert call("stop") is None
    assert bundle.dispatch("solver_runner", {"action": "info", "solver_name": ".."})["state"] == "error"
    assert call("activate", version="../bad")["state"] == "error"


def test_admin_actions_are_guarded_even_when_not_advertised(call, monkeypatch):
    monkeypatch.setenv("RSI_SOLVER_ADMIN_TOKEN", "vision-test")
    for action in ("validate", "activate", "rollback"):
        with pytest.raises(ValueError, match="^admin token required$"):
            call(action, version="v1")
    assert call("info")["active"] is None


def test_version_gate_and_snapshot_roundtrip(tmp_path, call):
    stage(tmp_path)
    stage(tmp_path, "v2")
    stage(tmp_path, "v3", "def test_bad(): assert False")
    assert call("list_versions")["versions"] == ["v1", "v2", "v3"]
    assert call("validate", version="v1")["state"] == "ok"
    assert call("run")["state"] == "error"
    for v in ("v1", "v2"):
        assert call("activate", version=v)["version"] == v
    assert call("activate", version="v3")["state"] == "error"
    assert call("info")["active"] == "v2"
    assert call("rollback")["version"] == "v1"
    response = call("run")
    assert response["version"] == "v1"
    result = response["result"]
    assert result["frame"]["frame_id"] == "wrist"
    assert result["target_pose"] == [123, 0, 1] and result["confidence"] == 0.9
    assert call("run", calibration={})["state"] == "error"
    assert call("run", frame={"path": __file__})["state"] == "error"
    assert call("run", inputs={"confidence": 2})["state"] == "error"


@pytest.mark.parametrize("status", ["no_target", "blocked", "no_slot", "not_verified"])
def test_empty_frontdesk_scenes_are_explicit_not_fake_poses(bundle, call, monkeypatch, status):
    from utils.solver_runtime import SolverRuntime

    result = dict(target_pose=None, candidates=[], confidence=0, status=status)
    monkeypatch.setattr(SolverRuntime, "execute", lambda *args, **kw: {"version": "v3", "result": result})
    response = call("run", solver_name="tron2_bottle_locator")
    assert response["state"] == "ok" and response["result"] == result
    assert call("run")["state"] == "error"
    result["confidence"] = .8
    assert call("run", solver_name="tron2_bottle_locator")["state"] == "error"


def test_depth_snapshot_obeys_the_same_image_roots(tmp_path, call):
    stage(tmp_path)
    assert call("activate", version="v1")["state"] == "ok"
    depth = tmp_path / "depth.npy"
    frame = {"path": str(tmp_path / "latest.jpg"), "depth_path": str(depth)}
    assert call("run", frame=frame)["state"] == "error"
    depth.symlink_to(__file__)
    assert call("run", frame=frame)["state"] == "error"
    depth.unlink()
    depth.write_bytes(b"aligned depth")
    assert call("run", frame=frame)["result"]["frame"] == frame


def test_live_camera_uses_latest_frame_and_releases_node(bundle, tmp_path, call, monkeypatch):
    stage(tmp_path)
    assert call("activate", version="v1")["state"] == "ok"
    executor = bundle._plugins[0].executor
    add = executor.add_node

    def deliver(node):
        add(node)
        subscriber, = node.subscriptions
        assert subscriber.topic == "/rgb"
        subscriber.callback(_FakeCompressedImage(b"old"))
        subscriber.callback(_FakeCompressedImage(b"latest"))

    monkeypatch.setattr(executor, "add_node", deliver)
    response = bundle.dispatch("solver_runner", {
        "solver_name": "locate", "action": "run", "input_topic": "/rgb",
        "camera_info": {"/rgb": {"fx": 321}},
    })
    assert response["result"]["target_pose"][0] == 321
    assert not Path(response["result"]["frame"]["path"]).exists()
    assert not executor.nodes


@pytest.mark.parametrize("fault, message", [("crash", "exited 11"), ("hang", "timeout")])
def test_worker_recovery(tmp_path, call, fault, message):
    stage(tmp_path)
    assert call("activate", version="v1")["state"] == "ok"
    assert message in call("run", inputs={fault: True})["message"]
    assert call("run")["result"]["confidence"] == 0.9
