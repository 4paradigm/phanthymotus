"""Tests for CorridorNaviPlugin lifecycle, QoS, negotiation, ACP, RouteStore, and 2D view."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.corridornavi import CorridorNaviPlugin
from plugins.corridornavi import plugin as plugin_mod
from plugins.corridornavi import policy as policy_mod
from plugins.corridornavi import view as view_mod
from plugins.corridornavi.route_store import RouteStore
from plugins.corridornavi.wall import analyze_corridor

G1_DESCRIPTOR = {
    "control_interface": "motus.control/1",
    "mode": "twist",
    "dof": 6,
    "joint_names": ["vx", "vy", "vz", "wx", "wy", "wz"],
    "limits": {
        "lower": [-0.5, -0.3, 0.0, 0.0, 0.0, -1.0],
        "upper": [0.6, 0.3, 0.0, 0.0, 0.0, 1.0],
    },
    "min_magnitude": [0.15, 0.15, 0.0, 0.0, 0.0, 0.25],
    "min_magnitude_moving": [0.10, 0.10, 0.0, 0.0, 0.0, 0.10],
    "rate": {"expected_hz": 10.0, "max_hz": 20.0, "watchdog_ms": 300, "max_obs_age_ms": 500},
    "footprint": {"half_width": 0.30, "half_length": 0.24, "height": 1.32},
}


class _FakePub:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class _FakeNode:
    def __init__(self, name: str):
        self.name = name
        self.pubs = {}
        self.subs = []
        self.timers = []
        self.destroyed = False

    def create_publisher(self, msg_type, topic, qos):
        pub = _FakePub()
        self.pubs[topic] = (msg_type, pub, qos)
        return pub

    def create_subscription(self, msg_type, topic, cb, qos, **kwargs):
        self.subs.append((msg_type, topic, cb, qos))
        return SimpleNamespace(topic=topic)

    def create_timer(self, period, cb, **kwargs):
        t = SimpleNamespace(period=period, cb=cb)
        self.timers.append(t)
        return t

    def destroy_node(self):
        self.destroyed = True


class _FakeExecutor:
    def __init__(self):
        self.nodes = []

    def add_node(self, node):
        self.nodes.append(node)

    def remove_node(self, node):
        if node in self.nodes:
            self.nodes.remove(node)


def _pack_corridor_g1(left_y=0.90, right_y=-0.90, step=22) -> bytes:
    """Pack a synthetic dual-wall corridor cloud in G1 inverted frame (+Z down)."""
    xs = np.linspace(-0.5, 3.8, 80)
    zs_down = np.linspace(0.0, 0.50, 3)  # body z_up in [-0.50, 0.0]
    gx, gz = np.meshgrid(xs, zs_down)
    gx, gz = gx.ravel(), gz.ravel()
    pts = []
    for x, z in zip(gx, gz):
        pts.append((float(x), left_y, float(z)))
        pts.append((float(x), right_y, float(z)))
    pad = b"\x00" * (step - 12)
    chunks = [struct.pack("<II", step, len(pts))]
    for x, y, z in pts:
        chunks.append(struct.pack("<fff", x, y, z) + pad)
    return b"".join(chunks)


def _install_fake_rclpy_node(monkeypatch):
    import types

    mod = types.ModuleType("rclpy.node")
    mod.Node = _FakeNode
    monkeypatch.setitem(sys.modules, "rclpy.node", mod)


def test_route_store_crud_and_validation(tmp_path):
    db = tmp_path / "routes.db"
    store = RouteStore(db)
    segs = [
        {"action": "follow_corridor", "name": "door_P1", "distance_m": 7.1, "wall_mode": "left"},
        {"action": "turn_in_place", "name": "turn_P1", "turn_deg": 17.0},
        {"action": "follow_corridor", "name": "P2_P3", "distance_m": 2.2, "wall_mode": "center", "stop_on_front_wall_m": 0.95},
    ]
    saved = store.save_route("sh_interview_38f", segs, description="上海38F走廊")
    assert saved["name"] == "sh_interview_38f"
    assert saved["segment_count"] == 3

    # Reload from fresh store instance to verify persistence
    store2 = RouteStore(db)
    listed = store2.list_routes()
    assert len(listed) == 1
    assert listed[0]["total_distance_m"] == pytest.approx(9.3, abs=0.01)

    loaded = store2.get_route("sh_interview_38f")
    assert loaded is not None
    assert len(loaded["segments"]) == 3
    assert loaded["segments"][2].stop_on_front_wall_m == 0.95

    assert store2.delete_route("sh_interview_38f") is True
    assert store2.delete_route("sh_interview_38f") is False

    # Reject invalid route name and invalid segment
    with pytest.raises(ValueError):
        store2.save_route("", segs)
    with pytest.raises(ValueError):
        store2.save_route("bad_seg", [{"action": "follow_corridor", "distance_m": -1.0}])


def test_view_renders_valid_jpeg_across_states():
    cfg = policy_mod.Config()
    # Idle / empty corridor
    frame0 = view_mod.render(corridor=None, decision=None, config=cfg, dry_run=True)
    assert frame0.shape == (view_mod.VIEW_HEIGHT, view_mod.VIEW_WIDTH, 3)
    assert frame0.dtype == np.uint8
    jpeg0 = view_mod.encode(frame0)
    assert jpeg0.startswith(b"\xff\xd8") and jpeg0.endswith(b"\xff\xd9")

    # Populated corridor + decision
    xs = np.linspace(-0.5, 3.8, 60)
    pts = np.vstack([
        np.column_stack((xs, np.full_like(xs, 0.9), np.full_like(xs, -0.2))),
        np.column_stack((xs, np.full_like(xs, -0.9), np.full_like(xs, -0.2))),
    ]).astype(np.float32)
    obs = analyze_corridor(pts)
    dec = policy_mod.Decision(
        policy_mod.FOLLOWING, [0.30, 0.0, 0.0, 0.0, 0.0, 0.15], "test",
        segment_index=0, segment_count=2, distance_m=1.2, target_distance_m=5.0,
    )
    frame1 = view_mod.render(corridor=obs, decision=dec, config=cfg, dry_run=False)
    jpeg1 = view_mod.encode(frame1)
    assert jpeg1.startswith(b"\xff\xd8") and len(jpeg1) > 2000


def test_plugin_schema_contract_and_config_yaml_registration(tmp_path):
    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["plugins"]["corridornavi"]["enabled"] is True

    card = CorridorNaviPlugin({"db_path": str(tmp_path / "r.db"), "view_hz": 0}, executor=None)
    assert "_" not in card.PREFIX
    assert card.PREFIX == "corridornavi"

    tools = card.get_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool["name"] == "corridornavi"
    assert tool["type"] == "processor"
    schema = tool["inputSchema"]
    assert "info" in schema["properties"]["action"]["enum"]
    assert "start" not in schema["x-action-params"]
    assert "stop" not in schema["x-action-params"]
    assert set(schema["x-completion"]["actions"]) == {"follow_corridor", "turn_in_place", "run_route"}
    assert schema["x-hooks"]["on_interrupt_all"] == {"action": "stop_navigation"}
    assert schema["x-hooks"]["on_interrupt_motion"] == {"action": "stop_navigation"}
    assert schema["x-resource"] == ["base"]
    assert schema["x-is-dangerous"] is True

    # All canvas configSchema properties must carry scope="instance"
    for prop in tool["configSchema"]["properties"].values():
        assert prop["scope"] == "instance"

    # Both output ports declared in schema and info()
    info = card.dispatch("corridornavi", {"action": "info"})
    assert [p["format"] for p in info["topic_out"]] == ["control/velocity", "image/jpeg"]


def test_plugin_negotiation_rejects_non_twist_and_subscribes_best_effort(monkeypatch, tmp_path):
    _install_fake_rclpy_node(monkeypatch)
    exec_fake = _FakeExecutor()
    card = CorridorNaviPlugin({"db_path": str(tmp_path / "r.db"), "view_hz": 0}, executor=exec_fake)

    # Reject joint_position downstream
    bad_desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 6,
    }
    res_bad = card.dispatch("corridornavi", {"action": "start", "control_interface": bad_desc})
    assert res_bad["state"] == "error"

    # Accept valid G1 descriptor + union input_topic and input_topics with BEST_EFFORT QoS
    res_ok = card.dispatch(
        "corridornavi",
        {
            "action": "start",
            "control_interface": G1_DESCRIPTOR,
            "input_topic": "/ubuntu/lidar/cloud",
            "input_topics": ["/ubuntu/state/odom", "/perception/aruco"],
            "input_formats": {
                "/ubuntu/lidar/cloud": "sensor/pointcloud",
                "/ubuntu/state/odom": "state/odom",
                "/perception/aruco": "data/json",
            },
        },
    )
    assert res_ok["state"] == "running"
    assert res_ok["inputs"]["pointcloud"] == "/ubuntu/lidar/cloud"
    assert res_ok["inputs"]["odom"] == "/ubuntu/state/odom"
    assert res_ok["inputs"]["aruco"] == "/perception/aruco"
    # Verify every subscription uses BEST_EFFORT QoS
    assert len(card._node.subs) == 3
    for _, _, _, qos in card._node.subs:
        assert qos.reliability == "best_effort"

    card.dispatch("corridornavi", {"action": "stop"})
    assert card._node is None


def test_plugin_end_to_end_follow_acp_complete_stop_and_stale_silence(monkeypatch, tmp_path):
    _install_fake_rclpy_node(monkeypatch)
    clock = [2000.0]
    monkeypatch.setattr(plugin_mod.time, "time", lambda: clock[0])

    acp_events = []
    exec_fake = _FakeExecutor()
    card = CorridorNaviPlugin({"db_path": str(tmp_path / "r.db"), "view_hz": 0}, executor=exec_fake)
    monkeypatch.setattr(
        card,
        "_emit_acp_async",
        lambda aid, status, result: acp_events.append((aid, status, result)),
    )

    res = card.dispatch(
        "corridornavi",
        {
            "action": "start",
            "control_interface": G1_DESCRIPTOR,
            "input_topics": ["/ubuntu/lidar/cloud", "/ubuntu/state/odom"],
            "input_formats": {
                "/ubuntu/lidar/cloud": "sensor/pointcloud",
                "/ubuntu/state/odom": "state/odom",
            },
        },
    )
    assert res["state"] == "running"

    # Feed fresh G1 step=22 point cloud & motus.odom/1
    raw_cloud = _pack_corridor_g1(left_y=0.90, right_y=-0.90, step=22)

    def feed(vx=0.30, wz=0.0):
        card._on_cloud(SimpleNamespace(data=raw_cloud))
        card._on_odom(
            SimpleNamespace(
                data=json.dumps({
                    "schema": "motus.odom/1",
                    "stamp_ms": int(clock[0] * 1000),
                    "frame": "body",
                    "twist": [vx, 0.0, None, None, None, wz],
                })
            )
        )

    # Start follow_corridor(0.6 m)
    start_res = card.dispatch(
        "corridornavi",
        {"action": "follow_corridor", "distance_m": 0.6, "wall_mode": "center"},
    )
    assert start_res["state"] == "running"
    aid = start_res["action_id"]
    assert aid.startswith("corridornavi_")

    # Tick until arrival
    for _ in range(30):
        feed(vx=0.30, wz=0.0)
        card._tick()
        clock[0] += 0.1
        if acp_events:
            break

    assert len(acp_events) == 1
    assert acp_events[0][0] == aid
    assert acp_events[0][1] == "completed"
    assert acp_events[0][2]["trigger"] == "distance"
    # Verify seq=1 echoed control_interface and final packet was explicit zero stop
    _, pub, _ = card._node.pubs[card._topic]
    first_pkt = json.loads(pub.messages[0].data)
    last_pkt = json.loads(pub.messages[-1].data)
    assert first_pkt["schema"] == "motus.control/1"
    assert "control_interface" in first_pkt
    assert last_pkt["values"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Now test stale observation silence + explicit zero stop on stop_navigation
    acp_events.clear()
    res2 = card.dispatch("corridornavi", {"action": "follow_corridor", "distance_m": 5.0, "wall_mode": "center"})
    aid2 = res2["action_id"]
    # Advance clock past max_obs_age_ms without new sensor frames -> publishes nothing!
    clock[0] += 1.0
    before = len(pub.messages)
    card._tick()
    assert len(pub.messages) == before
    assert card._last_decision.status == policy_mod.WAITING_SENSOR

    # stop_navigation emits explicit zero frame and exactly one cancelled ACP event
    stop_res = card.dispatch("corridornavi", {"action": "stop_navigation"})
    assert stop_res["state"] == "running"
    assert len(pub.messages) == before + 1
    assert json.loads(pub.messages[-1].data)["values"] == [0.0] * 6
    assert len(acp_events) == 1
    assert acp_events[0][0] == aid2 and acp_events[0][2]["status"] == "cancelled"

    # Calling stop_navigation a second time must NOT duplicate ACP callback
    card.dispatch("corridornavi", {"action": "stop_navigation"})
    assert len(acp_events) == 1

    # Route save -> list -> run -> delete via MCP actions
    save_r = card.dispatch(
        "corridornavi",
        {
            "action": "save_route",
            "route_name": "test_route",
            "segments": [{"action": "follow_corridor", "distance_m": 1.0, "wall_mode": "left"}],
        },
    )
    assert save_r["status"] == "saved"
    assert len(card.dispatch("corridornavi", {"action": "list_routes"})["routes"]) == 1
    run_r = card.dispatch("corridornavi", {"action": "run_route", "route_name": "test_route"})
    assert run_r["state"] == "running" and run_r["segment_count"] == 1
    card.dispatch("corridornavi", {"action": "stop_navigation"})
    del_r = card.dispatch("corridornavi", {"action": "delete_route", "route_name": "test_route"})
    assert del_r["status"] == "deleted"

    card.dispatch("corridornavi", {"action": "stop"})
