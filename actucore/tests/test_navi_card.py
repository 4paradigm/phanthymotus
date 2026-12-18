"""The navi card's contract with agent-core and with the driver below it.

The behaviour is tested in test_navi_policy.py; this covers the card itself —
what it refuses, what it declares, and what it tells an operator when it is
running at reduced precision. No ROS: everything here stops before the card
opens a publisher, which is exactly the set of paths where a mistake produces
"the canvas looks fine and the robot does nothing".
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ROS stubs live in conftest.py so every module in the suite shares one set —
# two files installing their own let whichever is collected last win.
from plugins.navi import NaviPlugin  # noqa: E402
from plugins.navi import plugin as navi_plugin  # noqa: E402


def _descriptor(mode="twist", dof=6, **over):
    out = {
        "control_interface": "motus.control/1",
        "mode": mode,
        "dof": dof,
        "joint_names": ["vx", "vy", "vz", "wx", "wy", "wz"][:dof],
        "units": {"linear": "m/s", "angular": "rad/s", "time": "s"},
        "limits": {"lower": [-1.0] * dof, "upper": [1.0] * dof},
        "rate": {"max_hz": 20, "expected_hz": 10, "watchdog_ms": 300},
        "force_torque": None,
    }
    out.update(over)
    return out


def _card(**cfg):
    return NaviPlugin(cfg, executor=None)


# ── refusing to start ────────────────────────────────────────────────────────

def test_no_downstream_card_is_not_a_reason_to_refuse():
    """Superseded a check that demanded a chassis before the card would run.
    See test_it_starts_without_a_downstream_card for what it does instead."""
    result = _card().dispatch("navi", {"action": "start"})
    assert "没有拿到下游动作空间" not in (result.get("message") or "")


def test_a_joint_card_downstream_is_refused():
    """This card produces chassis velocities. Wired to an arm, the dimensions
    might even agree — `mode` is what catches it, and refusing at start beats
    discovering it one command at a time at 10 Hz."""
    result = _card().dispatch("navi", {
        "action": "start",
        "control_interface": _descriptor(mode="joint_position"),
    })
    assert result["state"] == "error"
    assert "twist" in result["message"]


def test_a_downstream_of_the_wrong_width_is_refused():
    result = _card().dispatch("navi", {
        "action": "start", "control_interface": _descriptor(dof=4),
    })
    assert result["state"] == "error"


def test_the_refusal_says_strategy_not_model():
    """`negotiate` was written for the vla card and says 「模型」 by default.
    Telling a navigation operator that "模型输出 6 维" sends them looking for a
    checkpoint that does not exist."""
    result = _card().dispatch("navi", {
        "action": "start", "control_interface": _descriptor(dof=4),
    })
    assert "策略" in result["message"]
    assert "模型" not in result["message"]


def test_navigate_to_without_a_target_is_refused():
    assert _card().dispatch("navi", {"action": "navigate_to"})["state"] == "error"


def test_navigate_to_on_a_stopped_card_says_so():
    result = _card().dispatch("navi", {"action": "navigate_to", "target": "chair"})
    assert result["state"] == "idle"


# ── what it declares ─────────────────────────────────────────────────────────

def _tool():
    return _card().get_tools()[0]


def test_it_declares_its_output_topic_before_starting():
    """A card that names no topic until it runs leaves the card downstream with
    "连线缺少 topic" the moment this one fails to start — which reads as a
    wiring problem on a canvas that is wired correctly."""
    out = _tool()["topic_out"][0]
    assert out["topic"] == navi_plugin.DEFAULT_TOPIC
    assert out["format"] == "control/velocity"


def test_the_capabilities_declare_a_control_mode():
    """`negotiate` refuses anything that does not — matching dimensions do not
    mean matching action spaces."""
    assert _card()._capabilities()["control_mode"] == "twist"
    assert _card()._capabilities()["action_dim"] == 6


def test_start_and_stop_are_not_offered_to_the_model():
    params = _tool()["inputSchema"]["x-action-params"]
    assert "start" not in params and "stop" not in params
    assert "navigate_to" in params


def test_info_is_in_the_action_enum():
    """agent-core probes liveness by calling the tools whose enum contains it;
    a card without it stays permanently offline."""
    assert "info" in _tool()["inputSchema"]["properties"]["action"]["enum"]


def test_navigate_to_declares_completion():
    """Unlike the vla card. A policy runs until stopped; arriving somewhere is
    a finite action with an answer."""
    completion = _tool()["inputSchema"]["x-completion"]
    assert completion["actions"] == ["navigate_to", "rotate_to"]


def test_the_interrupt_hooks_stop_navigation():
    hooks = _tool()["inputSchema"]["x-hooks"]
    assert hooks["on_interrupt_all"]["action"] == "stop_navigation"
    assert hooks["on_interrupt_motion"]["action"] == "stop_navigation"


def test_it_claims_the_base_resource():
    assert _tool()["inputSchema"]["x-resource"] == ["base"]


def test_the_prefix_has_no_underscore():
    assert "_" not in NaviPlugin.PREFIX


def test_it_declares_every_input_format_it_accepts():
    formats = {entry["format"] for entry in _tool()["topic_in"]}
    assert formats == {"data/json", "image/depth-zlib",
                       "state/odom",
                       "sensor/pointcloud",
                       # The raw camera, optional and only for the overlay.
                       "image/jpeg"}


# ── degradation has to be visible ────────────────────────────────────────────

def test_a_card_with_no_odometry_says_it_has_no_stuck_protection():
    """Otherwise it looks identical to one that has it, and the difference only
    shows up as a robot leaning into a wall."""
    card = _card()
    card._running = True
    card._binding = {"objects": "/cam/objects", "depth_map": "/cam/visual_depth",
                     "odom": ""}
    assert any("卡死" in note for note in card._degradations())


def test_a_card_with_only_the_summary_says_its_distances_are_coarse():
    card = _card()
    card._running = True
    card._binding = {"objects": "/cam/objects", "depth_summary": "/cam/sum",
                     "depth_map": "", "odom": "/r1/state/odom"}
    assert any("三分之一" in note for note in card._degradations())


def test_a_fully_wired_card_reports_no_degradation():
    card = _card()
    card._running = True
    card._descriptor = _descriptor()          # a chassis is wired downstream
    card._binding = {"objects": "/cam/objects", "depth_map": "/cam/visual_depth",
                     "odom": "/r1/state/odom"}
    # Fully wired includes the camera having said what resolution its boxes are
    # in: without it vop's pixel boxes cannot be normalised and the target's
    # distance silently drops to a centre patch.
    card._objects_frame = (1280, 720)
    assert card._degradations() == []


def test_info_carries_the_degradations_and_the_target():
    card = _card()
    card._running = True
    card._descriptor = _descriptor()
    card._binding = {"objects": "/o", "depth_map": "", "odom": ""}
    card._objects_frame = (1280, 720)
    info = card.dispatch("navi", {"action": "info"})
    assert info["state"] == "running"
    assert len(info["degraded"]) == 2


# ── config ───────────────────────────────────────────────────────────────────

def test_config_from_yaml_reaches_the_policy():
    card = _card(stop_distance_m=2.5, vx_max=0.2)
    assert card._config.stop_distance_m == 2.5
    assert card._config.vx_max == 0.2


def test_unknown_config_keys_are_ignored_rather_than_crashing():
    """`topic`, `priority` and friends live in the same dict and are not policy
    parameters."""
    card = _card(topic="/x", priority=10, resource="base", enabled=True)
    assert card._topic == "/x"


def test_the_config_action_updates_a_live_card():
    card = _card()
    card.dispatch("navi", {"action": "config", "stop_distance_m": 1.15})
    assert card._config.stop_distance_m == 1.15


# ── input binding ────────────────────────────────────────────────────────────
#
# These are the tests that would have caught the real-machine failure: on r1_sz
# the canvas was wired correctly and navi still refused to start, because
# visual_depth was still loading its TensorRT engine and its topic had no
# publisher yet. The next log line was `visual_depth settled: running`.

class _FakeNode:
    """A node that knows nothing — which is the state during upstream loading."""

    def __init__(self, graph=None):
        self.graph = graph or {}
        self.subscriptions = []
        self.subscription_details = []
        self.timers = []
        self.destroyed = False

    def get_topic_names_and_types(self):
        return list(self.graph.items())

    def create_subscription(self, msg_type, topic, cb, depth):
        self.subscriptions.append(topic)
        self.subscription_details.append((msg_type, topic, cb, depth))

    def create_timer(self, period, callback):
        self.timers.append(callback)
        return callback

    def destroy_timer(self, timer):
        if timer in self.timers:
            self.timers.remove(timer)

    def destroy_node(self):
        self.destroyed = True
        self.timers.clear()


def _bind(topics, graph=None):
    card = _card()
    return card._bind_inputs(_FakeNode(graph), topics)


@pytest.mark.parametrize("depth_topics,expected_mode,slow_distance", [
    (["/cam/visual_depth_summary"], "reactive", 1.0),
    (["/cam/visual_depth"], "reactive", 1.0),
    (["/cam/visual_depth_summary", "/cam/visual_depth"], "reactive", 1.0),
])
def test_controller_follows_wiring_and_stops_forward_at_060(
        monkeypatch, depth_topics, expected_mode, slow_distance):
    now = [1000.]
    monkeypatch.setattr(navi_plugin.time, "time", lambda: now[0])
    card = _card()
    node = _FakeNode()
    card._open_publisher = lambda: setattr(card, "_node", node)
    started = card.dispatch("navi", dict(action="start", input_topics=["/cam/objects", *depth_topics]))
    assert started["state"] == "running"
    info = card.dispatch("navi", {"action": "info"})
    assert info["controller"] == expected_mode
    assert info["config"]["slow_distance_m"] == slow_distance
    assert info["config"]["obstacle_stop_m"] == .60
    assert card.dispatch("navi", dict(action="navigate_to", target="person"))["state"] == "running"
    inputs = {topic: callback for _, topic, callback, _ in node.subscription_details}

    def tick(centre_mm, send_map=True):
        now[0] += .1
        detections = dict(timestamp=now[0], objects=[dict(name="person", position=[0., 0.], confidence=.98)])
        inputs["/cam/objects"](SimpleNamespace(data=json.dumps(detections)))
        if "/cam/visual_depth" in inputs and send_map:
            data = centre_mm.to_bytes(2, "little") * (640 * 480)
            inputs["/cam/visual_depth"](SimpleNamespace(data=zlib.compress(data)))
        if "/cam/visual_depth_summary" in inputs:
            bands = dict(left=3., center=centre_mm / 1000., right=3.)
            inputs["/cam/visual_depth_summary"](SimpleNamespace(data=json.dumps(dict(nearest_by_region=bands))))
        return card.next_command()

    if len(depth_topics) == 2:
        assert "/cam/visual_depth_summary" not in inputs
        assert tick(3000, send_map=False) is None
    for _ in range(8):
        packet = tick(3000)
    assert packet and packet["values"][0] > 0.
    packet = tick(600)
    assert packet and packet["values"][0] == 0.
    if len(depth_topics) == 2:
        for _ in range(12):
            packet = tick(3000, send_map=False)
        assert card.observation()[1] is None
        assert packet is None or not any(packet["values"])
        assert card.dispatch("navi", {"action": "info"})["controller"] == "reactive"
        for _ in range(8):
            packet = tick(3000)
        assert packet and packet["values"][0] > 0.


def test_rewiring_drops_old_depth_and_preserves_explicit_settings(monkeypatch):
    card = _card(slow_distance_m=1.8)
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    old_callback = old_message = None
    wiring = (("visual_depth", True), ("visual_depth_summary", False), ("visual_depth", True))
    for depth, is_map in wiring:
        topic = "/cam/" + depth
        assert card.dispatch("navi", dict(action="start", input_topics=["/cam/objects", topic]))["state"] == "running"
        assert card._config.slow_distance_m == 1.8
        assert card.dispatch("navi", {"action": "info"})["controller"] == "reactive"
        if old_callback:
            old_callback(old_message)
        assert card.observation()[1] is None
        old_callback = next(cb for _, t, cb, _ in card._node.subscription_details if t == topic)
        if is_map:
            old_message = SimpleNamespace(data=zlib.compress((3000).to_bytes(2, "little") * (640 * 480)))
        else:
            old_message = SimpleNamespace(data=json.dumps(dict(nearest_by_region=dict(left=3., center=3., right=3.))))
        old_callback(old_message)
        assert card.observation()[1] is not None
        assert card.dispatch("navi", {"action": "stop"})["state"] == "stopped"


def test_roles_come_from_topic_names_not_from_live_publishers():
    """The fix. An empty ROS graph must still bind correctly — perception
    names its outputs deterministically, and loading is a normal transient."""
    bound, problem = _bind(["/ubuntu/camera/main/objects",
                            "/ubuntu/camera/main/visual_depth"])
    assert problem == ""
    assert bound["objects"] == "/ubuntu/camera/main/objects"
    assert bound["depth_map"] == "/ubuntu/camera/main/visual_depth"


def test_a_driver_camera_depth_topic_binds_as_metric_depth():
    """A registered hardware depth stream is already the depth map; requiring
    it to be renamed to perception's `/visual_depth` would force Bumi to run a
    less accurate monocular model despite having aligned RealSense depth."""
    bound, problem = _bind(["/ubuntu/camera/color/objects",
                            "/ubuntu/camera/depth"])
    assert problem == ""
    assert bound["depth_map"] == "/ubuntu/camera/depth"


@pytest.mark.parametrize("publisher_visible", [False, True])
def test_a3_chest_depth_binds_without_canvas_format_metadata(publisher_visible):
    objects = "/agibot_a3/camera_chest_front_d457_rgb/objects"
    depth = "/agibot_a3/camera_chest_front_d457_depth"
    graph = {depth: ["sensor_msgs/msg/CompressedImage"]} if publisher_visible else {}
    node = _FakeNode(graph)

    bound, problem = _card()._bind_inputs(node, [objects, depth])

    assert problem == ""
    assert bound["depth_map"] == depth
    assert bound["image"] == ""
    assert (depth in node.subscriptions) == publisher_visible
    assert bool(node.timers) != publisher_visible


def test_the_summary_suffix_is_not_swallowed_by_the_depth_map_suffix():
    """`/visual_depth_summary` starts with `/visual_depth`; matched in the
    wrong order the summary binds as a depth map and every distance is wrong."""
    bound, problem = _bind(["/cam/objects", "/cam/visual_depth_summary"])
    assert problem == ""
    assert bound["depth_summary"] == "/cam/visual_depth_summary"
    assert bound["depth_map"] == ""


def test_odom_binds_by_name_too():
    bound, _ = _bind(["/cam/objects", "/cam/visual_depth", "/ubuntu/state/odom"])
    assert bound["odom"] == "/ubuntu/state/odom"


def test_a_summary_only_wiring_is_accepted():
    _, problem = _bind(["/cam/objects", "/cam/visual_depth_summary"])
    assert problem == ""


def test_missing_depth_is_still_refused():
    """The check has to keep working — this is not a licence to bind nothing."""
    _, problem = _bind(["/cam/objects"])
    assert "深度" in problem


def test_missing_detections_is_still_refused():
    _, problem = _bind(["/cam/visual_depth"])
    assert "vop" in problem


def test_an_image_topic_with_no_known_suffix_is_the_camera_not_the_depth_map():
    """perception derives its depth topic from the camera's
    (`<camera>/visual_depth`), so a CompressedImage whose name does not end in
    that suffix cannot be the depth map — `_role_of` would already have caught
    it. Binding it as depth instead would compute distances from JPEG bytes;
    getting it wrong this way costs only the loud "depth is not connected"
    refusal at start.
    """
    bound, problem = _bind(
        ["/cam/objects", "/cam/visual_depth", "/ubuntu/camera/main"],
        graph={"/ubuntu/camera/main": ["sensor_msgs/msg/CompressedImage"]})
    assert problem == ""
    assert bound["image"] == "/ubuntu/camera/main"
    assert bound["depth_map"] == "/cam/visual_depth"


def test_the_camera_is_optional():
    """Every canvas drawn before this input existed must keep working."""
    bound, problem = _bind(["/cam/objects", "/cam/visual_depth"])
    assert problem == "" and bound["image"] == ""


def test_an_unrecognised_string_topic_is_not_guessed():
    """Three different payloads ride on String. Mistaking a depth summary for
    odometry makes the robot act on entirely the wrong numbers, so an
    unrecognisable one is left unbound rather than assigned a role."""
    bound, problem = _bind(["/cam/objects", "/cam/visual_depth", "/weird/topic"],
                           graph={"/weird/topic": ["std_msgs/msg/String"]})
    # Required inputs are all present, so this does not block the start...
    assert problem == ""
    assert "/weird/topic" not in bound.values()
    # ...but an ignored wire must not be invisible: the operator drew it.
    assert any("/weird/topic" in h for h in bound["unknown"])


def test_an_ignored_wire_shows_up_in_the_degradations():
    card = _card()
    card._running = True
    card._binding = {"objects": "/o", "depth_map": "/d", "odom": "/r1/state/odom",
                     "unknown": ["/weird/topic（String，但话题名不符合…）"]}
    assert any("没有被使用" in note for note in card._degradations())


def test_an_unrecognised_name_is_refused_when_a_required_input_is_missing():
    """Then it is the likely cause, and naming it is the whole point."""
    _, problem = _bind(["/cam/objects", "/weird/topic"],
                       graph={"/weird/topic": ["std_msgs/msg/String"]})
    assert "深度" in problem and "/weird/topic" in problem


def test_the_first_topic_of_a_role_wins():
    bound, _ = _bind(["/a/objects", "/b/objects", "/cam/visual_depth"])
    assert bound["objects"] == "/a/objects"


def test_subscriptions_are_actually_created():
    card = _card()
    node = _FakeNode()
    bound, problem = card._bind_inputs(
        node, ["/cam/objects", "/cam/visual_depth", "/r1/state/odom"])
    assert problem == ""
    assert set(node.subscriptions) == {"/cam/objects", "/cam/visual_depth",
                                       "/r1/state/odom"}


def test_subscriptions_use_best_effort_qos():
    """A reliable subscriber never matches a best-effort publisher, and ROS2
    reports that as nothing at all — no error, no warning, and `ros2 topic info`
    still shows both ends. Every producer this card reads (vop, visual_depth,
    loco_state) publishes best-effort on purpose.
    """
    from plugins.navi.plugin import _sensor_qos

    profile = _sensor_qos()
    assert profile["reliability"] == "best_effort"
    assert profile["depth"] == 2      # only the newest sample is ever read


def test_capture_mount_subscription_retains_distinct_frame_stamps(monkeypatch):
    card = _card()
    node = _FakeNode()
    mount = dict(schema="motus.camera_mount/1", mode="dynamic", length_unit="m",
                 parent_frame="base_footprint", child_frame="optical", transform_direction="body_from_camera",
                 topic="/mount", epoch="epoch", version="v1")
    vendor = dict(frame_id="optical", clock_id="camera", body_mount=mount,
                  timestamp_semantics="source_capture_mapped",
                  clock_reference=dict(clock_id="host_realtime", domain_id="host", timestamp_basis="host_realtime"))
    topic = "/camera/depth"
    _, problem = card._bind_inputs(node, ["/cam/objects", topic],
                                   {topic: dict(format="image/depth-zlib", vendor=vendor)})
    assert not problem
    qos = {name: profile for _, name, _, profile in node.subscription_details}
    assert qos["/mount"]["depth"] == 8
    for key in ("reliability", "history", "durability"):
        assert qos["/mount"][key] == qos[topic][key]
    assert qos[topic]["depth"] == 2


def test_navigate_to_says_at_once_when_the_target_is_not_in_view():
    """Not a refusal — "turn around and find the chair" is legitimate. But the
    caller learns it now rather than from info().last sixteen seconds later,
    which is when a mistyped key used to surface."""
    card = _card()
    card._running = True
    card._recent.extend([{"objects": [{"name": "person", "confidence": 0.9,
                                       "position": [0, 0],
                                       "color": "dim muted green"}]}] * 10)
    out = card.dispatch("navi", {"action": "navigate_to", "target": "person#'green"})
    assert out["state"] == "running"          # still starts
    assert "不在当前可见列表" in out["warning"]
    assert out["visible_now"] == ["person#green"]


def test_a_target_that_is_in_view_gets_no_warning():
    card = _card()
    card._running = True
    card._recent.extend([{"objects": [{"name": "person", "confidence": 0.9,
                                       "position": [0, 0],
                                       "color": "dim muted green"}]}] * 10)
    out = card.dispatch("navi", {"action": "navigate_to", "target": "person#green"})
    assert "warning" not in out


def test_a_bare_name_matching_a_keyed_object_is_not_warned_about():
    card = _card()
    card._running = True
    card._recent.extend([{"objects": [{"name": "person", "confidence": 0.9,
                                       "position": [0, 0],
                                       "color": "dim muted green"}]}] * 10)
    assert "warning" not in card.dispatch(
        "navi", {"action": "navigate_to", "target": "person"})


def test_navigate_to_returns_an_action_id():
    """The ACP contract runs tool → agent-core, not the other way round:
    `mcp_client` parses `action_id` out of the *reply* to register the pending
    action. A reply without one leaves the completion referring to an id nobody
    is waiting on — which is indistinguishable, from the outside, from a card
    that never reports failure at all."""
    card = _card()
    card._running = True
    out = card.dispatch("navi", {"action": "navigate_to", "target": "chair"})
    assert out["action_id"].startswith("navi_")
    assert card._acp_action_id == out["action_id"]


def test_each_navigate_to_gets_a_fresh_action_id():
    card = _card()
    card._running = True
    first = card.dispatch("navi", {"action": "navigate_to", "target": "chair"})
    second = card.dispatch("navi", {"action": "navigate_to", "target": "tv"})
    assert first["action_id"] != second["action_id"]


def test_the_visible_list_stays_small_under_full_colour():
    """`publish_color: full` carries twelve numbers per object, and this reply
    goes into LLM context whole, every time it is called. On r1_sz it reached
    7356 characters — none of which the caller can use, since choosing a target
    needs only the key and a description."""
    import json

    card = _card()
    full = {"rgb_mean": [79.6, 74.4, 76.3], "rgb_var": [1551.5, 1417.7, 1811.9],
            "hsv_mean": [59.9, 41, 85.3], "hsv_var": [4327.9, 1200.6, 1571.8],
            "dominant_hue": "green", "dominant_saturation": "muted",
            "dominant_brightness": "dim", "color_name": "green"}
    card._recent.extend([{"objects": [
        {"name": f"thing{i}", "confidence": 0.9, "position": [0.1 * i, 0],
         "color": full} for i in range(8)]}] * 10)

    out = card.dispatch("navi", {"action": "list_visible_objects"})
    assert out["count"] == 8
    text = json.dumps(out, ensure_ascii=False)
    assert "rgb_var" not in text
    assert len(text) < 2000, f"reply is {len(text)} chars"


# ── a downstream is not required to start ────────────────────────────────────

def test_it_starts_without_a_downstream_card():
    """"Don't wire the chassis yet, I just want to see what it computes" is a
    legitimate — and the most common — way to bring this card up. Refusing
    demanded a robot that can move before its decisions could be observed."""
    card = _card()
    node = _FakeNode()
    card._executor = object()
    card._open_publisher = lambda: setattr(card, "_node", node)
    out = card.dispatch("navi", {"action": "start",
                                 "input_topics": ["/cam/objects",
                                                  "/cam/visual_depth"]})
    assert out["state"] == "running"
    assert any("不会驱动任何硬件" in note for note in out["degraded"])


def test_an_unbound_card_says_so_in_info():
    """A card that looks running but drives nothing must be distinguishable
    from one that is actually connected to a chassis."""
    card = _card()
    card._running = True
    card._descriptor = {}
    card._binding = {"objects": "/o", "depth_map": "/d", "odom": "/r1/state/odom"}
    assert any("不会驱动任何硬件" in n for n in card._degradations())


def test_a_connected_card_does_not_claim_to_be_unbound():
    card = _card()
    card._running = True
    card._descriptor = _descriptor()
    card._binding = {"objects": "/o", "depth_map": "/d", "odom": "/r1/state/odom"}
    card._objects_frame = (1280, 720)
    assert card._degradations() == []


def test_negotiation_is_still_strict_when_a_downstream_is_present():
    """Loosening the no-downstream case must not loosen the real one: that is
    where hardware moves, and a mismatch has to be refused at start."""
    out = _card().dispatch("navi", {"action": "start",
                                    "control_interface": _descriptor(mode="joint_position")})
    assert out["state"] == "error" and "twist" in out["message"]


def test_info_returns_topic_out_so_the_dashboard_can_subscribe():
    """agent-core registers monitored topics from `info()['topic_out']`, not
    from the tool schema (`api/config.py`, after starting each card). Without
    it the card runs correctly and the messages are genuinely on the bus, while
    the canvas data-flow panel stays empty for ever — which reads as the card
    producing nothing."""
    out = _card().dispatch("navi", {"action": "info"})["topic_out"]
    assert out == [{"topic": navi_plugin.DEFAULT_TOPIC,
                    "format": "control/velocity"},
                   # The human-only overlay is a port like any other: a card
                   # that publishes it without declaring it is invisible in the
                   # panel while being perfectly healthy everywhere else.
                   {"topic": "/actucore/navi/view", "format": "image/jpeg"},
                   {"topic": "/actucore/navi/head_cmd",
                    "format": "control/head_velocity"}]


def test_info_and_the_schema_agree_about_the_output_topic():
    """Two places name it; they must not drift."""
    card = _card()
    assert (card.dispatch("navi", {"action": "info"})["topic_out"][0]["topic"]
            == card.get_tools()[0]["topic_out"][0]["topic"])


def test_an_idle_card_blames_itself_rather_than_vop():
    """The card knows its own state; pointing at the upstream sends someone to
    investigate something that is working. Seen on r1_sz after a container
    restart: vop was publishing fine and the message said to go check it."""
    out = _card().dispatch("navi", {"action": "list_visible_objects"})
    assert "未在运行" in out["message"] and "vop" not in out["message"]


def test_a_running_card_with_no_frames_does_point_at_vop():
    card = _card()
    card._running = True
    card._binding = {"objects": "/cam/objects"}
    assert "/cam/objects" in card.dispatch(
        "navi", {"action": "list_visible_objects"})["message"]


def test_an_idle_card_reports_no_degradations():
    """"Running, but missing something" is what a degradation means. An idle
    card has nothing bound because it has not started, and reporting "only the
    depth summary is wired" there is inventing a fact."""
    assert _card()._degradations() == []


# ── the stream describes itself ──────────────────────────────────────────────

def _first_command(card):
    card._running = True
    card._state = navi_plugin.policy_mod.State(target="chair")
    card._objects = {"objects": [{"name": "chair", "confidence": 0.9,
                                  "position": [0.5, 0.0]}]}
    card._objects_ms = 10 ** 13
    card._depth_bands = {"left": 5.0, "center": 5.0, "right": 5.0}
    card._depth_ms = 10 ** 13
    card._config.max_obs_age_ms = 10 ** 13
    # The policy will not command anything from a track it has not confirmed,
    # so the card has to tick a few times before there is a first command at
    # all. Dropping the unconfirmed ticks keeps this about the descriptor echo.
    for _ in range(card._config.confirm_hits):
        message = card.next_command()
        if message is not None:
            return message
    return card.next_command()


def test_the_first_command_names_its_axes_even_with_no_downstream():
    """A twist producer knows what its six numbers are called: the order is
    fixed by the protocol. Leaving them unnamed pushes "call them joint1..6"
    onto the renderer, and on a chassis that labels the yaw rate `joint6`."""
    message = _first_command(_card())
    assert message["control_interface"]["joint_names"] == \
        ["vx", "vy", "vz", "wx", "wy", "wz"]


def test_a_downstream_descriptor_is_echoed_in_preference():
    """The driver's own descriptor carries real limits, which is what gives the
    dashboard's range bars a scale instead of inferring one from extremes."""
    card = _card()
    card._descriptor = _descriptor()
    assert _first_command(card)["control_interface"] is card._descriptor


def test_the_descriptor_is_not_echoed_on_every_command():
    """It is a constant with a hundred numbers in it; at 10 Hz echoing it every
    time multiplies the command stream for no new information."""
    card = _card()
    first = _first_command(card)
    assert "control_interface" in first
    assert first["seq"] == 1, "the echo is keyed on the sequence number"
    assert "control_interface" not in card.next_command()


def test_navigate_to_tells_the_model_it_searches_on_its_own():
    """Otherwise the model tries to help: it sees an empty
    `list_visible_objects`, concludes the target is absent, and either gives up
    or starts issuing its own turn commands — fighting a card that was about to
    turn anyway, over a chassis they share."""
    text = _tool()["inputSchema"]["x-action-params"]["navigate_to"]["description"]
    assert "不必现在就看得见" in text and "转身搜索" in text


def test_list_visible_objects_does_not_read_as_an_existence_check():
    """It reports what is in frame right now. A model reading an empty list as
    "there is no chair here" refuses a navigation that a quarter turn would
    have satisfied."""
    text = _tool()["inputSchema"]["x-action-params"]["list_visible_objects"]["description"]
    assert "不代表目标不存在" in text


def test_a_clear_goal_does_not_have_to_list_first():
    """"Go to the sofa" needs no disambiguation. Telling the model to list
    first costs a round trip on every navigation and invites it to treat an
    empty list as a reason not to go."""
    params = _tool()["inputSchema"]["x-action-params"]
    assert "不必先" in params["navigate_to"]["description"]
    assert "甄别" in params["list_visible_objects"]["description"]


# ── the tracker needs the whole twist, not just forward speed ────────────────

def test_odometry_is_read_on_all_three_axes_the_policy_uses():
    """`vx` alone was enough for the stuck detector, which is all there used to
    be. The tracker compensates its prediction for the robot's whole twist, and
    **yaw matters most**: on a legged chassis turning is what moves a target
    across the frame fastest, and a yaw rate read as zero puts the prediction
    the full rotation out within a few ticks."""
    card = _card()

    class _Message:
        data = json.dumps({"schema": "motus.odom/1", "frame": "body",
                           "stamp_ms": 1, "twist": [0.4, None, None, None, None, 1.0]})

    card._on_string("odom", _Message())
    assert card._odom == {"vx": 0.4, "vy": None, "wz": 1.0}


def test_an_unmeasured_axis_stays_none_rather_than_zero():
    """The whole reason motus.odom/1 forbids reporting 0.0 for an axis nobody
    measured. A robot that cannot answer "am I turning" must not have its own
    rotation assumed away — the tracker would then predict a stationary world
    while the chassis spins."""
    card = _card()

    class _Message:
        data = json.dumps({"schema": "motus.odom/1", "frame": "body",
                           "stamp_ms": 1, "twist": [None] * 6})

    card._on_string("odom", _Message())
    assert card._odom == {"vx": None, "vy": None, "wz": None}


def test_the_listing_bar_and_the_chasing_bar_agree():
    """These used to disagree by an order of magnitude — ten frames to appear in
    `list_visible_objects`, one frame to start driving a chassis — and the
    *listing* was the strict one."""
    card = _card()
    ratio = card._config.confirm_hits / card._config.confirm_window
    assert card._stability_bar(10) == round(10 * ratio)
    assert card._stability_bar(1) == 1, "never ask for more frames than exist"


def test_a_lost_target_tells_the_caller_to_look_before_retrying():
    """A detector's class for one object is not stable: the same fire
    extinguisher on r1_sz was reported 373 times as `fire extinguisher` in one
    recording and as `bottle` twenty minutes later. So "not found" far more
    often means the name does not match than that the thing is absent, and a
    caller told only "lost" retries the same wrong name or gives up."""
    text = _tool()["inputSchema"]["x-action-params"]["navigate_to"]["description"]
    assert "list_visible_objects" in text
    assert "类别并不稳定" in text


# ── generic configuration and Driver-owned capabilities ───────────────────

def test_the_dialog_exposes_only_generic_card_configuration():
    keys = set(_tool()["configSchema"]["properties"])
    assert keys == {"rate_hz", "stop_distance_m", "obstacle_stop_m"}


def test_only_default_stop_distance_is_available_to_the_config_action():
    tool = _tool()
    assert tool["inputSchema"]["x-action-params"]["config"]["params"] == [
        "stop_distance_m"]
    assert tool["inputSchema"]["x-action-params"]["navigate_to"]["params"] == [
        "target", "stop_distance_m", "stop_tolerance_m"]


def test_driver_owned_controls_are_not_public_parameters():
    tool = _tool()
    hidden = {"k_yaw", "k_fwd", "adaptive_k_yaw", "adaptive_k_fwd",
              "search_rate", "vx_max", "vy_max", "wz_max", "use_lateral"}
    assert hidden.isdisjoint(tool["inputSchema"]["properties"])
    assert hidden.isdisjoint(tool["configSchema"]["properties"])


def test_generic_defaults_are_visible_only_in_info():
    info = _card()._info()
    assert info["config"]["k_yaw"] == 0.6
    assert info["config"]["k_fwd"] == 0.6
    assert info["config"]["search_rate"] == 0.6
    assert info["config"]["max_obs_age_ms"] == 500
    assert info["config"]["stop_tolerance_m"] == 0.05
    assert info["config"]["arrival_distance_m"] == pytest.approx(0.85)
    assert info["gains"]["yaw"]["source"] == "configured_default"


def _running_generic_card(**cfg):
    card = _card(**cfg)
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode({
        "/camera/depth": ["sensor_msgs/msg/CompressedImage"],
    }))
    result = card._start({
        "control_interface": _descriptor(limits={
            "lower": [-0.3, 0, 0, 0, 0, -1.0],
            "upper": [0.3, 0, 0, 0, 0, 1.0],
            "min_magnitude": [0, 0, 0, 0, 0, 0],
        }, footprint={"half_width": 0.22, "source": "measured"}),
        "input_topics": ["/cam/objects", "/camera/depth"],
    })
    assert result["state"] == "running", result
    return card


def test_driver_limits_derive_lateral_capability_and_clamp_search_only_for_safety():
    card = _running_generic_card(search_rate=0.6)
    assert card._config.vx_max == 0.3
    assert card._config.vy_max == 0.0
    assert card._config.use_lateral is False
    assert card._config.wz_max == 1.0
    assert card._config.search_rate == 0.6
    card._stop()

    limited = _card(search_rate=0.6)
    config = navi_plugin.policy_mod.Config(search_rate=0.6)
    navi_plugin.policy_mod.adopt_limits(config, _descriptor(limits={
        "lower": [-0.3, 0, 0, 0, 0, -0.4],
        "upper": [0.3, 0, 0, 0, 0, 0.4],
    }))
    assert config.search_rate == 0.4
    assert limited._config.search_rate == 0.6


def test_driver_response_is_adopted_and_reported_as_read_only():
    card = _card()
    descriptor = _descriptor(response={
        "wz": {"source": "measured", "gain": 0.75,
               "delay_s": 0.2, "settling_s": 0.4},
    })
    card._config = navi_plugin.policy_mod.Config()
    notes = navi_plugin.policy_mod.adopt_response(card._config, descriptor)
    info = card._info()
    assert card._config.response_yaw_gain is not None
    assert info["gains"]["yaw"]["source"] == "driver_response"
    assert len(notes) == 1 and "response.wz" in notes[0]


@pytest.mark.parametrize("response", [
    {},
    {"wz": {"source": "unknown", "gain": 0.75}},
    {"wz": {"source": "measured", "gain": 0}},
])
def test_absent_or_invalid_driver_response_keeps_configured_gain(response):
    card = _card()
    notes = navi_plugin.policy_mod.adopt_response(
        card._config, _descriptor(response=response))
    assert card._config.response_yaw_gain is None
    assert card._info()["gains"]["yaw"]["base"] == 0.6
    if response:
        assert len(notes) == 1 and "0.6" in notes[0]
    else:
        assert notes == []


def test_stop_tolerance_is_per_navigation_and_resets_to_five_centimetres():
    card = _running_generic_card(stop_distance_m=0.8)
    first = card._navigate_to({"target": "person", "stop_distance_m": 1.2,
                               "stop_tolerance_m": 0.1})
    assert first["arrival_distance_m"] == pytest.approx(1.3)
    second = card._navigate_to({"target": "chair"})
    assert second["stop_tolerance_m"] == 0.05
    assert second["arrival_distance_m"] == pytest.approx(1.25)
    assert card._config.stop_tolerance_m == 0.05
    card._stop()


@pytest.mark.parametrize("key", ["stop_distance_m", "stop_tolerance_m"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, True, "bad"])
def test_invalid_navigation_distance_is_atomic(key, value):
    card = _running_generic_card()
    card._navigate_to({"target": "person", "stop_distance_m": 1.2,
                       "stop_tolerance_m": 0.1})
    state, config, action_id = card._state, card._config, card._acp_action_id
    args = {"target": "chair", "stop_distance_m": 2.0,
            "stop_tolerance_m": 0.2, key: value}
    result = card._navigate_to(args)
    assert result["state"] == "error" and key in result["message"]
    assert card._state is state and state.target == "person"
    assert card._config is config and card._acp_action_id == action_id
    card._stop()


def test_odom_timing_selects_the_bound_topic_and_computes_freshness():
    card = _card()
    card._binding = {"odom": "/robot/state/odom"}
    card._adopt_odom_interface({
        "schema": "motus.odom/1", "topic": "/robot/state/odom",
        "rate_hz": 10,
        "timing": {"stamp_source": "received",
                   "max_measurement_delay_ms": 120},
    }, bound_topic="/robot/state/odom")
    assert card._odom_max_age_ms == 420


@pytest.mark.parametrize("age_ms", [420, 421])
def test_declared_odom_timing_is_independent_of_visual_freshness(monkeypatch, age_ms):
    card = _card(max_obs_age_ms=1000)
    now_ms = 123_456
    monkeypatch.setattr(navi_plugin.time, "time", lambda: now_ms / 1000)
    card._adopt_odom_interface({
        "schema": "motus.odom/1", "rate_hz": 10,
        "timing": {"stamp_source": "received",
                   "max_measurement_delay_ms": 120},
    }, bound_topic="/robot/state/odom")
    card._objects = {"objects": []}
    card._depth_bands = {"center": 2.0}
    card._objects_ms = card._depth_ms = now_ms - 900
    card._odom = {"vx": 0.1, "vy": 0.0, "wz": 0.0}
    card._odom_ms = now_ms - age_ms

    objects, depth, odom = card.observation()
    assert objects is card._objects
    assert depth is not None
    expected_ok = age_ms <= min(420, card._config.max_feedback_gap_ms)
    assert odom == (card._odom if expected_ok else None)


@pytest.mark.parametrize("interface", [
    {},
    {"schema": "wrong", "rate_hz": 10,
     "timing": {"stamp_source": "received", "max_measurement_delay_ms": 20}},
    {"schema": "motus.odom/1", "topic": "/other", "rate_hz": 10,
     "timing": {"stamp_source": "received", "max_measurement_delay_ms": 20}},
    {"schema": "motus.odom/1", "rate_hz": 10,
     "timing": {"stamp_source": "host", "max_measurement_delay_ms": 20}},
])
def test_missing_or_invalid_odom_timing_falls_back_without_blocking(interface):
    card = _card()
    card._adopt_odom_interface(interface, bound_topic="/robot/state/odom")
    assert card._odom_max_age_ms == 500
    assert card._odom_notes


@pytest.mark.parametrize("timing", [[1], "received", True, 1])
def test_non_object_odom_timing_falls_back_without_blocking(timing):
    card = _card()
    card._adopt_odom_interface({
        "schema": "motus.odom/1", "rate_hz": 10, "timing": timing,
    }, bound_topic="/robot/state/odom")
    assert card._odom_interface == {}
    assert card._odom_max_age_ms == 500
    assert card._odom_notes


@pytest.mark.parametrize("age_ms", [900, 1000, 1001])
@pytest.mark.parametrize("role", ["objects", "depth"])
def test_visual_observation_freshness_boundary(monkeypatch, age_ms, role):
    card = _card(max_obs_age_ms=1000)
    now_ms = 123_456
    monkeypatch.setattr(navi_plugin.time, "time", lambda: now_ms / 1000)
    card._objects = {"objects": []}
    card._depth_bands = {"center": 2.0}

    card._objects_ms = card._depth_ms = now_ms
    setattr(card, f"_{role}_ms", now_ms - age_ms)
    objects, depth, _ = card.observation()
    if role == "objects" and age_ms > 1000:
        assert objects is None
    else:
        assert objects is card._objects
    if role == "depth" and age_ms > 1000:
        assert depth is None
    else:
        assert depth is not None and depth["map"] is None and depth["bands"] == {"center": 2.0}


@pytest.mark.parametrize("age_ms", [900, 1000, 1001])
def test_visual_age_controls_publication_without_rewriting_stamp(monkeypatch, age_ms):
    now_ms = 123_456
    monkeypatch.setattr(navi_plugin.time, "time", lambda: now_ms / 1000)
    card = _card()
    assert _first_command(card) is not None
    card._config.max_obs_age_ms = 1000
    card._objects_ms = card._depth_ms = now_ms - age_ms

    message = card.next_command()
    if age_ms > 1000:
        assert message is None
        assert card._last_decision.status == navi_plugin.policy_mod.BLIND
    else:
        assert message is not None
        assert message["stamp_ms"] == now_ms
        assert message["obs_stamp_ms"] == now_ms - age_ms
        assert message["ttl_ms"] == card._ttl_ms == 300


def test_invalid_odom_contract_keeps_legacy_receipt_time(monkeypatch):
    card = _card()
    card._adopt_odom_interface({
        "schema": "motus.odom/1", "rate_hz": 10,
        "timing": {"stamp_source": "host", "max_measurement_delay_ms": 20},
    }, bound_topic="/robot/state/odom")
    monkeypatch.setattr(navi_plugin.time, "time", lambda: 123.456)

    class _Message:
        data = json.dumps({"schema": "motus.odom/1", "stamp_ms": 1,
                           "twist": [0.1, 0, 0, 0, 0, 0.2]})

    card._on_string("odom", _Message())
    assert card._odom_interface == {}
    assert card._odom_ms == 123456


def test_valid_odom_contract_uses_the_producer_stamp(monkeypatch):
    card = _card()
    card._adopt_odom_interface({
        "schema": "motus.odom/1", "rate_hz": 10,
        "timing": {"stamp_source": "robot", "max_measurement_delay_ms": 20},
    }, bound_topic="/robot/state/odom")
    monkeypatch.setattr(navi_plugin.time, "time", lambda: 123.456)

    class _Message:
        data = json.dumps({"schema": "motus.odom/1", "stamp_ms": 7,
                           "twist": [0.1, 0, 0, 0, 0, 0.2]})

    card._on_string("odom", _Message())
    assert card._odom_ms == 7


# ── 相机几何沿连线传下来（motus.camera/1）──────────────────────────────────────

_DEPTH_TOPIC = "/ubuntu/camera/main/visual_depth"
_OBJECTS_TOPIC = "/ubuntu/camera/main/objects"


def _decl(topic, **over):
    out = {"schema": "motus.camera/1", "topic": topic,
           "id": "unitree/r1/camera_main", "width": 640, "height": 480,
           "half_fov_rad": 0.888, "source": "inherited"}
    out.update(over)
    return out


def _binding(**over):
    out = {"objects": _OBJECTS_TOPIC, "depth_map": _DEPTH_TOPIC,
           "depth_summary": "", "odom": ""}
    out.update(over)
    return out


def test_the_card_adopts_the_geometry_of_whichever_topic_carries_the_depth():
    """Joined on the topic this card bound, not on list position and not on the
    upstream card's name — inputs are dispatched by what they carry, on purpose,
    so a different depth source has to keep working."""
    card = _card(half_fov_rad=0.55)
    assert card._adopt_camera({_DEPTH_TOPIC: _decl(_DEPTH_TOPIC)}, _binding()) == ""
    assert card._config.half_fov_rad == 0.888
    assert any("0.888" in note for note in card._camera_notes)


def test_a_declaration_for_some_other_topic_is_not_used_for_the_depth():
    """The failure this keying prevents: one lens's geometry silently applied to
    another lens's picture."""
    card = _card(half_fov_rad=0.55)
    card._adopt_camera({"/somewhere/else": _decl("/somewhere/else")}, _binding())
    assert card._config.half_fov_rad == 0.55
    assert card._camera_notes, "用了兜底值就得说出来"


def test_the_note_reaches_degraded_where_an_operator_will_see_it():
    card = _card(half_fov_rad=0.55)
    card._running = True
    card._adopt_camera(None, _binding())
    card._binding = _binding()
    assert any("camera_info" in note for note in card._degradations())


def test_only_a_summary_is_enough_to_carry_the_geometry():
    """Depth-summary-only is an existing degraded tier. It is still a camera, so
    it still has a field of view."""
    card = _card(half_fov_rad=0.55)
    summary = "/ubuntu/camera/main/visual_depth/summary"
    card._adopt_camera({summary: _decl(summary)},
                       _binding(depth_map="", depth_summary=summary))
    assert card._config.half_fov_rad == 0.888


def _a3_pair():
    rgb = "/agibot_a3/camera_chest_front_d457_rgb"
    binding = _binding(objects=rgb + "/objects", depth_map=rgb + "/visual_depth")
    declarations = [_decl(binding[k], id="agibot/a3/chest_front_d457/rgb")
                    for k in ("objects", "depth_map")]
    card = _card(max_obs_age_ms=500)
    assert not card._adopt_camera(declarations, binding)
    return card


def test_a3_native_depth_is_not_registered_rgb():
    binding = _binding(objects="/agibot_a3/camera_chest_front_d457_rgb/objects",
                       depth_map="/agibot_a3/camera_chest_front_d457_depth")
    decls = [_decl(binding["objects"], id="agibot/a3/chest_front_d457/rgb"),
             _decl(binding["depth_map"], id="agibot/a3/chest_front_d457/depth")]
    assert "不同的相机" in _card()._adopt_camera(decls, binding)


@pytest.mark.parametrize("stamp", [None, 0, True, "10", float("nan"), 9.1, 9.5, 10.01])
def test_a3_rejects_unusable_or_expired_frames(monkeypatch, stamp):
    monkeypatch.setattr(navi_plugin.time, "time", lambda: 10.)
    card = _a3_pair()
    for role in ("objects", "depth_summary"):
        card._on_string(role, SimpleNamespace(data=json.dumps(
            {"image_stamp": stamp, "timestamp": 10., "objects": []})))
    assert card._objects_ms == card._depth_ms == 0


def _a3_depth(card, ms):
    stamp = SimpleNamespace(sec=ms // 1000, nanosec=(ms % 1000) * 10**6)
    card._on_depth_map(SimpleNamespace(header=SimpleNamespace(stamp=stamp),
                                      data=zlib.compress(b"\xd0\x07" * (640 * 480))))


def _a3_objects(card, stamp):
    card._on_string("objects", SimpleNamespace(data=json.dumps(
        {"image_stamp": stamp, "objects": [{"name": "desk", "position": [0., 0.]}]})))


@pytest.mark.parametrize("ms", [0, 9100, 9500, 10001])
def test_a3_bad_depth_header_cannot_fall_back_to_arrival(monkeypatch, ms):
    monkeypatch.setattr(navi_plugin.time, "time", lambda: 10.)
    card = _a3_pair()
    _a3_depth(card, ms)
    assert card.observation()[1] is None


@pytest.mark.parametrize("image,depth,expected", [(9.8, 9510, 9510), (9.6, 9900, 9600)])
def test_a3_command_uses_oldest_snapshot_despite_new_callbacks(monkeypatch, image, depth, expected):
    monkeypatch.setattr(navi_plugin.time, "time", lambda: 10.)
    card = _a3_pair()
    _a3_objects(card, image)
    _a3_depth(card, depth)

    def decide(**inputs):
        assert inputs["detections"] and inputs["depth"]["map"] is not None
        _a3_objects(card, 9.99)
        _a3_depth(card, 9990)
        return navi_plugin.policy_mod.Decision([.1, 0, 0, 0, 0, 0], "approaching")

    monkeypatch.setattr(navi_plugin.policy_mod, "step", decide)
    assert card.next_command()["obs_stamp_ms"] == expected


def test_a3_rechecks_expiry_after_decision_and_preserves_stop(monkeypatch):
    now = [10.]
    monkeypatch.setattr(navi_plugin.time, "time", lambda: now[0])
    card = _a3_pair()
    _a3_objects(card, 9.8)
    _a3_depth(card, 9510)

    def slow_step(**inputs):
        now[0] += .02
        return navi_plugin.policy_mod.Decision([.1, 0, 0, 0, 0, 0], "approaching")

    monkeypatch.setattr(navi_plugin.policy_mod, "step", slow_step)
    assert card.next_command() is None
    assert card._seq == 0
    monkeypatch.setattr(navi_plugin.policy_mod, "step", lambda **kw:
                        navi_plugin.policy_mod.Decision([0.] * 6, "arrived"))
    assert card.next_command()["values"] == [0.] * 6


def test_two_different_cameras_refuse_to_start():
    """vop reports a normalised offset, the depth map is a grid of distances, and
    this card turns both into metres with **one** field of view — which is only
    correct if they are the same lens.

    Nothing has ever enforced it: inputs bind by what they carry, so camera A's
    vop plus camera B's depth has always been wirable and would produce
    confidently wrong distances with nothing in any log. The original navi plan
    promised this check and never implemented it; both sides declaring an `id`
    makes it a comparison.
    """
    card = _card()
    problem = card._adopt_camera({
        _DEPTH_TOPIC: _decl(_DEPTH_TOPIC, id="unitree/r1/camera_main"),
        _OBJECTS_TOPIC: _decl(_OBJECTS_TOPIC, id="unitree/r1/camera_left"),
    }, _binding())
    assert "不同的相机" in problem
    assert "camera_left" in problem and "camera_main" in problem


def test_one_side_declaring_nothing_is_not_treated_as_a_mismatch():
    """Half the cards in the repo declare nothing. Refusing on a missing
    declaration would fail every canvas that has not been updated yet."""
    card = _card()
    assert card._adopt_camera({_DEPTH_TOPIC: _decl(_DEPTH_TOPIC)}, _binding()) == ""
    assert card._adopt_camera({}, _binding()) == ""


def test_the_same_camera_on_both_inputs_is_accepted():
    card = _card()
    assert card._adopt_camera({
        _DEPTH_TOPIC: _decl(_DEPTH_TOPIC),
        _OBJECTS_TOPIC: _decl(_OBJECTS_TOPIC),
    }, _binding()) == ""


def test_a_camera_that_never_said_its_resolution_is_reported():
    """Not a cosmetic loss. Without the frame size vop's pixel boxes cannot be
    normalised, and `target_distance` silently drops from "percentile over the
    whole target" to "one patch at its centre" — the degradation this card
    documents as the cost of running vop without `publish_bbox`, reached by a
    different route and, until now, reported by nothing."""
    card = _card()
    card._running = True
    card._descriptor = _descriptor()
    card._binding = {"objects": "/o", "depth_map": "/d", "odom": "/r1/state/odom"}
    assert any("像素框无法归一化" in n for n in card._degradations())


def test_normalised_vop_boxes_work_without_a_camera_size_declaration():
    card = _card()
    card._running = True
    card._descriptor = _descriptor()
    card._binding = {"objects": "/o", "depth_map": "/d", "odom": "/a3/odom"}
    card._state.target = "chair"
    card._objects = {"objects": [{"name": "chair", "bbox_norm": [0.2, 0.3, 0.5, 0.7]}]}
    assert card._box_stats()["target_has_box"] == 1
    assert not any("像素框无法归一化" in note for note in card._degradations())


def test_the_box_counters_localise_a_missing_overlay_box():
    """Four things have to line up for the overlay to draw a box, and "no box"
    used to be one symptom for all four. These counters say which."""
    card = _card()
    card._objects_frame = (1000, 500)
    card._state.target = "person"
    card._objects = card._normalise_boxes({"objects": [
        {"name": "person", "bbox": [100, 50, 300, 450], "position": [0.0, 0.0]},
        {"name": "chair", "bbox": [0, 0, 10, 10], "position": [0.5, 0.0]},
        {"name": "person", "position": [0.2, 0.0]},        # detector gave no box
    ]})
    stats = card._box_stats()
    assert stats == {"detections": 3, "with_bbox": 2, "with_bbox_norm": 2,
                     "matching_target": 2, "target_has_box": 1}


def test_a_pixel_box_becomes_a_normalised_one():
    card = _card()
    card._objects_frame = (1000, 500)
    out = card._normalise_boxes({"objects": [{"name": "person",
                                              "bbox": [100, 50, 300, 450]}]})
    assert out["objects"][0]["bbox_norm"] == [0.1, 0.1, 0.3, 0.9]


def test_without_a_declaration_no_box_is_invented():
    """Inferring the resolution from a box that happens to be large is exactly
    the plausible guess this card keeps being bitten by."""
    card = _card()
    out = card._normalise_boxes({"objects": [{"name": "person",
                                              "bbox": [100, 50, 300, 450]}]})
    assert "bbox_norm" not in out["objects"][0]


# ── 渲染不许占用喂底盘的那条线程 ─────────────────────────────────────────────

def test_the_tick_hands_the_frame_off_instead_of_rendering_it():
    """Rendering a frame costs **27 ms measured on Orin 5** — a quarter of a
    10 Hz command period. Doing it inline stalls the stream that feeds the
    chassis every time the overlay ticks.

    The module said a picture for a human must not be able to stop a robot;
    that was written about exceptions, and only exceptions were guarded.
    Latency is the same promise.
    """
    import queue as _queue

    card = _card()
    card._running = True
    card._view_queue = _queue.Queue(maxsize=1)
    card._view_publisher = object()
    card._state.target = "person"

    card._publish_view()
    assert card._view_queue.qsize() == 1, "tick 没有把帧交出去"
    snapshot = card._view_queue.get_nowait()
    # Everything the worker needs, and nothing that has to be recomputed on the
    # tick to get it.
    assert set(snapshot) >= {"depth_m", "objects", "jpeg", "decision", "track",
                             "bearing", "target", "clearance", "coverage"}


def test_a_backed_up_queue_keeps_the_newest_frame():
    """One slot, newest wins. An overlay frame from two seconds ago is worse
    than a dropped one — the same rule the camera frames upstream follow."""
    import queue as _queue

    card = _card()
    card._running = True
    card._view_queue = _queue.Queue(maxsize=1)
    card._view_publisher = object()
    card._view_queue.put_nowait({"stale": True})

    card._view_next_at = 0.0
    card._publish_view()
    assert "stale" not in card._view_queue.get_nowait()


def test_the_tick_does_nothing_when_the_overlay_is_off():
    card = _card(view_hz=0)
    card._running = True
    assert card._publish_view() is None


def test_the_bearing_is_snapshotted_as_a_number_not_as_the_track():
    """The Track is mutated in place by the tick; handing the object to another
    thread would let the renderer read it mid-update. A float cannot tear."""
    import queue as _queue

    card = _card()
    card._running = True
    card._view_queue = _queue.Queue(maxsize=1)
    card._view_publisher = object()
    card._publish_view()
    snapshot = card._view_queue.get_nowait()
    assert snapshot["bearing"] is None or isinstance(snapshot["bearing"], float)


def test_depth_loading_defers_one_type_until_publisher_is_known():
    card = _card(); node = _FakeNode()
    card._running = True
    card._node = node
    bound, problem = card._bind_inputs(node, ['/cam/objects', '/q5/camera/depth'])
    assert problem == '' and bound['depth_map'] == '/q5/camera/depth'
    assert not any(t[1] == '/q5/camera/depth' for t in node.subscription_details)
    # A CompressedImage publisher appears and the deferred bind completes.
    # It used to be `sensor_msgs/msg/Image` here: `image/depth-z16` is retired,
    # because every driver that published it already produced exactly 640x480
    # little-endian 16UC1 and now compresses in the driver
    # (phanthymotus-driver#419). A depth topic still carrying a raw Image is a
    # stale driver image, and is refused by type rather than decoded.
    node.graph['/q5/camera/depth'] = ['sensor_msgs/msg/CompressedImage']
    node.timers[0]()
    assert [t[0].__name__ for t in node.subscription_details
            if t[1] == '/q5/camera/depth'] == ['CompressedImage']
    assert node.timers == []


def test_bumi_zlib_and_q5_raw_declarations_each_bind_one_type_without_graph():
    for fmt, name in [('image/depth-zlib', 'CompressedImage')]:
        card = _card(); node = _FakeNode()
        _, problem = card._bind_inputs(node, ['/cam/objects', '/camera/depth'], {'/camera/depth': {'format': fmt}})
        assert problem == ''
        assert [t[0].__name__ for t in node.subscription_details if t[1] == '/camera/depth'] == [name]


def test_jpeg_preview_never_becomes_metric_depth_and_type_conflicts_refuse():
    card = _card(); node = _FakeNode({'/camera/depth_preview': ['sensor_msgs/msg/CompressedImage']})
    _, problem = card._bind_inputs(node, ['/cam/objects', '/camera/depth_preview'])
    assert problem
    for types, declaration in [(['sensor_msgs/msg/Image','sensor_msgs/msg/CompressedImage'],None),
                               (['sensor_msgs/msg/Image'], {'/camera/depth':{'format':'image/depth-zlib'}})]:
        node = _FakeNode({'/camera/depth':types})
        _, problem = card._bind_inputs(node, ['/cam/objects','/camera/depth'],declaration)
        assert problem
        assert not any(t[1] == '/camera/depth' for t in node.subscription_details)


def test_bumi_compressed_depth_creates_only_the_compressed_subscription():
    card = _card()
    node = _FakeNode({'/ubuntu/camera/depth': ['sensor_msgs/msg/CompressedImage']})
    card._node = node
    _, problem = card._bind_inputs(node, ['/cam/objects', '/ubuntu/camera/depth'])
    assert problem == ''
    details = [entry for entry in node.subscription_details
               if entry[1] == '/ubuntu/camera/depth']
    assert [entry[0].__name__ for entry in details] == ['CompressedImage']
    data = (1500).to_bytes(2, "little") * (640 * 480)
    details[0][2](SimpleNamespace(data=zlib.compress(data)))
    assert card.observation()[1]["map"][0, 0] == pytest.approx(1.5)


def test_explicit_input_binding_selects_depth_type_while_ros_graph_is_empty():
    card = _card()
    node = _FakeNode()
    _, problem = card._bind_inputs(
        node, ['/cam/objects', '/camera/depth'], None,
        {'bindings': [{'topic': '/camera/depth', 'format': 'image/depth-zlib',
                       'port_index': 2}]},
    )
    assert problem == ''
    assert [entry[0].__name__ for entry in node.subscription_details
            if entry[1] == '/camera/depth'] == ['CompressedImage']
    assert node.timers == []


def test_type_conflict_is_reported_before_any_depth_subscription_is_created():
    card = _card()
    node = _FakeNode({'/camera/depth': ['sensor_msgs/msg/Image']})
    _, problem = card._bind_inputs(
        node, ['/cam/objects', '/camera/depth'], None,
        {'/camera/depth': {'format': 'image/depth-zlib', 'port_index': 2}},
    )
    # Reported as a type conflict rather than a declaration mismatch: with z16
    # retired, `sensor_msgs/msg/Image` is not a supported depth type at all, so
    # an Image-only topic fails the observed-type check before its declaration
    # is ever compared. Either way nothing is subscribed, which is the part
    # that matters.
    assert '类型冲突' in problem
    assert not [entry for entry in node.subscription_details
                if entry[1] == '/camera/depth']


def test_unknown_depth_type_has_a_bounded_diagnostic_and_cancels_its_retry(monkeypatch):
    card = _card()
    node = _FakeNode()
    card._running = True
    card._node = node
    _, problem = card._bind_inputs(node, ['/cam/objects', '/camera/depth'])
    assert problem == '' and len(node.timers) == 1
    monkeypatch.setattr(navi_plugin.time, 'monotonic',
                        lambda: card._depth_bind_deadline + 0.01)
    node.timers[0]()
    assert len(node.timers) == 1
    assert "深度话题" in card._last_error

    # Publisher appears after the initial deadline: retry must recover.
    node.graph["/camera/depth"] = ["sensor_msgs/msg/CompressedImage"]
    node.timers[0]()
    assert node.timers == []
    assert any(
        msg_type.__name__ == "CompressedImage" and topic == "/camera/depth"
        for msg_type, topic, _, _ in node.subscription_details
    )
    assert card._last_error == ""


def test_start_stop_start_destroys_old_node_and_does_not_duplicate_depth_subscriptions():
    class _Executor:
        def remove_node(self, node):
            self.removed.append(node)

        def __init__(self):
            self.removed = []

    card = _card()
    executor = _Executor()
    card._executor = executor
    first, second = _FakeNode({'/camera/depth': ['sensor_msgs/msg/CompressedImage']}), \
                    _FakeNode({'/camera/depth': ['sensor_msgs/msg/CompressedImage']})
    nodes = iter((first, second))
    card._open_publisher = lambda: setattr(card, '_node', next(nodes))
    args = {'action': 'start', 'input_topics': ['/cam/objects', '/camera/depth']}
    assert card.dispatch('navi', args)['state'] == 'running'
    assert card.dispatch('navi', {'action': 'stop'})['state'] == 'stopped'
    assert first.destroyed and executor.removed == [first]
    assert card.dispatch('navi', args)['state'] == 'running'
    assert [item[0].__name__ for item in second.subscription_details
            if item[1] == '/camera/depth'] == ['CompressedImage']


@pytest.mark.parametrize("first_yaw_limit,expected_first", [
    (0.83, 0.6),
    (0.0, 0.0),
])
def test_search_rate_recovers_after_switching_chassis(
        monkeypatch, first_yaw_limit, expected_first):
    card = _card(search_rate=0.6)

    class Executor:
        def remove_node(self, node):
            pass

    card._executor = Executor()
    graph = {
        "/camera/depth": ["sensor_msgs/msg/CompressedImage"],
    }
    nodes = iter((_FakeNode(graph.copy()), _FakeNode(graph.copy())))
    card._open_publisher = lambda: setattr(card, "_node", next(nodes))

    # This test focuses on per-start limit negotiation.
    monkeypatch.setattr(navi_plugin.negotiate, "check",
                        lambda *args, **kwargs: [])

    def descriptor(yaw):
        return {
            "mode": card._capabilities()["control_mode"],
            "limits": {
                "lower": [-1.0, -1.0, 0, 0, 0, -yaw],
                "upper": [1.0, 1.0, 0, 0, 0, yaw],
                "min_magnitude": [0, 0, 0, 0, 0, 0.1],
            },
        }

    first = card._start({
        "control_interface": descriptor(first_yaw_limit),
        "input_topics": ["/cam/objects", "/camera/depth"],
    })
    assert first["state"] == "running", first
    assert card._config.search_rate == pytest.approx(expected_first)

    card._stop()

    second = card._start({
        "control_interface": descriptor(2.0),
        "input_topics": ["/cam/objects", "/camera/depth"],
    })
    assert second["state"] == "running", second
    assert card._config.search_rate == pytest.approx(0.6)
    card._stop()


def test_head_depth_topic_binds_as_metric_depth():
    """A driver may publish metric depth as camera/head/depth."""
    bound, problem = _bind([
        "/nvidia_desktop/camera/head/objects",
        "/nvidia_desktop/camera/head/depth",
    ])

    assert problem == ""
    assert bound["depth_map"] == "/nvidia_desktop/camera/head/depth"


def test_stop_detaches_callbacks_and_joins_view_worker_before_destroying_node():
    events = []
    card = _card()
    class Executor:
        def remove_node(self, node):
            events.append("detach")

    node = _FakeNode()
    timer = node.create_timer(.1, lambda: None)

    def destroy_timer(handle):
        assert handle is timer
        events.append("destroy timer")

    node.destroy_timer = destroy_timer
    node.destroy_node = lambda: events.append("destroy node")

    class Worker:
        def is_alive(self):
            return True

        def join(self, timeout=None):
            assert card._view_stop.is_set()
            events.append("join view")

    card._executor, card._node, card._timer = Executor(), node, timer
    card._running, card._view_thread = True, Worker()
    assert card.dispatch("navi", {"action": "stop"})["state"] == "stopped"
    assert events == ["detach", "join view", "destroy node"]


def test_executor_resumes_callbacks_after_a_retired_subscription(monkeypatch):
    import types

    executors = types.ModuleType("rclpy.executors")
    exceptions = types.ModuleType("rclpy.exceptions")

    class InvalidHandle(Exception):
        pass

    exceptions.InvalidHandle = InvalidHandle
    monkeypatch.setitem(sys.modules, "rclpy.executors", executors)
    monkeypatch.setitem(sys.modules, "rclpy.exceptions", exceptions)
    import main

    calls = []

    class Executor:
        def spin(self):
            calls.append(1)
            if len(calls) == 1:
                raise InvalidHandle("destruction requested")

    main._spin_executor(Executor())
    assert len(calls) == 2


def _spin_harness(monkeypatch, clock=None):
    """Stub out rclpy so main._spin_executor can be driven directly."""
    import types

    executors = types.ModuleType("rclpy.executors")
    exceptions = types.ModuleType("rclpy.exceptions")

    class InvalidHandle(Exception):
        pass

    exceptions.InvalidHandle = InvalidHandle
    monkeypatch.setitem(sys.modules, "rclpy.executors", executors)
    monkeypatch.setitem(sys.modules, "rclpy.exceptions", exceptions)
    import main

    sleeps = []
    monkeypatch.setattr(main.time, "sleep", lambda s: sleeps.append(s))
    if clock is None:
        monkeypatch.setattr(main.time, "monotonic", lambda: 100.0)
    else:
        monkeypatch.setattr(main.time, "monotonic", clock)
    return main, InvalidHandle, sleeps


def test_executor_absorbs_the_teardown_race_and_throttles_its_warnings(monkeypatch, caplog):
    """Humble can raise once on a take queued against a node that just left the
    executor. That is a transient: resume, warn once, and do not spam."""
    import logging

    main, InvalidHandle, sleeps = _spin_harness(monkeypatch)
    calls = [0]

    class Executor:
        def spin(self):
            calls[0] += 1
            if calls[0] <= 5:
                raise InvalidHandle("destruction requested")

    with caplog.at_level(logging.WARNING, logger=main.log.name):
        main._spin_executor(Executor())

    warns = [r for r in caplog.records if "ROS handle retired" in r.getMessage()]
    assert calls[0] == 6
    assert len(warns) == 1 and warns[0].exc_info      # first only, with traceback
    assert len(sleeps) == 3 and max(sleeps) <= 0.2    # backs off from the 3rd


def test_executor_gives_up_on_a_permanently_dead_handle(monkeypatch, caplog):
    """The other case must not be absorbed.

    An `InvalidHandle` that comes back immediately on every call means a handle
    in the executor is dead for good — which is what a plugin tearing down in
    the wrong order produces. Retrying it forever leaves the ROS layer down
    with the HTTP server still answering `info()` cheerfully, which is the
    failure this whole stack is worst at noticing. So the retry is bounded and
    the exception escapes.
    """
    import logging

    main, InvalidHandle, sleeps = _spin_harness(monkeypatch)
    calls = [0]

    class Executor:
        def spin(self):
            calls[0] += 1
            raise InvalidHandle("destruction requested")

    with caplog.at_level(logging.WARNING, logger=main.log.name):
        with pytest.raises(InvalidHandle):
            main._spin_executor(Executor())

    assert calls[0] == main._SPIN_RETRY_LIMIT + 1
    fatal = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(fatal) == 1 and "permanently dead" in fatal[0].getMessage()


def test_executor_retry_budget_resets_after_a_second_of_real_work(monkeypatch):
    """A race that recurs hours apart is still a race, not a wedged executor."""
    now = [100.0]

    def clock():
        return now[0]

    main, InvalidHandle, _ = _spin_harness(monkeypatch, clock=clock)
    calls = [0]
    budget = main._SPIN_RETRY_LIMIT

    class Executor:
        def spin(self):
            calls[0] += 1
            if calls[0] > budget * 3:
                return
            now[0] += 30.0           # spin ran for a while before the race
            raise InvalidHandle("destruction requested")

    main._spin_executor(Executor())
    assert calls[0] == budget * 3 + 1


def test_reactive_start_applies_descriptor_half_length_and_watchdog(monkeypatch):
    from plugins.navi import plugin

    descriptor = {
        "control_interface": "motus.control/1",
        "mode": "twist",
        "dof": 6,
        "limits": {
            "lower": [-0.6, 0.0, 0.0, 0.0, 0.0, -1.0],
            "upper": [0.6, 0.0, 0.0, 0.0, 0.0, 1.0],
            "min_magnitude": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        "footprint": {"half_width": 0.25, "half_length": 0.42},
        "rate": {"max_hz": 20.0, "expected_hz": 10.0, "watchdog_ms": 1200},
    }

    card = plugin.NaviPlugin({}, executor=None)
    monkeypatch.setattr(card, "_open_publisher", lambda: None)
    monkeypatch.setattr(card, "_adopt_camera", lambda *a, **k: "")
    monkeypatch.setattr(
        card, "_bind_inputs",
        lambda *_a, **_k: ({"objects": "/cam/objects", "depth_map": "/cam/depth"}, ""),
    )

    result = card._start({
        "control_interface": descriptor,
        "input_topics": ["/cam/objects", "/cam/depth"],
    })
    assert result["state"] == "running"
    assert card._config.reactive_rear_m == pytest.approx(0.84)
    assert card._config.reactive_hold_s == pytest.approx((card._ttl_ms + 1200 + 50.0) / 1000.0)

    # Summary-only depth still adopts descriptor reactive bounds.
    card_summary = plugin.NaviPlugin({}, executor=None)
    monkeypatch.setattr(card_summary, "_open_publisher", lambda: None)
    monkeypatch.setattr(card_summary, "_adopt_camera", lambda *a, **k: "")
    monkeypatch.setattr(
        card_summary, "_bind_inputs",
        lambda *_a, **_k: ({"objects": "/cam/objects", "depth_summary": "/cam/summary"}, ""),
    )
    res_summary = card_summary._start({
        "control_interface": descriptor,
        "input_topics": ["/cam/objects", "/cam/summary"],
    })
    assert res_summary["state"] == "running"
    assert card_summary._config.reactive_rear_m == pytest.approx(0.84)
    assert card_summary._config.reactive_hold_s == pytest.approx((card_summary._ttl_ms + 1200 + 50.0) / 1000.0)


@pytest.mark.parametrize("fail_stage", ["bind", "camera"])
def test_failed_start_unwinds_allocated_node_and_view_worker(monkeypatch, fail_stage):
    events = []
    card = _card()

    class Worker:
        def is_alive(self):
            return True

        def join(self, timeout=None):
            assert card._view_stop.is_set()
            events.append("join view")

    def fake_open():
        node = _FakeNode()
        node.destroy_node = lambda: events.append("destroy node")
        card._node = node
        card._view_stop.clear()
        card._view_thread = Worker()

    monkeypatch.setattr(card, "_open_publisher", fake_open)
    if fail_stage == "bind":
        monkeypatch.setattr(card, "_bind_inputs", lambda *a, **k: ({}, "bad binding"))
    else:
        monkeypatch.setattr(
            card, "_bind_inputs",
            lambda *a, **k: ({"objects": "/cam/objects", "depth_map": "/cam/depth"}, ""),
        )
        monkeypatch.setattr(card, "_adopt_camera", lambda *a, **k: "camera mismatch")

    result = card.dispatch("navi", {
        "action": "start",
        "input_topics": ["/cam/objects", "/cam/depth"],
    })
    assert result["state"] == "error"
    assert not card._running
    assert card._node is None
    assert card._view_thread is None
    assert events == ["join view", "destroy node"]

