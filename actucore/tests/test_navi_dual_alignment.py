"""Public rotation actions share one selected target and one completion decision."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugins.navi import plugin as navi_plugin
from plugins.navi import policy as P
from test_navi_card import _FakeNode, _card
from test_navi_rotate_to import _head_servo_descriptor, _loco_servo_descriptor


def _start(monkeypatch, actuator="auto", **options):
    clock = [1000.0]
    monkeypatch.setattr(navi_plugin.time, "time", lambda: clock[0])
    node = _FakeNode()
    card = _card(**options)
    card._open_publisher = lambda: setattr(card, "_node", node)
    assert card.dispatch("navi", {
        "action": "start",
        "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interfaces": {"0": _loco_servo_descriptor(), "2": _head_servo_descriptor()},
    })["state"] == "running"
    action = card.dispatch("navi", {"action": "rotate_to", "actuator": actuator,
                                    "target": "chair", "continuous": False})
    inputs = {topic: cb for _, topic, cb, _ in node.subscription_details}
    calls = []
    card._post_acp = lambda *args: calls.append(args)

    def observation(positions):
        clock[0] += .1
        payload = {"timestamp": clock[0], "objects": [
            {"name": "chair", "position": [x, y], "confidence": confidence}
            for x, y, confidence in positions
        ]}
        inputs["/cam/objects"](SimpleNamespace(data=json.dumps(payload)))

    return card, observation, action["action_id"], calls


def test_auto_yaw_and_pitch_use_same_measured_target(monkeypatch):
    card, obs, _, _ = _start(monkeypatch)
    # Left/up is farther and more confident. Right/down is the selected near chair.
    for _ in range(3):
        obs([(-.7, -.6, .98), (.7, .6, .76)])
        card._depth_bands = {"left": 5.0, "right": 1.0}
        card._depth_ms = card._objects_ms
        base = card.next_command()
    assert base["values"][4] == 0.0 and base["values"][5] < 0
    assert card._last_head_message["values"][4] > 0
    assert card._last_decision.distance_m == 1.0


def test_auto_completion_requires_fresh_frames_and_both_axes(monkeypatch):
    card, obs, _, _ = _start(monkeypatch)
    obs([(0, .6, .9)])
    for _ in range(3):
        card.next_command()
    assert card._state.rotate_hits == 1
    for _ in range(2):
        obs([(0, .6, .9)])
        card.next_command()
    assert card._last_decision.status == P.ALIGNING
    assert card._last_head_message["values"][4] > 0.0
    obs([(0, .02, .9)])
    card.next_command()
    assert card._last_decision.status == P.ARRIVED
    assert card._last_head_message["values"] == [0.0] * 6


@pytest.mark.parametrize("actuator", ["auto", "head"])
def test_head_pitch_progress_survives_idle_window_then_fails_if_stalled(monkeypatch, actuator):
    card, obs, _, _ = _start(monkeypatch, actuator, idle_timeout_s=.6)
    for i in range(20):
        obs([(0, .95 - .02 * i, .9)])
        card.next_command()
    assert card._last_decision.status == P.ALIGNING
    assert card._last_head_message["values"][4] > 0
    for _ in range(8):
        obs([(0, .57, .9)])
        card.next_command()
    assert card._last_decision.status == P.FAILED
    assert "没有改善" in card._last_decision.reason
    assert card._last_head_message["values"] == [0.0] * 6


def test_head_stop_delivery_precedes_one_shot_success(monkeypatch):
    card, obs, action_id, _ = _start(monkeypatch, "head")
    card._publisher = SimpleNamespace(publish=lambda msg: None)
    card._head_publisher = SimpleNamespace(publish=lambda msg: None)
    for _ in range(3):
        obs([(.4, .4, .9)])
        card._tick()

    def reject_stop(_):
        raise RuntimeError("stop publish failed")

    card._head_publisher = SimpleNamespace(publish=reject_stop)
    obs([(0, 0, .9)])
    card._tick()
    assert card._acp_action_id == action_id
    assert not card._state.arrived
    assert card._last_decision.status == "publish_failed"

    sent = []
    card._head_publisher = SimpleNamespace(publish=lambda m: sent.append(json.loads(m.data)))
    card._tick()
    assert sent[-1]["values"] == [0.] * 6
    assert (sent[-1]["format"], sent[-1]["resource"]) == ("control/head_velocity", "head")
    assert card._last_decision.status == P.ARRIVED
    assert not card._acp_action_id


def test_identical_twists_keep_distinct_targets_between_descriptor_echoes(monkeypatch):
    card, obs, _, _ = _start(monkeypatch)
    base, head = [], []
    card._publisher = SimpleNamespace(publish=lambda m: base.append(json.loads(m.data)))
    card._head_publisher = SimpleNamespace(publish=lambda m: head.append(json.loads(m.data)))
    # Both velocity streams can be pure yaw or zero at the same time.
    monkeypatch.setattr(P, "decide_command", lambda **kw: P.Decision(values, P.SEARCHING))
    monkeypatch.setattr(P, "head_command", lambda **kw: P.HeadDecision(values, "scan"))
    for seq in range(1, 52):
        obs([(.4, .4, .9)])
        values = [0.] * 5 + [.25 if seq % 2 else 0.]
        card._tick()
        assert len(base) == len(head) == seq
        for frame, fmt, target, source in (
            (base[-1], "control/velocity", "base", "mcp__actucore__navi"),
            (head[-1], "control/head_velocity", "head", "mcp__actucore__navi_head"),
        ):
            assert (frame["format"], frame["resource"]) == (fmt, target)
            assert frame["seq"] == seq and frame["source"] == source
            assert frame["values"] == values
            assert ("control_interface" in frame) == (seq in (1, 51))


def test_primary_velocity_target_follows_negotiation_across_restarts():
    card = _card()
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    legacy = _head_servo_descriptor()
    del legacy["groups"], legacy["frame"]
    yaw_head = _head_servo_descriptor(max_wy=0.)
    del yaw_head["groups"]
    for descriptor, expected in (
        (_head_servo_descriptor(max_wy=0.), ("control/head_velocity", "head")),
        (dict(yaw_head, groups=[{"name": "linear", "offset": 0, "count": 3},
                                {"name": "angular", "offset": 3, "count": 3, "resource": "head"}]),
         ("control/head_velocity", "head")),
        (_loco_servo_descriptor(max_vx=0.), ("control/velocity", "base")),
        (yaw_head, ("control/head_velocity", "head")),
        (legacy, ("control/head_velocity", "head")),
        ({}, ("control/velocity", "base")),
    ):
        result = card.dispatch("navi", {
            "action": "start", "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
            "control_interface": descriptor,
        })
        assert result["state"] == "running", result
        if descriptor:
            other = "base" if expected[1] == "head" else "head"
            wrong = card.dispatch("navi", {"action": "rotate_to", "target": "chair",
                                            "actuator": other})
            assert wrong["state"] == "error"
        for seq in (1, 2):
            frame = card._command_message([0.] * 6, 1000., 1000000)
            assert (frame["format"], frame["resource"]) == expected
            assert frame["seq"] == seq and frame["source"] == "mcp__actucore__navi"
        card.dispatch("navi", {"action": "stop"})


@pytest.mark.parametrize("descriptor,target", [
    (_loco_servo_descriptor(max_vx=0.), "base"),
    (_head_servo_descriptor(max_wy=0.), "head"),
])
def test_empty_group_resource_leaves_the_primary_frame_in_force(descriptor, target):
    descriptor["groups"][0]["resource"] = ""
    card = _card()
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    result = card.dispatch("navi", {"action": "start", "input_topics": ["/cam/objects"],
                                    "control_interface": descriptor})
    assert result["state"] == "running", result
    for seq in (1, 2):
        frame = card._command_message([0.] * 5 + [.25], 1000., 1000000)
        assert frame["seq"] == seq and frame["resource"] == target
        if seq == 1:
            assert frame["control_interface"]["groups"][0]["resource"] == ""
    card.dispatch("navi", {"action": "stop"})


@pytest.mark.parametrize("target", ["base", "head"])
def test_empty_top_level_resource_follows_the_remaining_declarations(target):
    descriptor = _loco_servo_descriptor() if target == "base" else _head_servo_descriptor()
    descriptor["resource"] = ""
    card = _card()
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    result = card.dispatch("navi", {
        "action": "start", "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interface": descriptor,
    })
    assert result["state"] == "running", result
    for seq in (1, 2):
        frame = card._command_message([0.] * 6, 1000., 1000000)
        assert frame["resource"] == target and frame["seq"] == seq
    card.dispatch("navi", {"action": "stop"})


@pytest.mark.parametrize("stage", ["publish", "bind", "activate", "stop"])
def test_legacy_head_wiring_is_retired_on_stop_or_start_failure(stage):
    card = _card()

    def fail():
        raise RuntimeError(f"failed {stage}")

    card._open_publisher = (fail if stage == "publish" else
                            lambda: setattr(card, "_node", _FakeNode()))
    if stage == "bind":
        card._bind_inputs = lambda *args: ({}, "bad binding")
    if stage == "activate":
        card._activate_node = fail
    args = {"action": "start", "input_topics": ["/cam/objects"],
            "control_interface": _head_servo_descriptor()}
    if stage == "activate":
        with pytest.raises(RuntimeError, match="failed activate"):
            card.dispatch("navi", args)
    else:
        result = card.dispatch("navi", args)
        if stage == "stop":
            assert result["state"] == "running" and card._primary_head
            card.dispatch("navi", {"action": "stop"})
        else:
            assert result["state"] == "error"
    assert not card._primary_head and not card._running
    assert card._node is None and not card._descriptor and not card._head_descriptor
    assert card.get_tools()[0]["inputSchema"]["x-resource"] == ["base"]


@pytest.mark.parametrize("target", ["base", "head"])
def test_legacy_null_group_keeps_the_declared_velocity_target(target):
    descriptor = _head_servo_descriptor() if target == "head" else _loco_servo_descriptor()
    descriptor["groups"] = [
        {"name": "linear", "offset": 0, "count": 3, "resource": None},
        {"name": "angular", "offset": 3, "count": 3, "resource": target},
    ]
    card = _card()
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    result = card.dispatch("navi", {
        "action": "start", "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interface": descriptor,
    })
    assert result["state"] == "running", result
    assert card._command_message([0.] * 6, 1000., 1000000)["resource"] == target
    card.dispatch("navi", {"action": "stop"})


@pytest.mark.parametrize("field,value", [("frame", "base_link"), ("format", "control/velocity")])
def test_null_group_does_not_hide_its_frame_or_format(field, value):
    card = _card()
    card._open_publisher = lambda: pytest.fail("must refuse before opening publishers")
    descriptor = _head_servo_descriptor()
    descriptor["groups"] = [
        {"name": "all", "offset": 0, "count": 6, "resource": None, field: value},
    ]
    result = card.dispatch("navi", {"action": "start", "control_interfaces": {"2": descriptor}})
    assert result["state"] == "error" and f"groups[0].{field}" in result["message"]


@pytest.mark.parametrize("empty", ["", None])
def test_empty_group_does_not_hide_a_nonempty_conflicting_target(empty):
    card = _card()
    card._open_publisher = lambda: pytest.fail("must refuse before opening publishers")
    descriptor = _head_servo_descriptor()
    descriptor["groups"] = [
        {"name": "linear", "offset": 0, "count": 3, "resource": empty},
        {"name": "angular", "offset": 3, "count": 3, "resource": "base"},
    ]
    result = card.dispatch("navi", {"action": "start", "control_interfaces": {"2": descriptor}})
    assert result["state"] == "error"
    assert all(s in result["message"] for s in ("head_cmd", "groups[1].resource", "base", "head_link"))
    assert "groups[0].resource" not in result["message"]


def test_explicit_resource_conflicts_are_rejected_before_opening_publishers():
    card = _card()
    card._open_publisher = lambda: pytest.fail("must refuse before opening publishers")
    for port, descriptor in (
        ("2", _loco_servo_descriptor(max_vx=0.)),
        ("0", dict(_head_servo_descriptor(), resource="base")),
        ("0", dict(_loco_servo_descriptor(), groups=[{"resource": "head"}])),
        ("0", dict(_loco_servo_descriptor(), groups=[{"resource": "arm"}])),
        ("0", dict(_loco_servo_descriptor(), resource="", frame="head_link")),
        ("0", dict(_loco_servo_descriptor(), resource=None)),
        ("0", dict(_loco_servo_descriptor(), frame="head_links")),
        ("2", dict(_head_servo_descriptor(), frame_id="/head_link")),
        ("2", dict(_head_servo_descriptor(), frame=None)),
        *(("0", dict(_loco_servo_descriptor(), groups=[{"resource": value}]))
          for value in (None, False, 0, [], {}, " ")),
    ):
        result = card.dispatch("navi", {
            "action": "start", "control_interfaces": {port: descriptor},
            "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        })
        assert result["state"] == "error"


@pytest.mark.parametrize("port,descriptor", [
    ("0", dict(_loco_servo_descriptor(max_vx=0.), format="control/head_velocity")),
    ("2", dict(_head_servo_descriptor(), format="control/velocity")),
    ("2", dict(_head_servo_descriptor(), groups=[], format="control/velocity")),
    ("0", dict(_loco_servo_descriptor(), groups=[{"format": "control/head_velocity"}])),
    ("0", dict(_head_servo_descriptor(), groups=[{"resource": "head",
                                                   "format": "control/velocity"}])),
    ("0", dict(_loco_servo_descriptor(), format="control/unknown")),
    ("2", dict(_head_servo_descriptor(), format=None)),
    ("0", dict(_loco_servo_descriptor(), format=[])),
])
def test_unknown_or_conflicting_velocity_format_refused_before_publishing(port, descriptor):
    card = _card()
    card._open_publisher = lambda: pytest.fail("must refuse before opening publishers")
    result = card.dispatch("navi", {
        "action": "start", "control_interfaces": {port: descriptor},
        "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
    })
    assert result["state"] == "error"


@pytest.mark.parametrize("port,frame,fields", [
    ("0", "head_link", {"format": "control/velocity"}),
    ("0", "head_link", {"groups": [{"format": "control/velocity"}]}),
    ("0", "head_link", {"resource": "base"}),
    ("0", "base_link", {"format": "control/head_velocity"}),
    ("0", "base_link", {"groups": [{"resource": "head"}]}),
    ("2", "base_link", {}),
    ("2", "base_link", {"resource": "head"}),
    ("0", "base_link", {"groups": [{"frame": "head_link"}]}),
    ("0", "head_link", {"frame_id": "base_link"}),
])
def test_yaw_only_frame_must_agree_with_target_before_publishing(port, frame, fields):
    descriptor = _head_servo_descriptor(max_wy=0.)
    del descriptor["groups"]
    descriptor.update(frame=frame, **fields)
    card = _card()
    card._open_publisher = lambda: pytest.fail("must refuse before opening publishers")
    result = card.dispatch("navi", {
        "action": "start", "control_interfaces": {port: descriptor},
        "input_topics": ["/cam/objects"],
    })
    assert result["state"] == "error"


@pytest.mark.parametrize("fmt,resource", [
    ("control/head_velocity", "head"),
    ("control/velocity", "base"),
])
def test_format_only_yaw_control_keeps_target_between_echoes(fmt, resource):
    descriptor = _head_servo_descriptor(max_wy=0.)
    del descriptor["groups"], descriptor["frame"]
    descriptor["format"] = fmt
    card = _card()
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    result = card.dispatch("navi", {
        "action": "start", "input_topics": ["/cam/objects"],
        "control_interface": descriptor,
    })
    assert result["state"] == "running", result
    # Agent Core feeds info().topic_out back into the graph's tool definition.
    info = card.dispatch("navi", {"action": "info"})
    tool = card.get_tools()[0]
    assert info["topic_out"][0]["format"] == tool["topic_out"][0]["format"] == fmt
    assert info["primary_resource"] == resource
    assert info["resources"] == tool["inputSchema"]["x-resource"] == [resource]
    for seq in (1, 2):
        frame = card._command_message([0.] * 5 + [.25], 1000., 1000000)
        assert (frame["format"], frame["resource"]) == (fmt, resource)
        assert frame.get("control_interface") == (descriptor if seq == 1 else None)
    card.dispatch("navi", {"action": "stop"})
    assert card.get_tools()[0]["topic_out"][0]["format"] == "control/velocity"
    assert card.dispatch("navi", {"action": "info"})["topic_out"][0]["format"] == "control/velocity"


@pytest.mark.parametrize("ports,resources", [
    ({"2": _head_servo_descriptor()}, ["head"]),
    ({"0": _loco_servo_descriptor(), "2": _head_servo_descriptor()}, ["base", "head"]),
])
def test_runtime_resources_match_wired_actuators(ports, resources):
    card = _card()
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    assert card.get_tools()[0]["inputSchema"]["x-resource"] == ["base"]
    result = card.dispatch("navi", {
        "action": "start", "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interfaces": ports,
    })
    assert result["state"] == "running", result
    for state in ("running", "paused"):
        info = card.dispatch("navi", {"action": "info"})
        assert info["state"] == state
        tool = card.get_tools()[0]
        assert info["resources"] == tool["inputSchema"]["x-resource"] == resources
        # When only port 2 is wired, port 0 still advertises its unused base outlet.
        assert info["primary_resource"] == "base"
        assert info["topic_out"][0]["format"] == tool["topic_out"][0]["format"] == "control/velocity"
        assert info["topic_out"][2]["format"] == "control/head_velocity"
        if state == "running":
            card.dispatch("navi", {"action": "pause"})
    card.dispatch("navi", {"action": "stop"})
    assert card.get_tools()[0]["inputSchema"]["x-resource"] == ["base"]


def test_negotiation_reports_both_ports_and_all_conflicting_values_before_open():
    card = _card()
    card._open_publisher = lambda: pytest.fail("must refuse before opening publishers")
    base = dict(_loco_servo_descriptor(), dof=7, format="control/head_velocity")
    head = dict(_head_servo_descriptor(), format="control/velocity",
                groups=[{"resource": "arm"}, {"resource": "base"}])
    result = card.dispatch("navi", {"action": "start",
                                     "control_interfaces": {"0": base, "2": head}})
    assert result["state"] == "error"
    for detail in ("cmd（port 0）", "head_cmd（port 2）", "7 维", "base_link", "head_link",
                   "groups[0].resource", "groups[1].resource", "arm", "base",
                   "control/head_velocity", "control/velocity"):
        assert detail in result["message"], result


def test_navi_never_treats_a_mixed_mode_vector_as_one_twist():
    card = _card()
    card._open_publisher = lambda: pytest.fail("must refuse before opening publishers")
    descriptor = _head_servo_descriptor()
    descriptor["groups"][0]["mode"] = "joint_position"
    result = card.dispatch("navi", {"action": "start",
                                     "control_interfaces": {"2": descriptor}})
    assert result["state"] == "error"
    assert all(s in result["message"] for s in
               ("head_cmd（port 2）", "groups[0].mode", "joint_position", "twist"))


@pytest.mark.parametrize("descriptor,actuator,allowed", [
    (_head_servo_descriptor(max_wy=0.), "head", False),
    (_head_servo_descriptor(max_wy=0.), "base", False),
    (_head_servo_descriptor(), "head", True),
    (_loco_servo_descriptor(max_vx=0.), "base", True),
])
def test_target_labels_do_not_grant_new_rotate_permissions(descriptor, actuator, allowed):
    card = _card()
    card._post_acp = lambda *args: None
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    assert card.dispatch("navi", {"action": "start", "input_topics": ["/cam/objects"],
                                  "control_interface": descriptor})["state"] == "running"
    result = card.dispatch("navi", {"action": "rotate_to", "target": "chair",
                                    "actuator": actuator, "continuous": False})
    if allowed:
        assert result["action_id"] and result["actuator"] == actuator
    else:
        assert result["state"] == "error" and not card._acp_action_id
        assert not card._state.target
    card.dispatch("navi", {"action": "stop"})


@pytest.mark.parametrize("limits,field", [
    ("invalid", "limits"),
    ({"upper": "invalid"}, "limits.upper"),
    ({"lower": {"vx": 0}}, "limits.lower"),
    ({"upper": [0, 0]}, "limits.upper"),
    ({"lower": [None, 0, 0, 0, 0, 0]}, "limits.lower[0]"),
    ({"upper": [0, False, 0, 0, 0, 0]}, "limits.upper[1]"),
    ({"lower": [0, 0, 0, 0, "0", 0]}, "limits.lower[4]"),
    ({"upper": [0, 0, 0, 0, float("nan"), 0]}, "limits.upper[4]"),
    ({"lower": [0, 0, 0, 0, 0, float("-inf")]}, "limits.lower[5]"),
    ({"upper": [0, 0, 0, 0, 0, 10**400]}, "limits.upper[5]"),
    ({"lower": [0, 0, 0, 0, 1, 0], "upper": [0] * 6}, "limits.lower[4]"),
    ({"min_magnitude": 1}, "limits.min_magnitude"),
    ({"min_magnitude_moving": [0, 0, 0, 0, 0, {}]}, "limits.min_magnitude_moving[5]"),
])
def test_bad_primary_head_limits_refuse_before_open(limits, field):
    card = _card()
    card._open_publisher = lambda: pytest.fail("invalid limits must not open a publisher")
    descriptor = dict(_head_servo_descriptor(), limits=limits)
    result = card.dispatch("navi", {"action": "start", "control_interface": descriptor})
    assert result["state"] == "error"
    assert "cmd（port 0）" in result["message"] and field in result["message"]
    assert not card._starting and not card._running and not card._descriptor


def test_invalid_limits_report_both_ports_and_allow_corrected_restart():
    card = _card()
    card._open_publisher = lambda: pytest.fail("invalid limits must not open a publisher")
    base, head = _loco_servo_descriptor(), _head_servo_descriptor()
    args = {"action": "start", "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
            "control_interfaces": {"0": base, "2": head}}
    # The first vx limit already shows translation. Still validate the other axes.
    base["limits"]["lower"][1] = {}
    head["limits"]["upper"] = 0.
    result = card.dispatch("navi", args)
    assert result["state"] == "error"
    for detail in ("cmd（port 0）", "limits.lower[1]", "head_cmd（port 2）", "limits.upper"):
        assert detail in result["message"], result
    assert not card._starting and not card._running and not card._head_descriptor
    assert card._published == card._head_published == 0
    base["limits"]["lower"][1] = 0.
    head["limits"]["upper"] = tuple(_head_servo_descriptor()["limits"]["upper"])
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    assert card.dispatch("navi", args)["state"] == "running"
    assert card._config.head_wy_max == .6 and card._config.vx_max == .3
    card.dispatch("navi", {"action": "stop"})


@pytest.mark.parametrize("limits", [None, {}])
def test_primary_head_cannot_navigate_even_without_declared_limits(limits):
    card = _card()
    card._post_acp = lambda *args: None
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    for descriptor in (_head_servo_descriptor(), _loco_servo_descriptor()):
        if limits is None:
            del descriptor["limits"]
        else:
            descriptor["limits"] = limits
        started = card.dispatch("navi", {
            "action": "start", "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
            "control_interface": descriptor,
        })
        assert started["state"] == "running", started
        result = card.dispatch("navi", {"action": "navigate_to", "target": "chair"})
        if descriptor["frame"] == "head_link":
            assert result["state"] == "error" and "rotate_to" in result["message"]
            assert not card._acp_action_id and not card._state.target
            assert card._published == card._head_published == 0
        else:
            assert result["action_id"] and card._state.target == "chair"
        card.dispatch("navi", {"action": "stop"})


def test_stationary_odometry_cannot_complete_a_chassis_search():
    cfg = P.Config(search_sweep_rad=.2, search_timeout_s=1.)
    state = P.State(target="chair", mode="rotate", rotate_search=True, rotate_continuous=False)
    for i in range(12):
        decision = P.step(detections={"timestamp": i, "objects": []}, depth=None,
                          odom={"wz": 0.0}, config=cfg, state=state, dt=.1)
    assert state.searched_rad == 0.
    assert decision.status == P.FAILED and "未完成一圈" in decision.reason
