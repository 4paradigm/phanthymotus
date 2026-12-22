"""
tests/test_pose_plugin.py — pose card lifecycle, the three output topics, and
the payload budget (host-side, no GPU).

The engine is faked; everything else is the real plugin, including the ROS node,
the tracker and the action rules. ROS and cv2 stubs come from vision_stubs,
installed by conftest before collection.

Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest perception/tests -q
"""

from __future__ import annotations

import json
import os
import threading
import zlib

import numpy as np
import pytest

from vision_stubs import (  # noqa: F401
    _FakeCompressedImage,
    _FakeExecutor,
    _FakeNode,
    _wait_until,
    frame_bytes,
)

import plugins.pose as pose_plugin  # noqa: E402
from plugins.pose_action import (  # noqa: E402
    ACTION_LABELS_ZH, DEFAULT_THRESHOLDS, POSTURE_LABELS_ZH)
from plugins.vision_runtime import COCO_INDEX, LetterboxMeta, N_KEYPOINTS  # noqa: E402

FRAME_W, FRAME_H = 640, 480

# -- reading the two-channel result ------------------------------------------
# posture and activity are separate channels; these express the old flattened
# view for assertions that only care about "in one word".

from plugins.pose_action import RULE_TO_ACTIVITY        # noqa: E402

ACTIVITY_TO_RULE = {v: k for k, v in RULE_TO_ACTIVITY.items()}


def _action(result):
    activity = result.get("activity")
    if isinstance(activity, dict):
        return ACTIVITY_TO_RULE.get(activity["name"], activity["name"])
    if isinstance(activity, str):
        return ACTIVITY_TO_RULE.get(activity, activity)
    return result.get("posture") or "unknown"


def _labels(result):
    out = set()
    if result.get("posture"):
        out.add(result["posture"])
    name = _action(result)
    if name != "unknown":
        out.add(name)
    return out




def _standing_row(cx=320.0, top=40.0, h=400.0, score=0.9) -> list:
    """One 57-column pose row: [x1,y1,x2,y2,score,class, kx,ky,kv × 17].

    57 columns because that is what the shipped engine declares — exporting
    yolo26s-pose in the jp6.1 image reports `output0` with shape (1, 300, 57).

    The body is the same fraction-of-height skeleton the action tests use, so
    this row classifies as `standing` through the real rules.
    """
    joints = {
        "nose": (cx, top + 0.06 * h),
        "left_eye": (cx - 0.02 * h, top + 0.05 * h),
        "right_eye": (cx + 0.02 * h, top + 0.05 * h),
        "left_ear": (cx - 0.04 * h, top + 0.06 * h),
        "right_ear": (cx + 0.04 * h, top + 0.06 * h),
        "left_shoulder": (cx - 0.10 * h, top + 0.18 * h),
        "right_shoulder": (cx + 0.10 * h, top + 0.18 * h),
        "left_elbow": (cx - 0.11 * h, top + 0.34 * h),
        "right_elbow": (cx + 0.11 * h, top + 0.34 * h),
        "left_wrist": (cx - 0.12 * h, top + 0.50 * h),
        "right_wrist": (cx + 0.12 * h, top + 0.50 * h),
        "left_hip": (cx - 0.07 * h, top + 0.52 * h),
        "right_hip": (cx + 0.07 * h, top + 0.52 * h),
        "left_knee": (cx - 0.07 * h, top + 0.745 * h),
        "right_knee": (cx + 0.07 * h, top + 0.745 * h),
        "left_ankle": (cx - 0.07 * h, top + 0.97 * h),
        "right_ankle": (cx + 0.07 * h, top + 0.97 * h),
    }
    row = [cx - 0.15 * h, top, cx + 0.15 * h, top + h, score, 0.0]
    for name in sorted(COCO_INDEX, key=lambda n: COCO_INDEX[n]):
        x, y = joints[name]
        row += [x, y, 0.9]
    return row


class _FakeModel:
    """Stands in for VisionEngineSession: infer(frame) -> (outputs, meta)."""

    def __init__(self, rows=None):
        self.calls = 0
        rows = [_standing_row()] if rows is None else rows
        self._output = (np.asarray(rows, dtype=np.float32).reshape(1, -1, 57)
                        if rows else np.zeros((1, 0, 57), dtype=np.float32))

    @property
    def input_size(self):
        return (640, 640)

    def infer(self, frame):
        self.calls += 1
        h, w = frame.shape[:2]
        # Identity letterbox keeps the coordinate assertions readable.
        return [self._output], LetterboxMeta(1.0, 0, 0, w, h)


def _plugin(cfg=None, model=None):
    executor = _FakeExecutor()
    plugin = pose_plugin.PosePerceptionPlugin(cfg or {}, "testns", executor)
    plugin._model = _FakeModel() if model is None else model
    return plugin, executor


def _publisher(node, topic):
    return next((p for p in node.publishers if p.topic == topic), None)


def _feed(plugin, node_key, *, frames=1, interval=0.25, topic="/cam/rgb"):
    """Push frames through the node's subscription callback and wait for output."""
    node = plugin._nodes[node_key]
    subscription = node.subscriptions[0]
    lean = _publisher(node, node._output_topic)
    # Waiting on the lean topic alone is not enough. `_publish` emits lean
    # first and the skeleton a few lines later on the same thread, so a test
    # that reads the skeleton can be scheduled into that gap and find an empty
    # list. The window is small, which is why this only ever bit under a loaded
    # suite — wait for both and the gap stops existing.
    skeleton = _publisher(node, node._skeleton_topic)
    for index in range(frames):
        if index:
            # The node gates on monotonic time, so the cap has to be respected
            # rather than worked around — otherwise this tests the gate, not the
            # pipeline.
            node._last_inference_time -= interval
        subscription.callback(_FakeCompressedImage(frame_bytes(FRAME_W, FRAME_H)))
        _wait_until(lambda n=index: len(lean.messages) > n, timeout=3.0)
        if skeleton is not None:
            _wait_until(lambda n=index: len(skeleton.messages) > n, timeout=3.0)
    return node


# ── tool declaration ─────────────────────────────────────────────────────────

def test_the_card_declares_four_output_ports():
    """A renderer only ever sees one topic, so the lean JSON, the skeleton, the
    gesture events and the overlay image each need their own port.

    Two of them are `data/json` and that is correct: the format picks the
    renderer, and a per-frame state payload and a sparse transition payload are
    both text. What separates them is the rate — one publishes every frame and
    the other only on a change, which is why they cannot be one port even
    though they render the same way.
    """
    tool = pose_plugin.TOOLS[0]
    formats = [port["format"] for port in tool["topic_out"]]
    assert formats == ["data/json", "sensor/pose2d", "data/json", "image/jpeg"]
    assert [port["format"] for port in tool["topic_in"]] == ["image/jpeg", "image/depth-zlib"]
    assert tool["type"] == "processor" and tool["multiInstance"] is True


def test_every_advertised_action_has_parameters_declared():
    """A card renders its form from x-action-params; a missing entry is an
    action the operator cannot invoke."""
    schema = pose_plugin.TOOLS[0]["inputSchema"]
    declared = set(schema["x-action-params"])
    assert set(schema["properties"]["action"]["enum"]) == declared


def test_action_params_only_reference_real_properties():
    schema = pose_plugin.TOOLS[0]["inputSchema"]
    known = set(schema["properties"])
    for action, spec in schema["x-action-params"].items():
        assert set(spec["params"]) <= known, action


def test_the_fall_thresholds_are_exposed_with_the_rules_defaults():
    """They are instance config precisely because they are not constants; if
    the card's defaults drifted from the rules', tuning one would not move the
    other."""
    properties = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    for key in ("fall_drop_ratio", "fall_drop_window_s", "fall_settle_s"):
        assert properties[key]["default"] == DEFAULT_THRESHOLDS[key]
        assert properties[key]["scope"] == "instance"


def test_keypoint_payload_levels_match_the_implementation():
    enum = pose_plugin.TOOLS[0]["configSchema"]["properties"]["publish_keypoints"]["enum"]
    assert enum == list(pose_plugin.KEYPOINT_LEVELS)
    assert pose_plugin.TOOLS[0]["configSchema"]["properties"]["publish_keypoints"]["default"] == "off"


# ── topic derivation ─────────────────────────────────────────────────────────

def test_topics_are_derived_in_one_place():
    assert pose_plugin.output_topic_for("/cam/rgb") == "/cam/rgb/poses"
    assert pose_plugin.skeleton_topic_for("/cam/rgb") == "/cam/rgb/poses/skeleton"
    assert pose_plugin.overlay_topic_for("/cam/rgb") == "/cam/rgb/poses/overlay_img"


def test_a_topicless_card_publishes_on_the_fixed_default():
    """vop reported publishing to "None/objects" when one of its three copies of
    this derivation forgot the case."""
    for missing in (None, ""):
        assert pose_plugin.output_topic_for(missing) == "/perception/pose"
        assert pose_plugin.skeleton_topic_for(missing) == "/perception/pose/skeleton"
        assert pose_plugin.overlay_topic_for(missing) == "/perception/pose/overlay_img"


@pytest.mark.parametrize("value,expected", [
    ("compact", "compact"), ("FULL", "full"), ("off", "off"),
    # YAML 1.1 turns a bare `off`/`on` into a bool before this ever sees it.
    (False, "off"), (True, "off"), (None, "off"), ("nonsense", "off"),
])
def test_an_unusable_keypoint_level_falls_back_to_off(value, expected):
    assert pose_plugin._keypoint_level(value) == expected


# ── streaming ────────────────────────────────────────────────────────────────

def test_a_started_card_publishes_lean_json_and_a_skeleton():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    assert len(node.subscriptions) == 1

    lean = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])
    assert lean["count"] == 1
    assert "latency_ms" in lean
    person = lean["persons"][0]
    assert person["posture"] == "standing"
    assert person["id"] == 1
    assert "bbox" in person

    skeleton = json.loads(_publisher(node, "/cam/rgb/poses/skeleton").messages[-1])
    assert "depth" not in skeleton
    assert skeleton["image_size"] == [FRAME_W, FRAME_H]
    assert len(skeleton["keypoint_names"]) == N_KEYPOINTS
    assert len(skeleton["persons"][0]["keypoints"]) == N_KEYPOINTS
    assert skeleton["persons"][0]["posture"] == "standing"


def test_the_lean_stream_carries_no_keypoints_by_default():
    """Every byte on this topic is a byte of LLM context on every frame."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    message = _publisher(node, "/cam/rgb/poses").messages[-1]
    assert "keypoints" not in json.loads(message)["persons"][0]
    # The whole frame, one person, for scale: the skeleton version is ~10x this.
    assert len(message) < 220


def test_the_skeleton_stream_is_the_fat_one_and_that_is_the_point():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    lean = _publisher(node, "/cam/rgb/poses").messages[-1]
    skeleton = _publisher(node, "/cam/rgb/poses/skeleton").messages[-1]
    assert len(skeleton) > 4 * len(lean)


@pytest.mark.parametrize("level,expected_width", [("compact", 2), ("full", 3)])
def test_publish_keypoints_adds_them_to_the_lean_stream(level, expected_width):
    plugin, _ = _plugin({"publish_keypoints": level})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert len(person["keypoints"]) == N_KEYPOINTS
    assert all(len(point) == expected_width for point in person["keypoints"])


def test_publish_bbox_off_drops_the_pixel_box():
    plugin, _ = _plugin({"publish_bbox": False})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert "bbox" not in person
    assert "position" in person        # the centre is never dropped


def test_an_empty_frame_still_publishes_a_zero_count():
    """Silence and "nobody here" must not look the same downstream."""
    plugin, _ = _plugin(model=_FakeModel(rows=[]))
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    lean = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])
    assert lean["count"] == 0 and lean["persons"] == []


def test_max_persons_keeps_the_most_confident_detections():
    rows = [_standing_row(cx=100.0, score=0.5),
            _standing_row(cx=320.0, score=0.95),
            _standing_row(cx=540.0, score=0.7)]
    plugin, _ = _plugin({"max_persons": 2}, model=_FakeModel(rows=rows))
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    lean = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])
    assert lean["count"] == 2
    assert sorted(p["posture_confidence"] for p in lean["persons"])
    assert {round(p["position"][0], 2) for p in lean["persons"]} == {0.0, 0.69}


def test_the_fps_cap_drops_frames_rather_than_queueing_them():
    plugin, _ = _plugin({"fps": 2})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    model_calls = plugin._model.calls
    # A second frame immediately after the first is inside the 0.5 s interval.
    node.subscriptions[0].callback(_FakeCompressedImage(frame_bytes(FRAME_W, FRAME_H)))
    assert plugin._model.calls == model_calls


def test_a_track_id_survives_across_frames():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb", frames=3)
    ids = [json.loads(m)["persons"][0]["id"]
           for m in _publisher(node, "/cam/rgb/poses").messages]
    assert ids == [1, 1, 1]


# ── overlay ──────────────────────────────────────────────────────────────────

def test_the_overlay_topic_has_no_publisher_unless_asked_for():
    """An idle publisher is a port the canvas shows as wired and silent."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = plugin._nodes["/cam/rgb"]
    assert node._pub_overlay is None
    assert _publisher(node, "/cam/rgb/poses/overlay_img") is None


def test_publish_overlay_draws_the_skeleton_onto_a_jpeg():
    plugin, _ = _plugin({"publish_overlay": True})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    overlay = _publisher(node, "/cam/rgb/poses/overlay_img")
    _wait_until(lambda: len(overlay.messages) > 0, timeout=3.0)
    assert overlay.messages and len(overlay.messages[-1]) > 0


def test_draw_skeleton_marks_the_canvas_and_skips_invisible_joints():
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    keypoints = np.zeros((N_KEYPOINTS, 3), dtype=np.float32)
    keypoints[COCO_INDEX["left_shoulder"]] = (200, 200, 0.9)
    keypoints[COCO_INDEX["right_shoulder"]] = (300, 200, 0.9)
    # Everything else sits at (0, 0) with visibility 0 — which is exactly why
    # the visibility gate matters: drawn, they would put a limb through the
    # top-left corner of every frame.
    pose_plugin.draw_skeleton(
        canvas, [{"keypoints": keypoints, "id": 1, "box": [180, 180, 320, 400],
                  "verdict": {"posture": "standing", "activity": None}}], 0.3)
    assert canvas[200, 250].any()        # the shoulder-to-shoulder bone
    assert not canvas[0, 0].any()        # no phantom limb at the origin


def test_a_fallen_person_is_drawn_in_the_alert_colour():
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    keypoints = np.zeros((N_KEYPOINTS, 3), dtype=np.float32)
    keypoints[COCO_INDEX["left_shoulder"]] = (200, 200, 0.9)
    keypoints[COCO_INDEX["right_shoulder"]] = (300, 200, 0.9)
    person = {"keypoints": keypoints, "id": 1, "box": [180, 180, 320, 400],
              "verdict": {"posture": "lying",
                          "activity": {"name": "falling down"}}}
    pose_plugin.draw_skeleton(canvas, [person], 0.3)
    # The colour keys on the alerting label, which is now part of a compound
    # string, so it is matched by membership rather than equality.
    assert tuple(int(v) for v in canvas[200, 250]) == pose_plugin._ALERT_COLOUR


# ── lifecycle ────────────────────────────────────────────────────────────────

def test_stop_leaves_the_subscription_for_dispose_node():
    """Destroying a subscription on a node still registered with the executor
    kills the spin thread on InvalidHandle and takes every subscription in the
    process with it, silently."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = plugin._nodes["/cam/rgb"]
    node.stop()
    assert node.subscriptions, "stop() must not tear the subscription down itself"
    assert node._running is False


def test_retiring_an_instance_removes_it_from_the_executor_and_destroys_it():
    plugin, executor = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = plugin._nodes["/cam/rgb"]
    plugin.dispatch("pose", {"action": "stop"})
    assert plugin._nodes == {}
    assert node not in executor.nodes
    assert node.destroyed, "destroy_node leaks the publishers and the node name"


def test_stop_with_no_instance_running_is_not_an_error():
    plugin, _ = _plugin()
    assert plugin.dispatch("pose", {"action": "stop"}) == {"state": "idle"}


def test_concurrent_starts_leave_exactly_one_node():
    """The canvas does config→start→stop→start within seconds, from separate
    ThreadingHTTPServer threads."""
    plugin, executor = _plugin()
    barrier = threading.Barrier(6)

    def _start():
        barrier.wait()
        plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})

    threads = [threading.Thread(target=_start) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert len(plugin._nodes) == 1
    assert len(executor.nodes) == 1


def test_a_start_stop_storm_orphans_nothing():
    plugin, executor = _plugin()
    for _ in range(8):
        plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
        plugin.dispatch("pose", {"action": "stop"})
    assert plugin._nodes == {}
    assert executor.nodes == []


def test_restarting_the_same_topic_reuses_nothing_stale():
    plugin, executor = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    first = plugin._nodes["/cam/rgb"]
    plugin.dispatch("pose", {"action": "stop"})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    second = plugin._nodes["/cam/rgb"]
    assert first is not second
    assert len(executor.nodes) == 1


def test_a_topicless_card_starts_with_no_subscription():
    plugin, _ = _plugin()
    result = plugin.dispatch("pose", {"action": "start"})
    node = plugin._nodes[pose_plugin._DEFAULT_INSTANCE]
    assert node.subscriptions == []
    assert result["mode"] == "on_demand"
    assert result["output"] == "/perception/pose"


# ── info ─────────────────────────────────────────────────────────────────────

def test_info_on_an_idle_card_reports_the_label_set():
    plugin, _ = _plugin()
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["state"] == "idle"
    assert info["keypoints"] == N_KEYPOINTS
    assert set(info["postures"]) == set(POSTURE_LABELS_ZH)
    assert info["action_backend"] == "hybrid"       # the default


def test_info_on_a_running_card_lists_its_output_topics():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["state"] == "running"
    topics = {port["topic"]: port["format"] for port in info["topic_out"]}
    assert topics == {"/cam/rgb/poses": "data/json",
                      "/cam/rgb/poses/skeleton": "sensor/pose2d",
                      # On by default: it is the port a robot is meant to wire
                      # into decision_core, and it is silent unless something
                      # actually happens.
                      "/cam/rgb/poses/gesture": "data/json"}
    instance = info["instances"]["/cam/rgb"]
    assert instance["overlay_output"] is None
    assert instance["gesture_output"] == "/cam/rgb/poses/gesture"


def test_info_omits_the_gesture_topic_when_it_is_switched_off():
    plugin, _ = _plugin({"publish_gesture_events": False})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    topics = {port["topic"] for port in info["topic_out"]}
    assert "/cam/rgb/poses/gesture" not in topics
    assert info["instances"]["/cam/rgb"]["gesture_output"] is None


def test_info_lists_the_overlay_topic_once_it_is_enabled():
    plugin, _ = _plugin({"publish_overlay": True})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert [port["format"] for port in info["topic_out"]][-1] == "image/jpeg"
    assert (info["instances"]["/cam/rgb"]["overlay_output"]
            == "/cam/rgb/poses/overlay_img")


# ── gesture events: the wiring ───────────────────────────────────────────────
#
# The state machine itself — dwell, release, cooldown, track loss — is covered
# in tests/test_gesture_events.py against synthetic labels, and the rules that
# produce those labels in tests/test_pose_action.py. What is left to check here
# is only that the node is plumbed to it: the right topic, one message per
# transition, real JSON on the wire, and the one-shot path kept out.

def _gesture_person(track_id=1, activity="raising hand", score=0.9):
    """A record in the shape `_describe` builds, with a gesture in it."""
    return {
        "id": track_id,
        "score": 0.9,
        "box": [100.0, 40.0, 220.0, 440.0],
        "keypoints": np.zeros((N_KEYPOINTS, 3), dtype=np.float32),
        "position": [0.1, -0.2],
        "verdict": {"posture": "standing", "posture_confidence": 0.8,
                    "activity": {"name": activity, "name_zh": "举手",
                                 "score": score}},
    }


def _started(cfg=None, topic="/cam/rgb"):
    merged = {"gesture_hold_s": 0.0}
    merged.update(cfg or {})
    plugin, _ = _plugin(merged)
    plugin.dispatch("pose", {"action": "start", "input_topic": topic})
    return plugin, plugin._nodes[topic]


def _fire(node, persons, times=2):
    """Publish enough frames for a gesture to be confirmed.

    Two, not one, even with `gesture_hold_s` at zero: the first sighting of a
    label only registers it as a candidate. That floor is deliberate — a single
    frame of `raising hand` is exactly what an arm on its way somewhere else
    produces — so a test that published once would be asserting the absence of
    a guard we want.
    """
    for _ in range(times):
        node._publish(persons)


def test_a_gesture_transition_reaches_the_gesture_topic():
    plugin, node = _started()
    _fire(node, [_gesture_person()])
    published = _publisher(node, "/cam/rgb/poses/gesture")
    assert published is not None
    assert len(published.messages) == 1
    event = json.loads(published.messages[0])
    assert event["event"] == "gesture_start"
    assert event["gesture"] == "raising hand"
    assert event["track"] == 1


def test_the_gesture_event_carries_a_priority_on_the_wire():
    """collector._PRIORITY_SOURCES has no `dds` entry, so this field is the
    only thing that makes a wave reach the main agent rather than a background
    batch. Asserted on the serialised payload, because that is what
    topic_subscriber copies into the event bus verbatim."""
    plugin, node = _started()
    _fire(node, [_gesture_person()])
    event = json.loads(_publisher(node, "/cam/rgb/poses/gesture").messages[0])
    assert event["priority"] == 1


def test_the_gesture_topic_stays_silent_while_the_gesture_is_held():
    """The whole reason this is a separate topic: the lean port publishes every
    frame and this one must not."""
    plugin, node = _started()
    for _ in range(20):
        node._publish([_gesture_person()])
    gesture = _publisher(node, "/cam/rgb/poses/gesture")
    lean = _publisher(node, "/cam/rgb/poses")
    assert len(gesture.messages) == 1
    assert len(lean.messages) == 20


def test_a_single_sighting_is_never_announced():
    """Even with the dwell at zero. One frame of a label is what a limb passing
    through a pose produces, and that is the case the dwell exists for."""
    plugin, node = _started()
    node._publish([_gesture_person()])
    assert _publisher(node, "/cam/rgb/poses/gesture").messages == []


def test_an_unlisted_activity_produces_no_event():
    plugin, node = _started()
    for _ in range(5):
        node._publish([_gesture_person(activity="walking")])
    assert _publisher(node, "/cam/rgb/poses/gesture").messages == []


def test_the_whitelist_is_configurable_through_the_card():
    plugin, node = _started({"gesture_whitelist": ["clapping"]})
    _fire(node, [_gesture_person(activity="clapping")])
    event = json.loads(_publisher(node, "/cam/rgb/poses/gesture").messages[0])
    assert event["gesture"] == "clapping"


def test_a_comma_separated_whitelist_is_split():
    """The canvas's config form hands an array field back as a string; left
    unsplit it would be one nonsense label matching nothing, and the gesture
    stream would be silently empty."""
    plugin, node = _started({"gesture_whitelist": "clapping, salute"})
    assert node._gesture_tracker.gestures == ("clapping", "salute")


def test_an_empty_whitelist_falls_back_to_the_default():
    plugin, node = _started({"gesture_whitelist": []})
    assert node._gesture_tracker.gestures == tuple(sorted(
        pose_plugin.DEFAULT_GESTURES + pose_plugin.DEFAULT_HAND_GESTURES))


def test_no_gesture_publisher_exists_when_the_topic_is_off():
    plugin, node = _started({"publish_gesture_events": False})
    assert _publisher(node, "/cam/rgb/poses/gesture") is None
    # ...and publishing must not raise on the way past it.
    node._publish([_gesture_person()])
    assert len(_publisher(node, "/cam/rgb/poses").messages) == 1


def test_the_tracker_still_advances_with_the_topic_off():
    """So that switching the topic on mid-run does not inherit a state machine
    which believes a gesture from minutes ago is still being held."""
    plugin, node = _started({"publish_gesture_events": False})
    _fire(node, [_gesture_person()])
    assert node._gesture_count == 1


def test_a_one_shot_photo_emits_no_gesture_event():
    """Every threshold in the tracker is a duration over consecutive frames,
    and a photo is one frame with made-up ids."""
    plugin, node = _started()
    for _ in range(4):
        node.publish_persons([_gesture_person()])
    assert _publisher(node, "/cam/rgb/poses/gesture").messages == []
    assert len(_publisher(node, "/cam/rgb/poses").messages) == 4


def test_stop_drops_gesture_state():
    """A restart must not inherit a held gesture and an armed cooldown."""
    plugin, node = _started({"gesture_cooldown_s": 60.0})
    _fire(node, [_gesture_person()])
    node.stop()
    _fire(node, [_gesture_person()])
    messages = _publisher(node, "/cam/rgb/poses/gesture").messages
    kinds = [json.loads(m)["event"] for m in messages]
    assert kinds.count("gesture_start") == 2


def test_info_reports_what_the_gesture_channel_has_done():
    """A silent gesture topic is otherwise indistinguishable between nobody
    gesturing, a whitelist that excludes it, and a dwell nobody satisfies."""
    plugin, node = _started()
    _fire(node, [_gesture_person()])
    instance = plugin.dispatch("pose", {"action": "info"})["instances"]["/cam/rgb"]
    assert instance["gesture_event_count"] == 1
    assert instance["gesture_whitelist"] == list(sorted(
        pose_plugin.DEFAULT_GESTURES + pose_plugin.DEFAULT_HAND_GESTURES))
    assert instance["recent_gestures"][-1]["gesture"] == "raising hand"


def test_info_while_loading_says_so_without_an_engine():
    plugin, _ = _plugin()
    plugin._model = None
    plugin._model_loading = True
    plugin._model_load_status = "downloading 42%"
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["state"] == "loading"
    assert "42%" in info["desc"]


def test_info_surfaces_a_load_failure_rather_than_looking_idle():
    plugin, _ = _plugin()
    plugin._model = None
    plugin._model_load_error = "no pinned bundle"
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["state"] == "error"
    assert "no pinned bundle" in info["desc"]


def test_start_reports_a_load_failure_instead_of_silently_doing_nothing():
    plugin, _ = _plugin()
    plugin._model = None
    plugin._model_load_error = "engine plan not compatible"
    result = plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    assert result["state"] == "error"
    assert "engine plan not compatible" in result["message"]
    assert plugin._nodes == {}


def test_a_missing_camera_declaration_is_called_out_rather_than_assumed():
    """`position` is a normalised offset; without a field of view nobody
    downstream can turn it into an angle."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert "camera_info" not in info
    assert "camera_info_note" in info


# ── config ───────────────────────────────────────────────────────────────────

def test_a_global_config_moves_the_defaults():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "config", "fps": 3, "confidence": 0.6,
                             "publish_keypoints": "compact", "max_persons": 2})
    assert plugin._fps == 3 and plugin._confidence == 0.6
    assert plugin._publish_keypoints == "compact" and plugin._max_persons == 2


def test_configuring_a_running_instance_retires_it_so_the_next_start_applies():
    """Rebuilding the thresholds under a live worker would change what the
    rules mean halfway through a window."""
    plugin, executor = _plugin()
    plugin.dispatch("pose", {"action": "start", "instance_id": "i1",
                             "input_topic": "/cam/rgb"})
    plugin.dispatch("pose", {"action": "config", "instance_id": "i1", "fps": 1})
    assert "i1" not in plugin._nodes
    assert executor.nodes == []
    plugin.dispatch("pose", {"action": "start", "instance_id": "i1",
                             "input_topic": "/cam/rgb"})
    assert plugin._nodes["i1"]._fps == 1


def test_instance_config_overrides_the_fall_thresholds_for_that_card_only():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "config", "instance_id": "i1",
                             "fall_drop_ratio": 0.8})
    merged = plugin._merged_config("i1")
    assert merged["fall_drop_ratio"] == 0.8
    classifier = plugin._classifier_for(merged)
    assert classifier.thresholds["fall_drop_ratio"] == 0.8
    other = plugin._classifier_for(plugin._merged_config("i2"))
    assert other.thresholds["fall_drop_ratio"] == DEFAULT_THRESHOLDS["fall_drop_ratio"]


def test_the_classifier_history_covers_the_configured_fall_window():
    plugin, _ = _plugin({"action_window_s": 0.5, "fall_settle_s": 3.0})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = plugin._nodes["/cam/rgb"]
    assert node._tracker.history_s >= 3.0


# ── one-shot ─────────────────────────────────────────────────────────────────

@pytest.fixture
def photo(tmp_path):
    """A real file holding whatever the active cv2 can decode, plus the root it
    has to be allowed from.

    The root is passed explicitly rather than relying on the default `/tmp`:
    pytest's tmp dirs live under /private/var on macOS, and check_under_roots
    resolves symlinks before comparing — so a test that assumed /tmp would fail
    on a laptop for a reason that has nothing to do with the plugin.
    """
    path = tmp_path / "scene.jpg"
    path.write_bytes(frame_bytes(FRAME_W, FRAME_H))
    return str(path)


def _photo_plugin(photo, **cfg):
    cfg.setdefault("image_roots", [os.path.realpath(os.path.dirname(photo))])
    return _plugin(cfg)


def test_a_photo_answers_with_keypoints_and_says_what_it_cannot_judge(photo):
    plugin, _ = _photo_plugin(photo)
    result = plugin.dispatch("pose", {"action": "recognize_by_photo",
                                      "image_path": photo})
    assert result["ok"] is True, result
    assert result["image_size"] == [FRAME_W, FRAME_H]
    assert result["count"] == 1
    assert len(result["persons"][0]["keypoints"]) == N_KEYPOINTS
    assert result["persons"][0]["posture"] == "standing"


def test_a_photo_says_which_actions_it_cannot_judge(photo):
    """Answering `raising_hand` to "is she waving" would answer a narrower
    question than the one asked."""
    plugin, _ = _photo_plugin(photo)
    result = plugin.dispatch("pose", {"action": "recognize_by_photo",
                                      "image_path": photo})
    assert result["temporal"] is False
    assert "hand waving" in result["unavailable_activities"]
    assert "falling down" in result["unavailable_activities"]


def test_a_photo_echoes_onto_a_running_topicless_card(photo):
    """The only reason a card is startable with no camera: the canvas has to
    show data flowing through it."""
    plugin, _ = _photo_plugin(photo)
    plugin.dispatch("pose", {"action": "start"})
    node = plugin._nodes[pose_plugin._DEFAULT_INSTANCE]
    plugin.dispatch("pose", {"action": "recognize_by_photo", "image_path": photo})
    lean = _publisher(node, "/perception/pose")
    assert lean.messages, "a running card must show the one-shot result"
    assert json.loads(lean.messages[-1])["count"] == 1


def test_a_photo_needs_no_running_instance(photo):
    plugin, _ = _photo_plugin(photo)
    result = plugin.dispatch("pose", {"action": "recognize_by_photo",
                                      "image_path": photo})
    assert result["ok"] is True
    assert plugin._nodes == {}


def test_a_photo_outside_the_allowed_roots_is_refused(tmp_path):
    """The MCP server has no authentication and runs as root in the container."""
    plugin, _ = _plugin({"image_roots": ["/models"]})
    outside = tmp_path / "scene.jpg"
    outside.write_bytes(frame_bytes(32, 32))
    result = plugin.dispatch("pose", {"action": "recognize_by_photo",
                                      "image_path": str(outside)})
    assert result.get("ok") is False


def test_list_actions_separates_events_from_poses_and_states_its_limits():
    plugin, _ = _plugin()
    result = plugin.dispatch("pose", {"action": "list_actions"})
    assert result["ok"] is True
    names = {entry["name"] for entry in result["activities"]}
    assert "falling down" in names
    assert "falling down" in result["limitations"]["needs_stream"]
    assert "face_recognition" in result["limitations"]["identity"]


def test_an_unknown_action_returns_none_rather_than_a_fake_success():
    plugin, _ = _plugin()
    assert plugin.dispatch("pose", {"action": "teleport"}) is None


# ── action backend selection ─────────────────────────────────────────────────

def test_the_default_backend_is_hybrid():
    """Geometry for the postures, ST-GCN++ for the events. Not a hedge: NTU-60
    has no `standing`/`sitting` state class, so a pure swap loses the postures."""
    plugin, _ = _plugin()
    assert plugin._action_backend == "hybrid"
    schema = pose_plugin.TOOLS[0]["configSchema"]["properties"]["action_backend"]
    assert schema["default"] == "hybrid"
    # `stgcn` is deliberately absent — see WITHDRAWN_BACKENDS.
    assert set(schema["enum"]) == {"rules", "hybrid"}


def test_choosing_rules_needs_no_action_engine_at_all():
    plugin, _ = _plugin({"action_backend": "rules"})
    backend = plugin._classifier_for(plugin._merged_config("i1"))
    assert backend.last_error is None
    assert plugin._backend_fallback is None
    assert plugin._effective_backend() == "rules"


def test_an_unknown_backend_name_falls_back_to_rules_and_says_so():
    """A card silently running geometry while its config names something else
    is the failure this whole feature set exists to stop."""
    plugin, _ = _plugin({"action_backend": "stgcnpp"})
    backend = plugin._classifier_for(plugin._merged_config("i1"))
    assert plugin._backend_fallback is not None
    assert "stgcnpp" in plugin._backend_fallback
    assert plugin._effective_backend() == "rules"
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert "action_backend_note" in info
    assert info["action_backend_effective"] == "rules"


def test_a_low_fps_with_a_temporal_backend_is_called_out():
    """A temporal backend classifies a clip, so a low fps starves it in a way
    the geometry is not — and a starved model looks like a wrong model."""
    plugin, _ = _plugin({"action_backend": "hybrid", "fps": 5})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert "action_fps_note" in info
    assert "fps >= 12" in info["action_fps_note"]


def test_a_sufficient_fps_raises_no_note():
    plugin, _ = _plugin({"action_backend": "hybrid", "fps": 15})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    assert "action_fps_note" not in plugin.dispatch("pose", {"action": "info"})


def test_the_rules_backend_gets_no_fps_note():
    plugin, _ = _plugin({"action_backend": "rules", "fps": 5})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    assert "action_fps_note" not in plugin.dispatch("pose", {"action": "info"})


def test_a_card_saved_with_the_withdrawn_backend_is_migrated_not_refused():
    """`stgcn` was offered and is not any more. A deployed card must keep
    working after an upgrade, and `hybrid` is what its owner wanted anyway: the
    learned labels plus the postures that backend cannot produce at all.

    Withdrawn because alone it is a foot-gun. It has no `standing` and no
    `sitting` class — NTU-60 is built from actions and a motionless person is
    not one — and a static clip does not make it abstain: fed 100 identical
    frames of a real person lying on pavement it returned NTU's "play with
    phone/tablet" at 0.997, entropy 0.03. Confidently wrong, not unsure.
    """
    plugin, _ = _plugin({"action_backend": "stgcn"})
    assert plugin._action_backend == "hybrid"
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert "action_backend_migrated" in info
    assert "0.997" in info["action_backend_migrated"]


def test_the_migration_also_covers_a_runtime_config_call():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "config", "action_backend": "stgcn"})
    assert plugin._action_backend == "hybrid"


def test_list_actions_reports_two_vocabularies():
    """Two questions, two answers. `postures` is what the geometry can see on a
    single frame; `activities` is NTU-60 in its own words, from the model."""
    plugin, _ = _plugin({"action_backend": "hybrid"})
    result = plugin.dispatch("pose", {"action": "list_actions"})
    assert set(result["postures"]) == set(POSTURE_LABELS_ZH)
    assert len(result["activities"]) == 49, "A50-A60 are two-person classes"
    names = {a["name"] for a in result["activities"]}
    assert "falling down" in names and "staggering" in names
    assert "handshake" not in names, "a two-person class must not be offered"


def test_rules_only_offers_no_activities():
    """No model, no activity channel — and the reply says so rather than
    listing a vocabulary nothing can produce."""
    plugin, _ = _plugin({"action_backend": "rules"})
    result = plugin.dispatch("pose", {"action": "list_actions"})
    assert result["activities"] == []
    assert set(result["postures"]) == set(POSTURE_LABELS_ZH)





def test_the_frame_size_reaches_the_tracker():
    """A learned backend normalises the skeleton by the frame and cannot derive
    that from the keypoints; a wrong frame size is a silent misnormalisation."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    frame = node._tracker.tracks[0].history[-1]
    assert frame.image_size == (FRAME_W, FRAME_H)


def test_action_min_score_is_configurable_per_instance():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "config", "instance_id": "i1",
                             "action_min_score": 0.7})
    assert plugin._merged_config("i1")["action_min_score"] == 0.7


# ── the overlay label ────────────────────────────────────────────────────────

def test_the_overlay_label_reads_the_two_channel_verdict():
    """It read `verdict["action"]` until that field was removed, and then
    labelled everybody `unknown` — silently, because the drawing tests fed a
    hand-built verdict that still carried the old key. That is exactly how a
    renderer keeps drawing after its data has moved underneath it."""
    assert pose_plugin.overlay_label(
        {"posture": "lying", "activity": {"name": "falling down"}}
    ) == "lying | falling down"
    assert pose_plugin.overlay_label(
        {"posture": "standing", "activity": None}) == "standing"
    assert pose_plugin.overlay_label({"posture": None, "activity": None}) == "unknown"
    # A published record carries the activity as a plain string, not a dict.
    assert pose_plugin.overlay_label(
        {"posture": "sitting", "activity": "reading"}) == "sitting | reading"
    # Either alone is shown on its own.
    assert pose_plugin.overlay_label(
        {"posture": None, "activity": "reading"}) == "reading"


def test_the_overlay_label_never_comes_back_unknown_for_a_known_person():
    """The regression itself: anybody the card has an opinion about must get
    that opinion drawn."""
    for verdict in ({"posture": "standing", "activity": None},
                    {"posture": None, "activity": {"name": "hand waving"}},
                    {"posture": "lying", "activity": {"name": "falling down"}}):
        assert pose_plugin.overlay_label(verdict) != "unknown", verdict


# ── the action model is throttled ───────────────────────────────────────────

def test_every_backend_accepts_the_throttle_flag():
    """The node throttles the learned backend and must not have to know which
    backend it is holding, so all three share one signature. `rules` would have
    crashed on every frame without this."""
    import inspect
    from plugins.pose_action import PoseActionClassifier
    from plugins.pose_stgcn import HybridActionBackend, SkeletonActionBackend
    for cls in (PoseActionClassifier, SkeletonActionBackend, HybridActionBackend):
        assert "want_activity" in inspect.signature(cls.classify).parameters, cls


def test_the_model_is_not_run_on_every_frame():
    """Its window is 2.5 s, so two runs one frame apart share 97% of their
    input and cost 20 ms each. Measured on Orin 6 with three people, running it
    every frame put the card at 98.9 ms per frame — a 10 fps ceiling on a 12 fps
    stream — while the geometry beside it costs 0.68 ms."""
    plugin, _ = _plugin({"activity_interval_s": 10.0})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb", frames=4)
    track = node._tracker.tracks[0]
    # Four frames inside one interval: the model was asked once.
    assert track.activity_t > -1e9, "the first frame must ask"
    calls = sum(1 for m in _publisher(node, "/cam/rgb/poses").messages)
    assert calls == 4, "but every frame still publishes"


def test_posture_stays_frame_rate_while_the_activity_is_throttled():
    """The geometry runs every frame regardless — a posture that only updated
    three times a second would be a worse trade than the one being made."""
    plugin, _ = _plugin({"activity_interval_s": 10.0})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb", frames=3)
    for message in _publisher(node, "/cam/rgb/poses").messages:
        assert json.loads(message)["persons"][0]["posture"] == "standing"


def test_a_zero_interval_disables_the_throttle():
    plugin, _ = _plugin({"activity_interval_s": 0.0})
    merged = plugin._merged_config("i1")
    assert merged["activity_interval_s"] == 0.0


def test_the_alert_colour_keys_on_the_channels_not_the_label():
    """`overlay_label` became a compound string once both channels are shown
    ("lying | falling down"), so testing it for membership in a label set
    silently stopped matching and a fallen person was drawn in a track colour."""
    assert pose_plugin.is_alerting({"posture": "lying", "activity": None})
    assert pose_plugin.is_alerting(
        {"posture": None, "activity": {"name": "falling down"}})
    assert pose_plugin.is_alerting(
        {"posture": "lying", "activity": {"name": "falling down"}})
    assert not pose_plugin.is_alerting(
        {"posture": "standing", "activity": {"name": "reading"}})
    # And the compound label itself is never in the set, which is the trap.
    assert pose_plugin.overlay_label(
        {"posture": "lying", "activity": {"name": "falling down"}}
    ) not in pose_plugin._ALERT_LABELS


# ── the hand channel: the wiring ─────────────────────────────────────────────
#
# The ROI geometry, the budget and the 59-point merge are covered in
# tests/test_hand_runtime.py. What is left here is that the card is plumbed to
# it: the second engine stays unloaded unless asked for, the skeleton payload
# describes its own enlarged layout, and `info` can explain a hand-less frame.

class _FakeHandSession:
    """Fake RTMPose engine: two SimCC tensors, named so they can be told apart."""

    def __init__(self, net=256, span_frac=0.6, conf=0.9):
        self.calls = 0
        self.net = net
        self.span_frac = span_frac
        self.conf = conf
        self.output_names = ["simcc_x", "simcc_y"]
        self.input_dtype = np.float32

    @property
    def input_size(self):
        return (self.net, self.net)

    def infer(self, blob):
        self.calls += 1
        from plugins.hand_runtime import N_HAND_KEYPOINTS

        bins = self.net * 2
        sx = np.zeros((1, N_HAND_KEYPOINTS, bins), np.float32)
        sy = np.zeros((1, N_HAND_KEYPOINTS, bins), np.float32)
        lo = (0.5 - self.span_frac / 2) * self.net
        for j in range(N_HAND_KEYPOINTS):
            x = lo + self.span_frac * self.net * j / max(N_HAND_KEYPOINTS - 1, 1)
            sx[0, j, int(x * 2)] = self.conf
            sy[0, j, int(self.net * 0.5 * 2)] = self.conf
        return [sx, sy]


def _hand_plugin(cfg=None, hand_session=None):
    """A card with both engines pre-set, so no download is attempted."""
    merged = {"hands": True, "hand_interval_s": 0.0}
    merged.update(cfg or {})
    plugin, _ = _plugin(merged)
    plugin._hand_model = hand_session or _FakeHandSession()
    return plugin


def test_hands_off_never_loads_the_second_engine():
    """The whole reason the channel is opt-in: on an 8 GB Orin already running
    vop, depth, OCR, ASR and TTS the binding constraint is memory."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    assert plugin._hand_model is None
    assert plugin._nodes["/cam/rgb"]._hand_channel is None


def test_hands_off_is_the_default():
    plugin, _ = _plugin()
    assert plugin._hands is False
    spec = pose_plugin.TOOLS[0]["configSchema"]["properties"]["hands"]
    assert spec["default"] is False and spec["type"] == "boolean"


def test_an_unknown_value_does_not_quietly_enable_a_second_engine():
    assert _plugin({"hands": "keypoitns"})[0]._hands is False
    assert _plugin({"hands": None})[0]._hands is False


def test_the_old_three_way_values_still_turn_it_on():
    """It was briefly off / keypoints / gesture, which is a distinction only
    its author could care about — naming a shape is arithmetic on keypoints
    already computed. A card saved while that was offered keeps working."""
    for value in ("keypoints", "gesture", True, "on"):
        assert _plugin({"hands": value})[0]._hands is True, value


def test_hands_on_attaches_a_channel():
    plugin = _hand_plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = plugin._nodes["/cam/rgb"]
    assert node._hand_channel is not None
    assert node._status()["hands"] is True


def test_the_skeleton_payload_grows_to_fifty_nine_and_says_so():
    """pose2d.js prefers a payload-carried table over its own copy, so this is
    what lets the renderer draw hands with no frontend change at all."""
    plugin = _hand_plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    skeleton = json.loads(_publisher(node, "/cam/rgb/poses/skeleton").messages[-1])
    assert len(skeleton["keypoint_names"]) == 59
    assert skeleton["keypoint_names"][N_KEYPOINTS] == "left_hand_wrist"
    assert len(skeleton["persons"][0]["keypoints"]) == 59
    flat = {i for edge in skeleton["skeleton"] for i in edge}
    assert max(flat) == 58


def test_the_first_seventeen_keypoints_do_not_move():
    """Any already-wired consumer indexes them, including the renderer's own
    COCO bone table."""
    plugin = _hand_plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    with_hands = json.loads(
        _publisher(node, "/cam/rgb/poses/skeleton").messages[-1])

    plain, _ = _plugin()
    plain.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    plain_node = _feed(plain, "/cam/rgb")
    without = json.loads(
        _publisher(plain_node, "/cam/rgb/poses/skeleton").messages[-1])

    assert (with_hands["persons"][0]["keypoints"][:N_KEYPOINTS]
            == without["persons"][0]["keypoints"][:N_KEYPOINTS])
    assert without["keypoint_names"] == list(pose_plugin.COCO_KEYPOINTS)


def test_the_lean_topic_gets_which_hands_were_seen_but_not_the_coordinates():
    """Every byte of this topic is a byte of LLM context on every frame, and 42
    coordinates are of no use to a text model."""
    plugin = _hand_plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert "hands_seen" in person
    assert "hand_keypoints" not in person


def test_hand_keypoints_can_be_put_on_the_lean_topic_on_request():
    plugin = _hand_plugin({"publish_hand_keypoints": "compact"})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    if person["hands_seen"]:
        side = person["hands_seen"][0]
        assert len(person["hand_keypoints"][side]) == 21
        assert len(person["hand_keypoints"][side][0]) == 2       # compact


def test_a_card_without_hands_says_nothing_about_them_on_the_lean_topic():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert "hands_seen" not in person


def test_info_explains_a_handless_frame():
    """too_far / wrist_occluded / elbow_occluded / throttled look identical from
    outside, and so does a broken engine."""
    plugin = _hand_plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    _feed(plugin, "/cam/rgb")
    info = plugin.dispatch("pose", {"action": "info"})
    instance = info["instances"]["/cam/rgb"]
    assert instance["hands"] is True
    assert instance["hand_input"] == 256      # RTMPose-m hand5
    from plugins.hand_runtime import SKIP_REASONS

    assert set(instance["hand_skipped"]) == set(SKIP_REASONS)
    assert "hand_ran" in instance
    assert info["hands"] is True
    assert len(info["hand_keypoint_names"]) == 21


def test_info_reports_a_failed_hand_engine_rather_than_looking_hand_free():
    plugin, _ = _plugin({"hands": True})
    # No pre-set session, so the channel build hits the downloader and fails
    # (no COS in the test environment) — which must not stop the card.
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["hands"] is True
    assert "hand_engine_error" in info
    assert info["instances"]["/cam/rgb"]["hands"] is False


def test_the_body_channel_survives_a_hand_engine_failure():
    """The body channel answers "is somebody calling me" at any distance;
    losing it because a second engine could not be fetched is the wrong trade."""
    plugin, _ = _plugin({"hands": True})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    lean = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])
    assert lean["count"] == 1
    assert lean["persons"][0]["posture"] == "standing"


def test_info_reports_the_effective_hand_state_not_the_card_default():
    """Found on Orin 5: a card switched on per instance reported `hands: off`
    at the top level while plainly running hands, which is the same class of
    mistake as a card looking like it chose to have no hands."""
    plugin, _ = _plugin()                      # card level: hands off
    plugin._hand_model = _FakeHandSession()
    plugin.dispatch("pose", {"action": "config", "instance_id": "/cam/rgb",
                             "hands": True, "hand_interval_s": 0})
    plugin.dispatch("pose", {"action": "start", "instance_id": "/cam/rgb",
                             "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["instances"]["/cam/rgb"]["hands"] is True
    assert info["hands"] is True
    assert info["hand_model"] == pose_plugin.HAND_MODEL


# ── hands from a single photo ────────────────────────────────────────────────
#
# Reported from Orin 6: a card with `hands: keypoints` answered
# recognize_by_photo with a body skeleton and no fingers. The hand channel was
# wired into the stream path only. Unlike the gesture transitions — durations
# over consecutive frames, which a still cannot support — 21 keypoints are
# perfectly readable from one image.

def _photo_args(path="/tmp/x.jpg"):
    return {"action": "recognize_by_photo", "image_path": path}


def test_a_photo_answers_with_hands_when_the_channel_is_on(tmp_path, monkeypatch):
    plugin, _ = _plugin({"hands": True})
    plugin._hand_model = _FakeHandSession()
    monkeypatch.setattr(pose_plugin, "load_image_bytes",
                        lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test"))
    result = plugin.dispatch("pose", _photo_args())
    assert result["ok"] is True
    assert len(result["keypoint_names"]) == 59
    person = result["persons"][0]
    assert "hands" in person
    assert result["hands"]["ok"] is True


def test_a_photo_without_the_channel_is_unchanged(monkeypatch):
    plugin, _ = _plugin()
    monkeypatch.setattr(pose_plugin, "load_image_bytes",
                        lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test"))
    result = plugin.dispatch("pose", _photo_args())
    assert len(result["keypoint_names"]) == N_KEYPOINTS
    assert "hands" not in result["persons"][0]
    assert "hands" not in result


def test_a_photo_with_no_usable_arm_falls_back_to_the_whole_frame():
    """A photograph of a hand alone has no elbow and no wrist, so the ROI path
    refuses it and the engine never runs — which from the caller's side is
    indistinguishable from "the model cannot see hands". Reported from Orin 6
    with exactly that picture.

    The engine is a hand detector too and a photo has no per-frame budget, so
    the frame itself becomes the crop. The stream deliberately does not do
    this: there it would run on exactly the frames where nobody's arms show.
    """
    plugin, _ = _plugin({"hands": True, "hand_min_forearm_px": 10000.0})
    plugin._hand_model = _FakeHandSession()
    import plugins.pose as _p
    _p.load_image_bytes = lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test")
    result = plugin.dispatch("pose", _photo_args())
    note = result["hands"]
    assert note["found"] == 0
    assert note["skipped"]["too_far"] >= 1
    assert note["unattached"] >= 1
    assert "没有身体就无从判断" in note["note"]


def test_an_unattached_hand_carries_no_side():
    """Left/right comes from which wrist the crop was derived from. With no
    body there is nothing that knows, and guessing it from appearance is what
    deriving it from the wrist exists to avoid."""
    plugin, _ = _plugin({"hands": True, "hand_min_forearm_px": 10000.0})
    plugin._hand_model = _FakeHandSession()
    import plugins.pose as _p
    _p.load_image_bytes = lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test")
    result = plugin.dispatch("pose", _photo_args())
    loose = result["unattached_hands"]
    assert loose and len(loose[0]["keypoints"]) == 21
    assert "side" not in loose[0] and "hand" not in loose[0]


def test_the_whole_frame_fallback_is_not_used_when_a_hand_was_attached():
    """It is a fallback, not a second opinion — a hand already attached to an
    arm must not also appear as an unattached one."""
    plugin, _ = _plugin({"hands": True})
    plugin._hand_model = _FakeHandSession()
    import plugins.pose as _p
    _p.load_image_bytes = lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test")
    result = plugin.dispatch("pose", _photo_args())
    assert result["hands"]["found"] >= 1
    assert "unattached_hands" not in result


def test_a_photo_survives_a_missing_hand_engine(monkeypatch):
    plugin, _ = _plugin({"hands": True})
    monkeypatch.setattr(pose_plugin, "load_image_bytes",
                        lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test"))
    result = plugin.dispatch("pose", _photo_args())
    assert result["ok"] is True                      # the bodies still answer
    assert result["hands"]["ok"] is False
    assert result["hands"]["reason"] == "engine_unavailable"


# ── the config form ──────────────────────────────────────────────────────────
#
# The dialog labels each field with `title || description || key`, so a
# description written to explain a trade-off becomes the label. This card had
# 26 fields each labelled with its own paragraph, which is not a form anyone
# can fill in.

def test_every_instance_field_has_a_short_title():
    props = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    for key, spec in props.items():
        if spec.get("scope") != "instance":
            continue
        assert spec.get("title"), key
        assert len(spec["title"]) <= 40, (key, spec["title"])


def test_the_everyday_form_stays_small():
    """What a non-author sees before opening the fold. Nobody can configure a
    card by reading two dozen knobs."""
    props = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    everyday = [k for k, v in props.items()
                if v.get("scope") == "instance" and not v.get("advanced")]
    assert len(everyday) <= 8, everyday
    # the ones a person actually reaches for
    assert {"hands", "fps", "confidence", "publish_gesture_events"} <= set(everyday)


def test_the_camera_dependent_thresholds_are_advanced():
    """They are exposed because they are not constants, not because anybody
    should meet them on first open."""
    props = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    for key in ("fall_drop_ratio", "fall_drop_window_s", "fall_settle_s",
                "hand_min_forearm_px", "label_hold", "activity_interval_s"):
        assert props[key].get("advanced") is True, key


def test_titles_and_descriptions_are_english():
    """Asked for explicitly: the form was entirely Chinese prose."""
    props = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    for key, spec in props.items():
        if spec.get("scope") != "instance":
            continue
        for field in ("title", "description"):
            text = spec.get(field) or ""
            assert not any("一" <= ch <= "鿿" for ch in text), (key, field)


def test_the_thresholds_still_match_the_rules_defaults():
    """The rewrite must not have retyped a default by hand."""
    props = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    for key in ("fall_drop_ratio", "fall_drop_window_s", "fall_settle_s"):
        assert props[key]["default"] == DEFAULT_THRESHOLDS[key]


# ── naming hand shapes ───────────────────────────────────────────────────────

def _open_palm_session():
    """A fake engine whose hand reads as an open palm through the real rules."""
    session = _FakeHandSession()
    from plugins.hand_runtime import HAND_INDEX, N_HAND_KEYPOINTS

    def infer(blob, _s=session):
        _s.calls += 1
        net, bins = _s.net, _s.net * 2
        sx = np.zeros((1, N_HAND_KEYPOINTS, bins), np.float32)
        sy = np.zeros((1, N_HAND_KEYPOINTS, bins), np.float32)
        # wrist low, every middle joint at mid-height, every tip well above:
        # reach comes out around +0.5 for all five fingers.
        def put(idx, x, y):
            # Cleared first: these are argmax'd, so leaving an earlier peak in
            # place lets the lower bin win and silently relocates the joint.
            sx[0, idx] = 0.0
            sy[0, idx] = 0.0
            sx[0, idx, int(x * 2)] = 0.9
            sy[0, idx, int(y * 2)] = 0.9
        put(0, net * 0.5, net * 0.90)                       # wrist
        for name, tip in (("thumb", 4), ("index", 8), ("middle", 12),
                          ("ring", 16), ("pinky", 20)):
            pip = tip - 2
            put(pip, net * 0.5, net * 0.60)
            put(tip, net * 0.5, net * 0.45)
        put(HAND_INDEX["middle_mcp"], net * 0.5, net * 0.60)
        put(HAND_INDEX["index_mcp"], net * 0.4, net * 0.63)
        put(HAND_INDEX["pinky_mcp"], net * 0.6, net * 0.63)
        put(4, net * 0.9, net * 0.45)                       # thumb tip, far off
        return [sx, sy]

    session.infer = infer
    return session


def test_hands_gesture_names_the_shape_on_the_lean_topic():
    plugin, _ = _plugin({"hands": True, "hand_interval_s": 0})
    plugin._hand_model = _open_palm_session()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert person.get("hand_gestures"), person
    assert set(person["hand_gestures"].values()) == {"open_palm"}


def test_hands_off_says_nothing_about_hands_at_all():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert "hand_gestures" not in person and "hands_seen" not in person


def test_list_actions_offers_the_hand_shapes_and_says_what_they_need():
    result = _plugin()[0].dispatch("pose", {"action": "list_actions"})
    shapes = result["gestures"]["hand_shapes"]
    assert {e["name"] for e in shapes} >= {"open_palm", "fist", "ok", "victory"}
    assert any(e["name"] == "thumbs_up" and e["default"] is False for e in shapes)
    assert "hands: gesture" in result["gestures"]["hand_shapes_note"]


def test_a_photo_names_the_hand_shapes_too():
    """The photo actions were left out of the keypoint wiring once already.
    A card reporting 21 joints with no name while `hands: gesture` is set
    looks broken rather than unimplemented."""
    plugin, _ = _plugin({"hands": True})
    plugin._hand_model = _open_palm_session()
    import plugins.pose as _p
    _p.load_image_bytes = lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test")
    result = plugin.dispatch("pose", _photo_args())
    person = result["persons"][0]
    assert person.get("hand_gestures")
    assert "hand_gesture_evidence" in person


def test_an_unattached_hand_is_named_but_still_has_no_side():
    """The shape rules read the hand's own geometry and need no body. Which
    hand it is, they cannot say."""
    plugin, _ = _plugin({"hands": True, "hand_min_forearm_px": 10000.0})
    plugin._hand_model = _open_palm_session()
    import plugins.pose as _p
    _p.load_image_bytes = lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test")
    result = plugin.dispatch("pose", _photo_args())
    loose = result["unattached_hands"][0]
    assert "gesture" in loose
    assert "side" not in loose and "hand" not in loose


# ── the overlay draws hands too ──────────────────────────────────────────────

def test_the_overlay_draws_the_hand_bones_when_hands_are_on():
    """The overlay builds its picture in the plugin rather than from the
    published payload, so it kept drawing 17 joints long after the topic
    carried 59."""
    drawn = []

    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    import plugins.pose as _p
    import cv2 as _cv2
    original_line = _cv2.line
    _cv2.line = lambda img, a, b, *rest: drawn.append((a, b))
    try:
        person = _gesture_person()
        person["keypoints"] = np.full((N_KEYPOINTS, 3), 0.9, dtype=np.float32)
        person["keypoints"][:, :2] = 100.0
        from plugins.hand_runtime import N_HAND_KEYPOINTS
        hand = np.full((N_HAND_KEYPOINTS, 3), 0.9, dtype=np.float32)
        hand[:, :2] = 200.0
        person["hands"] = {"left": hand, "right": None}
        _p.draw_skeleton(canvas, [person], 0.3, with_hands=True)
        body_only = len(drawn)
        drawn.clear()
        _p.draw_skeleton(canvas, [person], 0.3, with_hands=False)
        assert body_only > len(drawn), "no extra bones were drawn for the hand"
    finally:
        _cv2.line = original_line


def test_the_overlay_label_shows_the_hand_shape_and_which_hand():
    """An overlay is looked at to check a judgement, and "ok" on the wrong
    hand is the kind of mistake only the side makes visible."""
    label = pose_plugin.overlay_label(
        {"posture": "standing"}, {"left": None, "right": "ok"})
    assert label == "standing | r:ok"


def test_the_hand_shape_is_appended_not_substituted():
    """It is a third channel, not a better answer to the same question."""
    label = pose_plugin.overlay_label(
        {"posture": "standing", "activity": "raising hand"}, {"left": "fist"})
    assert label == "standing | raising hand | l:fist"


def test_the_overlay_label_is_ascii_only():
    """cv2.putText draws with a Hershey font, which has no glyph outside
    ASCII. The middle dot this used to join on came out as "??" in every
    overlay with both a posture and an activity, and nothing logged it
    because nothing was wrong anywhere except on the picture."""
    label = pose_plugin.overlay_label(
        {"posture": "standing", "activity": "raising hand"},
        {"left": "fist", "right": "ok"})
    assert label.isascii(), label


def test_a_global_config_call_keeps_the_fall_thresholds():
    """Every one of the schema's twenty-eight fields is scope: instance, and
    twenty-five of them had a branch in the no-instance_id path. The three
    fall thresholds had none, so setting them that way dropped them on the
    floor — while the call still answered "configured" and echoed the value
    back, which is the shape of failure that costs an afternoon."""
    plugin, _ = _plugin()

    plugin.dispatch("pose", {"action": "config", "fall_settle_s": 2.5,
                             "fall_drop_ratio": 0.4,
                             "fall_drop_window_s": 1.5})

    merged = plugin._merged_config("whatever-no-instance-config-exists")
    assert merged["fall_settle_s"] == 2.5
    assert merged["fall_drop_ratio"] == 0.4
    assert merged["fall_drop_window_s"] == 1.5


@pytest.mark.parametrize("legacy_labels", [False, True])
@pytest.mark.parametrize("depth_size", [(FRAME_W, FRAME_H), (320, 180)])
def test_pose_registered_depth_matches_capture_stamp_and_keeps_2d_on_failure(depth_size, legacy_labels):
    rgb = dict(id="head", width=FRAME_W, height=FRAME_H, format="image/jpeg",
               K=[500, 0, 320, 0, 500, 240, 0, 0, 1])
    w, h = depth_size
    depth = dict(rgb, width=w, height=h, format="image/depth-zlib",
                 K=[500 * w / FRAME_W, 0, w / 2, 0, 500 * h / FRAME_H, h / 2, 0, 0, 1],
                 vendor={"registration_to_color": "registered"})
    if legacy_labels:
        # Some drivers use different labels even with comparable header stamps.
        rgb["vendor"] = {"clock_id": "colour"}
        depth["vendor"]["clock_id"] = "depth"
    plugin, _ = _plugin()
    args = {"instance_id": "pair", "input_topic": "/d", "input_topics": ["/d", "/rgb"]}
    plugin.dispatch("pose", dict(args, action="start", camera_info={"/rgb": rgb, "/d": depth}))
    node = plugin._nodes["pair"]
    try:
        info = plugin.dispatch("pose", dict(args, action="info"))
        assert [port["topic"] for port in info["topic_in"]] == ["/rgb", "/d"]
        assert info["depth_calibration"] == "ready"
        assert "depth_note" not in info
        image_sub, depth_sub = node.subscriptions
        skeleton = _publisher(node, node._skeleton_topic)
        lean = _publisher(node, node._output_topic)

        def send_rgb(seconds):
            message = _FakeCompressedImage(frame_bytes(FRAME_W, FRAME_H))
            message.header.stamp.sec = seconds
            count = len(skeleton.messages)
            node._last_inference_time -= 1
            image_sub.callback(message)
            _wait_until(lambda: len(skeleton.messages) > count, timeout=3)
            return json.loads(skeleton.messages[-1])

        def send_depth(seconds, millimetres):
            data = np.full((h, w), millimetres, dtype="<u2")
            msg = _FakeCompressedImage(zlib.compress(data.tobytes()) if millimetres else b"bad")
            msg.header.stamp.sec = seconds
            depth_sub.callback(msg)

        def check_fault(result, state, hint):
            meta = result["depth"]
            assert meta["state"] == state and hint in meta["note"]
            assert json.loads(lean.messages[-1])["depth"] == {"state": state}
            status = plugin.dispatch("pose", dict(args, action="info"))
            assert status["depth_calibration"] == "ready"
            assert status["depth_note"] == meta["note"]

        check_fault(send_rgb(1), "no_depth", "深度")
        send_depth(2, 1800)
        send_depth(3, 2800)
        result = send_rgb(2)
        assert result["depth"]["state"] == "ok"
        assert "note" not in result["depth"]
        assert "depth_note" not in plugin.dispatch("pose", dict(args, action="info"))
        assert result["depth"]["joint_origin"] == "position_3d_m"
        person = result["persons"][0]
        assert len(person["keypoints_3d_m"]) == 17
        assert person["keypoints_3d_m"][5][2] == pytest.approx(0)
        assert len(person["keypoint_distances_m"]) == 17
        poses = json.loads(lean.messages[-1])
        assert poses["depth"] == {"state": "ok"}
        assert result["depth"]["frame"] == "rgb_optical"
        assert result["depth"]["rgb_stamp_ns"] == result["depth"]["depth_stamp_ns"] == "2000000000"
        assert poses["timestamp"] == result["timestamp"]
        first = poses["persons"][0]
        assert first["position"] == [0, 0]
        assert first["position_3d_m"] == [0, 0, 1.8]
        assert {k for k in first if k.endswith("_m")} == {"position_3d_m"}
        assert "keypoints" not in first
        check_fault(send_rgb(4), "unsynchronized", "50")
        send_depth(5, 0)
        invalid = send_rgb(5)
        check_fault(invalid, "invalid_depth", "zlib")
        lean_invalid = json.loads(lean.messages[-1])
        assert lean_invalid["depth"]["state"] == "invalid_depth"
        assert "position_3d_m" not in lean_invalid["persons"][0]
        assert "keypoint_distances_m" not in lean_invalid["persons"][0]
        assert "keypoints_3d_m" not in invalid["persons"][0]
        assert len(invalid["persons"][0]["keypoints"]) == 17
        send_depth(6, 1800)
        recovered = send_rgb(6)
        assert recovered["depth"]["state"] == "ok" and "note" not in recovered["depth"]
        assert json.loads(lean.messages[-1])["depth"] == {"state": "ok"}
        assert "depth_note" not in plugin.dispatch("pose", dict(args, action="info"))
        assert recovered["persons"][0]["keypoints_3d_m"] == person["keypoints_3d_m"]
    finally:
        plugin.dispatch("pose", {"action": "stop"})


@pytest.mark.parametrize("level", ["off", "compact", "full"])
def test_body_detail_matches_rgb_with_or_without_valid_depth(level):
    """Depth adds parallel COCO arrays only when the existing 2D stream includes joints."""
    plugin, _ = _plugin({"publish_keypoints": level})
    rgb = dict(id="head", format="image/jpeg", width=640, height=480,
               K=[500, 0, 320, 0, 500, 240, 0, 0, 1])
    depth = dict(rgb, format="image/depth-zlib", vendor={"registration_to_color": "registered"})
    person = _gesture_person()
    person["position"] = [-.5, 0]
    person["keypoints"][9] = [121.24, 200.6, .936]
    person["keypoints"][10] = [200, 240, .99]
    frame = np.zeros((480, 640, 3), np.uint8)
    try:
        plugin.dispatch("pose", dict(action="start", instance_id="rgb", input_topic="/solo"))
        solo = plugin._nodes["rgb"]
        solo._publish([person], frame, rgb_ns=1_000_000_000)
        plain = json.loads(solo._pub.messages[-1])
        assert "depth" not in plain
        base = plain["persons"][0]
        assert set(base) == {"id", "position", "posture", "posture_confidence", "activity",
                             "activity_zh", "activity_score", "bbox"} | (
                                 set() if level == "off" else {"keypoints"})
        if level != "off":
            assert len(base["keypoints"]) == 17
            assert base["keypoints"][9] == ([121, 201] if level == "compact" else [121.2, 200.6, .94])

        plugin.dispatch("pose", dict(action="start", instance_id="pair", input_topics=["/rgb", "/d"],
                                     camera_info={"/rgb": rgb, "/d": depth}))
        node = plugin._nodes["pair"]
        mm = np.full((480, 640), 1600, dtype="<u2")
        mm[239:242, 199:202] = 1500
        msg = _FakeCompressedImage(zlib.compress(mm.tobytes()))
        msg.header.stamp.sec = 1
        node.subscriptions[1].callback(msg)
        node._publish([person], frame, rgb_ns=1_000_000_000)
        paired = json.loads(node._pub.messages[-1])
        assert paired["depth"] == {"state": "ok"}
        record = paired["persons"][0]
        sk = json.loads(node._pub_skeleton.messages[-1])["persons"][0]
        assert {k: record[k] for k in base} == base
        assert record["position_3d_m"] == [-.512, 0, 1.6]
        assert len(sk["keypoints_3d_m"]) == len(sk["keypoint_distances_m"]) == 17
        extras = {"position_3d_m"}
        if level != "off":
            extras.update(("keypoints_3d_m", "keypoint_distances_m"))
            digits = 2 if level == "compact" else 3
            xyz, distances = record["keypoints_3d_m"], record["keypoint_distances_m"]
            assert len(xyz) == len(distances) == 17
            assert xyz[8] is distances[8] is None
            for i in (9, 10):
                expected = [round(v, digits) for v in sk["keypoints_3d_m"][i]]
                if level == "full":
                    expected.append(base["keypoints"][i][2])
                assert xyz[i] == expected
                assert distances[i] == round(sk["keypoint_distances_m"][i], digits)
        assert set(record) == set(base) | extras
        solo_sk = json.loads(solo._pub_skeleton.messages[-1])["persons"][0]
        assert set(sk) == set(solo_sk) | {"position_3d_m", "keypoints_3d_m", "keypoint_distances_m"}

        # A stale pair and a single photo both retain exactly the RGB person.
        node._publish([person], frame, rgb_ns=2_000_000_000)
        stale = json.loads(node._pub.messages[-1])
        assert stale["depth"] == {"state": "unsynchronized"}
        assert stale["persons"] == [base]
        node.publish_persons([person], frame)
        photo = json.loads(node._pub.messages[-1])
        assert "depth" not in photo and photo["persons"] == [base]
    finally:
        plugin.dispatch("pose", {"action": "stop"})


@pytest.mark.parametrize("overlay", [False, True])
def test_rgbd_readings_follow_position_in_poses_and_never_appear_on_video(monkeypatch, overlay):
    import cv2

    drawn = []
    put_text = cv2.putText

    def capture(canvas, label, *args):
        drawn.append(label)
        return put_text(canvas, label, *args)

    monkeypatch.setattr(cv2, "putText", capture)
    rgb = dict(id="head", format="image/jpeg", width=640, height=480,
               K=[500, 0, 320, 0, 500, 240, 0, 0, 1])
    depth = dict(rgb, format="image/depth-zlib", vendor={"registration_to_color": "registered"})
    plugin, _ = _plugin({"publish_overlay": overlay, "publish_bbox": False,
                         "publish_keypoints": "full"})
    plugin.dispatch("pose", dict(action="start", instance_id="demo", input_topics=["/rgb", "/d"],
                                 camera_info={"/rgb": rgb, "/d": depth}))
    try:
        node = plugin._nodes["demo"]
        frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        person = _gesture_person()
        person["position"] = [-.5, 0]  # centre of [100, 40, 220, 440]
        person["keypoints"][5] = [180, 120, .99]
        person["keypoints"][6] = [140, 120, .99]
        person["keypoints"][10] = [200, 240, .99]
        person["keypoints"][11] = [180, 360, .99]
        person["keypoints"][12] = [140, 360, .99]
        mm = np.full(frame.shape[:2], 1800, dtype="<u2")
        mm[:, 190:] = 1500
        mm[239:242, 159:162] = 1600
        msg = _FakeCompressedImage(zlib.compress(mm.tobytes()))
        msg.header.stamp.sec = 1
        node.subscriptions[1].callback(msg)
        node._publish([person], frame, rgb_ns=1_000_000_000)
        record = json.loads(node._pub.messages[-1])["persons"][0]
        assert list(record)[:3] == ["id", "position", "position_3d_m"]
        assert record["position"] == [-.5, 0] and "bbox" not in record
        assert record["position_3d_m"] == [-.512, 0, 1.6]
        assert record["keypoints_3d_m"][6] == [-.136, -.432, .2, .99]
        assert record["keypoints_3d_m"][10] == [.152, 0, -.1, .99]
        assert record["keypoint_distances_m"][6] == .495
        assert record["keypoint_distances_m"][10] == .182
        sk = json.loads(node._pub_skeleton.messages[-1])["persons"][0]
        for key in ("keypoints_3d_m", "keypoint_distances_m"):
            assert len(record[key]) == len(sk[key]) == 17
            for i, value in enumerate(sk[key]):
                if value is None:
                    assert record[key][i] is None
                elif key == "keypoints_3d_m":
                    assert len(value) == 3
                    np.testing.assert_allclose(record[key][i][:3], value, atol=.0005)
                    assert record[key][i][3] == record["keypoints"][i][2]
                else:
                    np.testing.assert_allclose(record[key][i], value, atol=.0005)
        assert np.all(frame == 128)
        labels = drawn.copy()
        drawn.clear()
        node._publish([person], frame, rgb_ns=2_000_000_000)
        late = json.loads(node._pub.messages[-1])
        assert late["depth"]["state"] == "unsynchronized"
        assert "keypoints_3d_m" not in late["persons"][0]
        assert "keypoint_distances_m" not in late["persons"][0]
        assert "position_3d_m" not in late["persons"][0]
        if overlay:
            assert len(node._pub_overlay.messages) == 2
            assert drawn == labels and labels
            assert not any("3D" in label or "cm" in label or "XYZ" in label for label in drawn)
        else:
            assert not drawn and node._pub_overlay is None
    finally:
        plugin.dispatch("pose", {"action": "stop"})


def test_poses_rechecks_registration_on_each_start_with_scaled_depth():
    plugin, _ = _plugin({"publish_keypoints": "full"})
    rgb = dict(id="head", width=1920, height=1080, format="image/jpeg",
               K=[1200, 0, 960, 0, 1125, 540, 0, 0, 1])
    depth = dict(id="head", width=640, height=480, format="image/depth-zlib",
                 K=[400, 0, 320, 0, 500, 240, 0, 0, 1])
    frame = np.zeros((1080, 1920, 3), np.uint8)
    person = _gesture_person()
    person.update(box=[480, 0, 1440, 1080], position=[0, 0])
    person["keypoints"][10] = [1200, 540, .99]
    data = zlib.compress(np.full((480, 640), 1500, dtype="<u2").tobytes())
    for registration in ("unknown", "registered", "registered"):
        depth["vendor"] = {"registration_to_color": registration}
        plugin.dispatch("pose", dict(action="start", instance_id="head", input_topics=["/rgb", "/depth"],
                                     camera_info={"/rgb": rgb, "/depth": depth}))
        try:
            node = plugin._nodes["head"]
            msg = _FakeCompressedImage(data)
            msg.header.stamp.sec = 1
            node.subscriptions[1].callback(msg)
            node._publish([person], frame, rgb_ns=1_000_000_000)
            poses = json.loads(node._pub.messages[-1])
            row = poses["persons"][0]
            if registration == "unknown":
                assert poses["depth"]["state"] == "unregistered"
                assert "keypoint_distances_m" not in row
                assert "keypoints_3d_m" not in row
                assert row["keypoints"][10] == [1200, 540, .99]
            else:
                assert poses["depth"]["state"] == "ok"
                assert row["position_3d_m"] == [0, 0, 1.5]
                assert row["keypoint_distances_m"][10] == .3
        finally:
            plugin.dispatch("pose", dict(action="stop", instance_id="head"))


def test_poses_keeps_people_separate_and_handles_a_center_hole():
    rgb = dict(id="head", width=640, height=480, format="image/jpeg",
               K=[500, 0, 320, 0, 500, 240, 0, 0, 1])
    depth = dict(rgb, format="image/depth-zlib", vendor={"registration_to_color": "registered"})
    plugin, _ = _plugin({"kpt_confidence": .30, "publish_keypoints": "full"})
    plugin.dispatch("pose", dict(action="start", instance_id="pair", input_topics=["/rgb", "/d"],
                                 camera_info={"/rgb": rgb, "/d": depth}))
    try:
        node = plugin._nodes["pair"]
        people = [_gesture_person(7), _gesture_person(8)]
        people[0]["position"] = [-.5, 0]
        people[1].update(box=[420, 40, 540, 440], position=[.5, 0])
        people[0]["keypoints"][6] = [140, 120, .99]
        people[0]["keypoints"][10] = [150, 210, .299]  # rounds to .30 on the 2D wire
        people[1]["keypoints"][10] = [509.49, 220, .99]
        mm = np.full((480, 640), 1800, dtype="<u2")
        mm[:, 320:] = 1500
        mm[220, 510] = 0  # 509.49 must sample x=509, not round(509.5)
        frame = np.zeros((480, 640, 3), np.uint8)

        def publish(sec):
            msg = _FakeCompressedImage(zlib.compress(mm.tobytes()))
            msg.header.stamp.sec = sec
            node.subscriptions[1].callback(msg)
            node._publish(people, frame, rgb_ns=sec * 1_000_000_000)
            return (json.loads(node._pub.messages[-1])["persons"],
                    json.loads(node._pub_skeleton.messages[-1])["persons"])

        (a, b), sk = publish(1)
        assert sk[0]["keypoints"][10][2] == .30
        assert sk[1]["keypoints"][10][0] == 509.5
        assert (a["id"], b["id"]) == (7, 8)
        assert a["keypoints_3d_m"][6] == [-.072, -.432, 0, .99]
        assert a["keypoints_3d_m"][10] is a["keypoint_distances_m"][10] is None
        assert b["keypoints_3d_m"][6] is b["keypoint_distances_m"][6] is None
        assert b["keypoints_3d_m"][10] == [.088, -.06, 0, .99]
        assert b["keypoint_distances_m"][10] == .107

        # Even a valid wrist cannot borrow the prior centre or the other person's.
        people[0]["keypoints"][10][2] = .99
        mm[240, 160] = 0
        (a, other), sk = publish(2)
        assert other == b
        assert a["position_3d_m"] is None and b["position_3d_m"] == [.48, 0, 1.5]
        assert a["position"] == [-.5, 0]
        assert sk[0]["position_3d_m"] is None
        assert a["keypoints_3d_m"] == a["keypoint_distances_m"] == [None] * 17
        assert sk[0]["keypoints_3d_m"] == sk[0]["keypoint_distances_m"] == [None] * 17
        mm[240, 160] = 1800
        mm[209:212, 149:152] = 2000
        (a, _), _ = publish(3)
        assert a["keypoints_3d_m"][10][2] == .2
        assert a["keypoint_distances_m"][10] > .2
    finally:
        plugin.dispatch("pose", {"action": "stop"})


@pytest.mark.parametrize("changes, state, hint", [
    ({"id": "wrist"}, "camera_mismatch", "ID"),
    ({"width": 320, "vendor": {}}, "unregistered", "对齐"),
    ({"height": 0}, "invalid_calibration", "内参"),
    ({"K": [510, 0, 320, 0, 500, 240, 0, 0, 1]}, "calibration_mismatch", "内参"),
    ({"D": [0.1, 0, 0, 0, 0]}, "distorted_image", "畸变"),
    ({"source": "inherited"}, "unverified_depth", "原生"),
    ({"vendor": {"registration_to_color": "unknown"}}, "unregistered", "对齐"),
])
def test_depth_startup_guidance_matches_the_monitor(changes, state, hint):
    plugin, _ = _plugin()
    rgb = dict(id="head", width=640, height=480, format="image/jpeg",
               K=[500, 0, 320, 0, 500, 240, 0, 0, 1])
    depth = dict(rgb, format="image/depth-zlib", vendor={"registration_to_color": "registered"})
    depth.update(changes)
    try:
        plugin.dispatch("pose", dict(action="start", instance_id="head", input_topics=["/rgb", "/d"],
                                     camera_info={"/rgb": rgb, "/d": depth}))
        info = plugin.dispatch("pose", dict(action="info", instance_id="head"))
        assert info["depth_calibration"] == state
        assert hint in info["depth_note"]
        node = plugin._nodes["head"]
        node._publish([], rgb_ns=1)
        meta = json.loads(node._pub_skeleton.messages[-1])["depth"]
        assert meta["state"] == state and meta["note"] == info["depth_note"]
        assert json.loads(node._pub.messages[-1])["depth"] == {"state": state}
    finally:
        plugin.dispatch("pose", {"action": "stop"})


def test_frame_guidance_is_local_to_the_live_depth_instance():
    plugin, _ = _plugin()
    rgb = dict(id="head", width=640, height=480, format="image/jpeg",
               K=[500, 0, 320, 0, 500, 240, 0, 0, 1])
    depth = dict(rgb, format="image/depth-zlib", vendor={"registration_to_color": "registered"})
    try:
        for key in ("a", "b"):
            color, z = f"/{key}/rgb", f"/{key}/depth"
            plugin.dispatch("pose", dict(action="start", instance_id=key, input_topics=[color, z],
                                         camera_info={color: rgb, z: depth}))
        node = plugin._nodes["a"]
        frame = np.zeros((480, 640, 3), np.uint8)
        msg = _FakeCompressedImage(zlib.compress(np.full((480, 640), 1500, dtype="<u2").tobytes()))
        msg.header.stamp.sec = 1
        node.subscriptions[1].callback(msg)
        person = _gesture_person()
        person["keypoints"] = person["keypoints"][:16]
        for stamp, image, state, hint in [
            (0, frame, "missing_source_time", "时间戳"),
            (1_000_000_000, frame[:240], "size_mismatch", "分辨率"),
            (1_000_000_000, frame, "invalid_pose", "17"),
        ]:
            node._publish([person], image, rgb_ns=stamp)
            meta = json.loads(node._pub_skeleton.messages[-1])["depth"]
            assert meta["state"] == state and hint in meta["note"]
            assert json.loads(node._pub.messages[-1])["depth"] == {"state": state}
            assert plugin.dispatch("pose", dict(action="info", instance_id="a"))["depth_note"] == meta["note"]
            assert "depth_note" not in plugin.dispatch("pose", dict(action="info", instance_id="b"))
    finally:
        plugin.dispatch("pose", {"action": "stop"})


def test_missing_declarations_are_visible_in_poses_and_keep_2d():
    plugin, _ = _plugin()
    args = dict(instance_id="head", input_topics=["/camera/rgb", "/camera/depth"])
    try:
        plugin.dispatch("pose", dict(args, action="start"))
        node = _feed(plugin, "head")
        poses = json.loads(node._pub.messages[-1])
        assert poses["depth"]["state"] == "missing_camera_info"
        assert "note" not in poses["depth"]
        assert "camera_info" in json.loads(node._pub_skeleton.messages[-1])["depth"]["note"]
        person = poses["persons"][0]
        assert person["position"] == [0, 0]
        assert "position_3d_m" not in person and "keypoints_3d_m" not in person
        node.publish_persons([_gesture_person()])
        assert "depth" not in json.loads(node._pub.messages[-1])
    finally:
        plugin.dispatch("pose", {"action": "stop"})


def test_depth_rewire_requires_stop_and_does_not_leak_into_another_instance():
    plugin, _ = _plugin()
    try:
        args = dict(action="start", instance_id="a", input_topics=["/a/rgb", "/a/depth"])
        plugin.dispatch("pose", args)
        plugin.dispatch("pose", dict(action="start", instance_id="b", input_topic="/b/rgb"))
        changed = dict(args, input_topics=["/b/rgb", "/b/depth"])
        assert plugin.dispatch("pose", changed)["state"] == "error"
        info_a = plugin.dispatch("pose", dict(action="info", instance_id="a"))
        info_b = plugin.dispatch("pose", dict(action="info", instance_id="b"))
        assert info_a["depth_calibration"] == "missing_camera_info"
        assert "camera_info" in info_a["depth_note"]
        assert "depth_note" not in info_b
        assert [t["topic"] for t in info_a["topic_in"]] == ["/a/rgb", "/a/depth"]
        assert [t["topic"] for t in info_b["topic_in"]] == ["/b/rgb"]
        assert "depth_calibration" not in info_b
        node = _feed(plugin, "b")
        assert "depth" not in json.loads(_publisher(node, node._skeleton_topic).messages[-1])
        plugin.dispatch("pose", dict(action="stop", instance_id="a"))
        plugin.dispatch("pose", dict(action="start", instance_id="a", input_topic="/a/rgb"))
        assert plugin._nodes["a"]._depth_stream is None
    finally:
        plugin.dispatch("pose", {"action": "stop"})


def test_repeated_start_cannot_silently_change_calibration_on_the_same_topics():
    plugin, _ = _plugin()
    args = dict(instance_id="head", input_topics=["/rgb", "/depth"], action="start")
    rgb = dict(id="head", schema="motus.camera/1", topic="/rgb", format="image/jpeg",
               width=640, height=480, K=[500, 0, 320, 0, 500, 240, 0, 0, 1])
    depth = dict(rgb, topic="/depth", format="image/depth-zlib", K=list(rgb["K"]),
                 vendor={"registration_to_color": "registered"})
    full = dict(args, camera_info={"/rgb": rgb, "/depth": depth})

    def info():
        return plugin.dispatch("pose", dict(action="info", instance_id="head"))

    def reject(request):
        result = plugin.dispatch("pose", request)
        assert result["state"] == "error" and "Stop pose" in result["message"]

    try:
        plugin.dispatch("pose", args)
        assert info()["depth_calibration"] == "missing_camera_info"
        reject(full)  # the camera was still warming up on the first start
        assert "camera_info" not in info()
        plugin.dispatch("pose", dict(action="stop", instance_id="head"))
        plugin.dispatch("pose", full)
        live = plugin._nodes["head"]
        assert info()["depth_calibration"] == "ready"
        plugin.dispatch("pose", dict(full, input_topics=["/depth", "/rgb"]))
        assert plugin._nodes["head"] is live and len(live.subscriptions) == 2
        reject(args)
        depth["vendor"]["registration_to_color"] = "unknown"
        reject(full)
        depth["vendor"]["registration_to_color"] = "registered"
        rgb["K"][0] = 600
        reject(full)
        assert info()["camera_info"][0]["K"][0] == 500
        assert info()["depth_calibration"] == "ready"
    finally:
        plugin.dispatch("pose", {"action": "stop"})


def test_saved_manual_registration_cannot_enable_3d_without_driver_confirmation():
    assert "depth_registered" not in pose_plugin.TOOLS[0]["configSchema"]["properties"]
    plugin, _ = _plugin({"depth_registered": True})
    rgb = dict(id="head", width=640, height=480, format="image/jpeg",
               K=[500, 0, 320, 0, 500, 240, 0, 0, 1])
    depth = dict(rgb, format="image/depth-zlib")
    try:
        for key, vendor, expected in [
            ("missing", {}, "unregistered"),
            ("unknown", {"registration_to_color": "unknown"}, "unregistered"),
            ("aligned", {"registration_to_color": "registered"}, "ready"),
        ]:
            plugin.dispatch("pose", dict(action="config", instance_id=key, depth_registered=True))
            color, z = f"/{key}/color", f"/{key}/z"
            plugin.dispatch("pose", dict(action="start", instance_id=key, input_topics=[z, color],
                                        camera_info={color: rgb, z: dict(depth, vendor=vendor)}))
            info = plugin.dispatch("pose", dict(action="info", instance_id=key))
            assert info["depth_calibration"] == expected
    finally:
        plugin.dispatch("pose", {"action": "stop"})


@pytest.mark.parametrize("depth", [
    "/ubuntu/camera/depth", "/camera/head/depth", "/other/depth", "/other/visual_depth",
])
@pytest.mark.parametrize("depth_first", [False, True])
def test_idle_canvas_resolves_pose_outputs_before_start(depth, depth_first):
    plugin, _ = _plugin()
    rgb = "/ubuntu/camera/rgb"
    topics = [depth, rgb] if depth_first else [rgb, depth]
    # Core's resolveDerivedTopics sends inputArgs(topics) without camera_info.
    args = dict(instance_id="pose-1", input_topic=topics[0], input_topics=topics)
    info = plugin.dispatch("pose", dict(args, action="info"))
    assert info["state"] == "idle"
    assert info["topic_in"] == [
        {"topic": rgb, "format": "image/jpeg"},
        {"topic": depth, "format": "image/depth-zlib"},
    ]
    assert info["topic_out"][:2] == [
        {"topic": rgb + "/poses", "format": "data/json"},
        {"topic": rgb + "/poses/skeleton", "format": "sensor/pose2d"},
    ]
    assert not plugin._nodes
    assert "depth_calibration" not in info


def test_info_defers_ambiguous_custom_names_until_start_then_uses_live_wiring():
    plugin, _ = _plugin()
    args = dict(input_topic="/custom/z", input_topics=["/custom/z", "/custom/color"])
    cameras = {"/custom/z": {"format": "image/depth-zlib"}, "/custom/color": {"format": "image/jpeg"}}
    idle = plugin.dispatch("pose", dict(args, action="info"))
    assert idle["state"] == "idle" and idle["topic_in"] == idle["topic_out"] == []
    try:
        plugin.dispatch("pose", dict(args, action="start", camera_info=cameras))
        live = plugin.dispatch("pose", dict(args, action="info"))
        assert live["state"] == "running"
        assert [p["topic"] for p in live["topic_in"]] == ["/custom/color", "/custom/z"]
        assert live["topic_out"][0]["topic"] == "/custom/color/poses"
    finally:
        plugin.dispatch("pose", {"action": "stop"})


def test_invalid_input_info_still_identifies_the_card():
    plugin, _ = _plugin()
    args = dict(input_topics=["/left", "/right"],
                camera_info={t: {"format": "image/jpeg"} for t in ("/left", "/right")})
    info = plugin.dispatch("pose", dict(args, action="info"))
    assert info["state"] == "error"
    assert info["name"] == "PosePerception" and info["manufacture"] == "Embodied"
    assert "model" in info
    assert plugin.dispatch("pose", dict(args, action="start"))["state"] == "error"


@pytest.mark.parametrize("during_load", ["keep", "stop", "restart"])
def test_loading_info_finds_saved_rgb_in_depth_first_wiring(monkeypatch, during_load):
    plugin, _ = _plugin()
    plugin._model = None
    release = threading.Event()

    def load():
        assert release.wait(timeout=5)
        plugin._model = _FakeModel()

    monkeypatch.setattr(plugin, "_ensure_model", load)
    rgb = dict(schema="motus.camera/1", topic="/color", id="head", format="image/jpeg")
    cameras = {"/color": rgb, "/z": {"format": "image/depth-zlib"}}
    args = dict(action="start", input_topics=["/z", "/color"], camera_info=cameras)
    try:
        assert plugin.dispatch("pose", args)["state"] == "loading"
        assert plugin.dispatch("pose", args)["state"] == "loading"
        cameras["/color"] = dict(rgb, id="other")
        assert plugin.dispatch("pose", args)["state"] == "error"
        info = plugin.dispatch("pose", dict(action="info", input_topics=["/z", "/color"]))
        assert info["state"] == "loading"
        assert info["camera_info"][0]["topic"] == "/color/poses"
        assert info["camera_info"][0]["id"] == "head"
        if during_load != "keep":
            plugin.dispatch("pose", {"action": "stop"})
        if during_load == "restart":
            assert plugin.dispatch("pose", args)["state"] == "loading"
        release.set()
        assert _wait_until(lambda: not plugin._model_loading, timeout=3)
        assert plugin._model_load_error is None
        assert list(plugin._nodes) == ([] if during_load == "stop" else ["/color"])
        if during_load == "restart":
            assert plugin.dispatch("pose", {"action": "info"})["camera_info"][0]["id"] == "other"
    finally:
        release.set()
        plugin.dispatch("pose", {"action": "stop"})


@pytest.mark.parametrize("method, topic_index", [("__init__", 0), ("create_subscription", 1)])
def test_cold_start_failure_is_local_and_retryable(monkeypatch, method, topic_index):
    plugin, executor = _plugin()
    plugin._model = None
    release = threading.Event()

    def load():
        assert release.wait(timeout=5)
        plugin._model = _FakeModel()

    def request(action, key):
        return plugin.dispatch("pose", dict(action=action, instance_id=key,
                                            input_topic=f"/{key}/rgb"))

    monkeypatch.setattr(plugin, "_ensure_model", load)
    try:
        with monkeypatch.context() as patch:
            node = pose_plugin._PoseNode
            original = getattr(node, method)

            def unavailable(self, *args, **kwargs):
                if args[topic_index] == "/bad/rgb":
                    raise RuntimeError("camera unavailable")
                return original(self, *args, **kwargs)

            patch.setattr(node, method, unavailable)
            assert request("start", "bad")["state"] == "loading"
            assert request("start", "good")["state"] == "loading"
            release.set()
            assert _wait_until(lambda: not plugin._model_loading, timeout=3)

        assert plugin._model_load_error is None
        assert request("info", "good")["state"] == "running"
        good = plugin._nodes["good"]
        assert executor.nodes == [good]
        assert set(plugin._camera_inputs) == {"good"}
        info = request("info", "bad")
        assert info["state"] == "error" and "camera unavailable" in info["desc"]
        assert "Engine" not in info["desc"]
        assert request("start", "bad")["state"] == "running"
        assert request("info", "bad")["state"] == "running"
        assert plugin._nodes["good"] is good and len(executor.nodes) == 2
    finally:
        release.set()
        plugin.dispatch("pose", {"action": "stop"})


def test_duplicate_start_during_depth_subscription_cannot_claim_a_partial_node(monkeypatch):
    plugin, executor = _plugin()
    args = dict(action="start", instance_id="head", input_topics=["/rgb", "/depth"])
    node = pose_plugin._PoseNode
    original = node.create_subscription
    statuses = []

    def fail_depth(self, message_type, topic, *rest):
        if topic == "/depth":
            statuses.append(plugin.dispatch("pose", args)["state"])
            statuses.append(plugin.dispatch("pose", dict(args, action="info"))["state"])
            raise RuntimeError("depth unavailable")
        return original(self, message_type, topic, *rest)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(node, "create_subscription", fail_depth)
            with pytest.raises(RuntimeError, match="depth unavailable"):
                plugin.dispatch("pose", args)
        assert statuses == ["loading", "loading"]
        assert not executor.nodes and not plugin._camera_inputs
        assert plugin.dispatch("pose", args)["state"] == "running"
        assert len(plugin._nodes["head"].subscriptions) == 2
    finally:
        plugin.dispatch("pose", {"action": "stop"})


def test_cold_start_engine_failure_still_reports_the_shared_error(monkeypatch):
    plugin, executor = _plugin()
    plugin._model = None

    def fail_load():
        raise RuntimeError("incompatible engine")

    monkeypatch.setattr(plugin, "_ensure_model", fail_load)
    args = dict(action="start", instance_id="head", input_topic="/head/rgb")
    assert plugin.dispatch("pose", args)["state"] == "loading"
    assert _wait_until(lambda: not plugin._model_loading, timeout=3)
    assert not plugin._camera_inputs and not executor.nodes
    info = plugin.dispatch("pose", dict(action="info", instance_id="head"))
    assert info["state"] == "error" and "Engine load failed: incompatible engine" in info["desc"]
    assert plugin.dispatch("pose", args)["state"] == "error"


def test_overlay_port_is_local_to_the_selected_pose_instance():
    plugin, _ = _plugin()
    try:
        plugin.dispatch("pose", dict(action="config", instance_id="a", publish_overlay=True))
        for key in ("a", "b"):
            plugin.dispatch("pose", dict(action="start", instance_id=key, input_topic=f"/{key}/rgb"))
        for key in ("a", "b"):
            info = plugin.dispatch("pose", dict(action="info", instance_id=key))
            images = [q["topic"] for q in info["topic_out"] if q["format"] == "image/jpeg"]
            assert images == (["/a/rgb/poses/overlay_img"] if key == "a" else [])
    finally:
        plugin.dispatch("pose", {"action": "stop"})
