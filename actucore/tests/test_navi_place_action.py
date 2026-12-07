"""Saved-place actions through the card's ROS bindings, ACP and command publisher."""

import base64
import json
import time
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from test_navi_card import _FakeNode, _card, _descriptor
from plugins.navi import plugin


@pytest.fixture
def place_card(monkeypatch, request):
    now = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: now[0])
    card = _card(view_hz=0)
    node = _FakeNode()
    packets, completions = [], []

    class Publisher:
        fail = False

        def publish(self, msg):
            if self.fail:
                raise RuntimeError("send failure")
            packets.append(json.loads(msg.data))

    publisher = Publisher()

    def open_publisher():
        card._node = node
        card._publisher = publisher

    monkeypatch.setattr(card, "_open_publisher", open_publisher)
    monkeypatch.setattr(card, "_post_acp", lambda *args: completions.append(args))
    topics = ["/cam/visual_depth", "/slam/scene", "/slam/localization"]
    profile = getattr(request, "param", None)
    if profile == "vop":
        topics.append("/cam/objects")
    descriptor = _descriptor(footprint={"half_length": .45, "half_width": .30}) if profile == "door" else _descriptor()
    reply = card.dispatch("navi", {"action": "start", "input_topics": topics,
                                  "input_bindings": {topics[1]: "data/navigation-map",
                                                     topics[2]: "state/map-pose"},
                                  "control_interface": descriptor})
    assert reply["state"] == "running", reply
    subs = {t: (cb, qos) for _, t, cb, qos in node.subscription_details}
    assert subs[topics[1]][1].reliability == "reliable"
    assert subs[topics[1]][1].durability == "transient_local"
    assert subs[topics[1]][1].depth == 1
    assert subs[topics[2]][1].reliability == "reliable"
    assert subs[topics[2]][1].durability == "volatile"
    assert subs[topics[0]][1].reliability == "best_effort"

    def send(which, payload):
        subs[topics[which]][0](SimpleNamespace(data=json.dumps(payload)))

    def grid(**updates):
        send(1, dict({"schema": "motus.navigation_map/1", "map_id": "office",
                      "revision": 1, "segment_id": "floor", "frame_id": "map", "width": 80, "height": 60,
                      "resolution_m": .1, "origin": {"x": -2., "y": -3., "yaw": 0.},
                      "cells": base64.b64encode(zlib.compress(bytes(4800))).decode(),
                      "places": [{"name": "前台", "x": 3., "y": 0.}]}, **updates))

    def pose(**updates):
        stamp = int(now[0] * 1000)
        send(2, dict({"schema": "motus.map_pose/1", "map_id": "office", "revision": 1,
                      "segment_id": "floor", "frame_id": "map", "stamp_ms": stamp, "last_match_stamp_ms": stamp,
                      "x": 0., "y": 0., "yaw": 0., "status": "localized"}, **updates))

    def depth(distance=4.):
        card._set_depth_map(np.full((60, 80), distance), source_ms=int(now[0] * 1000))

    def start():
        return card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "前台"})

    return SimpleNamespace(card=card, now=now, grid=grid, pose=pose, depth=depth,
                           packets=packets, completions=completions, start=start,
                           publisher=publisher)


def test_place_requires_map_pose_full_depth_and_exact_tag(place_card):
    s = place_card
    assert s.start()["state"] == "error"
    s.grid()
    assert s.start()["state"] == "error"
    s.pose()
    assert s.start()["state"] == "error"
    s.depth()
    assert s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "前"})["state"] == "error"
    assert s.start()["action_id"]
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0
    assert s.packets[-1]["obs_stamp_ms"] == 1000000
    assert s.card.dispatch("navi", {"action": "navigate_to", "target": "person"})["state"] == "error"


@pytest.mark.parametrize("change", ["stale_pose", "lost", "revision", "stale_depth", "blocked"])
def test_place_brakes_through_sender_on_loss_or_obstruction(place_card, change):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    assert s.start()["action_id"]
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0
    s.now[0] += .9
    if change != "stale_pose":
        s.pose(status="lost" if change == "lost" else "localized")
    if change == "revision":
        s.grid(revision=2)
    if change != "stale_depth":
        s.depth(.12 if change == "blocked" else 4.)
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    assert s.card._last_decision.status != "arrived"
    if change == "revision":
        assert s.card._last_decision.status == "failed"


def test_place_cancel_pause_and_arrival_confirm_zero_on_wire(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    first = s.start()["action_id"]
    s.card._tick()
    s.card.dispatch("navi", {"action": "pause"})
    assert s.packets[-1]["values"] == [0.] * 6
    s.card.dispatch("navi", {"action": "resume"})
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0
    s.card.dispatch("navi", {"action": "stop_navigation"})
    assert s.packets[-1]["values"] == [0.] * 6
    second = s.start()["action_id"]
    s.now[0] += .1
    s.pose(x=3.)
    s.depth()
    s.publisher.fail = True
    s.card._tick()
    assert s.card._last_decision.status != "arrived"
    s.publisher.fail = False
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    assert s.card._last_decision.status == "arrived"
    for _ in range(50):
        if len(s.completions) == 2:
            break
        time.sleep(.001)
    assert [(i, status) for i, status, _ in s.completions] == [(first, "failed"), (second, "completed")]


def test_follows_saved_route_around_wall_with_only_depth_and_pose(place_card):
    import math

    s = place_card
    # Wall between the base (0, 0) and the marker (3, 0). Travel round its top.
    cells = np.zeros((60, 80), dtype=np.int8)
    cells[:38, 34:37] = 100
    s.grid(cells=base64.b64encode(zlib.compress(cells.tobytes())).decode())
    x, y, yaw = 0., 0., 0.
    s.pose()
    s.depth()
    assert s.start()["action_id"]
    positions = []
    for _ in range(1000):
        s.card._tick()
        if s.card._last_decision.status == "arrived":
            break
        vx, vy, *_, wz = s.packets[-1]["values"]
        x += .1 * (vx * math.cos(yaw) - vy * math.sin(yaw))
        y += .1 * (vx * math.sin(yaw) + vy * math.cos(yaw))
        yaw += .1 * wz
        positions.append((x, y))
        s.now[0] += .1
        s.pose(x=x, y=y, yaw=yaw)
        s.depth()
    assert s.card._last_decision.status == "arrived", (x, y, yaw, s.card._last_decision)
    assert s.packets[-1]["values"] == [0.] * 6
    assert math.hypot(x - 3., y) <= .20
    assert max(y for x, y in positions) > .8


@pytest.mark.parametrize("updates", [
    {"map_id": "other"}, {"frame_id": "odom"}, {"revision": True}, {"segment_id": "other"},
    {"x": float("nan")}, {"yaw": True}, {"stamp_ms": 1001000}, {"last_match_stamp_ms": 1001000},
])
def test_invalid_pose_vetoes_motion(place_card, updates):
    s = place_card
    s.grid()
    s.depth()
    s.pose()
    assert s.start()["action_id"]
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0
    s.now[0] += .05
    s.pose(**updates)
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    assert s.card._last_decision.status == "blind"


def test_loss_brakes_and_old_pose_cannot_clear_it(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    assert s.start()["action_id"]
    s.card._tick()
    s.now[0] += .05
    s.pose(status="lost", stamp_ms=0)
    assert s.packets[-1]["values"] == [0.] * 6
    s.pose(stamp_ms=1000000, last_match_stamp_ms=1000000)
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    s.pose()
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0


def test_failed_pause_brake_retries_before_resumed_navigation(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    s.start()
    s.card._tick()
    s.publisher.fail = True
    s.card.dispatch("navi", {"action": "pause"})
    assert s.card._state.pending_stop is not None
    s.publisher.fail = False
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    count = len(s.packets)
    s.card._tick()
    assert len(s.packets) == count
    s.card.dispatch("navi", {"action": "resume"})
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0


def test_map_deselection_and_tag_removal_are_terminal(place_card):
    s = place_card
    for removed in ({"available": False}, {"places": []}):
        s.grid()
        s.now[0] += .1
        s.pose()
        s.depth()
        assert s.start()["action_id"]
        s.card._tick()
        s.grid(**removed)
        assert s.packets[-1]["values"] == [0.] * 6
        s.grid()
        s.card._tick()
        assert s.card._last_decision.status == "failed"
        assert s.packets[-1]["values"] == [0.] * 6


@pytest.mark.parametrize("place_card", ["vop"], indirect=True)
def test_visual_and_place_actions_share_base_and_complete_old_action(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    visual = s.card.dispatch("navi", {"action": "navigate_to", "target": "person"})["action_id"]
    first_place = s.start()["action_id"]
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0
    s.card.dispatch("navi", {"action": "navigate_to", "target": "chair"})
    assert s.packets[-1]["values"] == [0.] * 6
    assert s.card._info()["place_route"] is None
    assert s.card._info()["target"] == "chair"
    for _ in range(50):
        if len(s.completions) == 2:
            break
        time.sleep(.001)
    assert {(i, outcome) for i, outcome, _ in s.completions} == {(visual, "failed"), (first_place, "failed")}


def test_future_pose_never_becomes_fresh_without_a_new_sample(place_card):
    s = place_card
    s.grid()
    s.pose(stamp_ms=1000200, last_match_stamp_ms=1000200)
    s.now[0] += .25
    s.depth()
    assert s.start()["state"] == "error"


def test_failed_arrival_brake_never_confirms_after_pose_loss(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    s.start()
    s.card._tick()
    s.now[0] += .1
    s.pose(x=3.)
    s.publisher.fail = True
    s.card._tick()
    s.pose(status="lost", stamp_ms=0)
    s.publisher.fail = False
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    assert s.card._last_decision.status == "blind"
    assert not s.completions


@pytest.mark.parametrize("cancel_first, recover", [(False, True), (True, False)])
def test_whole_card_stop_drains_zero_or_original_deadline(place_card, monkeypatch, cancel_first, recover):
    import threading

    s = place_card
    s.grid()
    s.pose()
    s.depth()
    s.start()
    s.card._tick()
    motion = s.packets[-1]
    assert motion["values"][0] > 0
    deadline = (motion["stamp_ms"] + motion["ttl_ms"]) / 1000.
    s.now[0] += .02
    node = s.card._node
    s.publisher.fail = True
    if cancel_first:
        s.card.dispatch("navi", {"action": "stop_navigation"})
    entered, release = threading.Event(), threading.Event()

    def wait_for_retry(dt):
        entered.set()
        assert release.wait(2)
        s.now[0] += dt

    monkeypatch.setattr(plugin.time, "sleep", wait_for_retry)
    monkeypatch.setattr(plugin.time, "monotonic", lambda: s.now[0] - 950.)
    result = []
    thread = threading.Thread(target=lambda: result.append(s.card.dispatch("navi", {"action": "stop"})))
    thread.start()
    try:
        assert entered.wait(1), "destroyed the publisher immediately after the failed brake"
        assert s.card._node is node and not node.destroyed
        assert s.card._publisher is s.publisher
        assert s.card._published_until_s == deadline
        assert s.card.dispatch("navi", {"action": "info"})["state"] == "stopping"
        assert s.card.dispatch("navi", {"action": "start"})["state"] == "error"
        assert s.card.dispatch("navi", {"action": "stop"})["state"] == "stopping"
        assert s.start()["state"] == "error"
        s.card._tick()
        assert s.packets == [motion]
        s.publisher.fail = not recover
    finally:
        release.set()
        thread.join(2)
    assert result == [{"state": "stopped"}]
    assert node.destroyed and s.card._publisher is None
    if recover:
        assert s.now[0] < deadline
        assert [m["values"] for m in s.packets] == [motion["values"], [0.] * 6]
    else:
        assert s.now[0] == pytest.approx(deadline)
        assert s.packets == [motion]


@pytest.mark.parametrize("place_card", ["door"], indirect=True)
def test_place_passes_straight_door_with_declared_rectangular_chassis(place_card):
    import math

    s = place_card
    resolution = .05
    origin_x, origin_y = -2., -2.
    cells = np.zeros((80, 140), dtype=np.int8)
    # A 0.9-m gap in a wall spans y=[-.45,.45]. A forward-facing 0.9 x 0.6-m
    # chassis fits, but cannot rotate freely between these door jambs.
    cells[:31, 68:74] = cells[49:, 68:74] = 100
    s.grid(cells=base64.b64encode(zlib.compress(cells.tobytes())).decode(),
           width=140, height=80, resolution_m=resolution, origin={"x": origin_x, "y": origin_y, "yaw": 0.})
    x = y = yaw = 0.
    forward = np.arange(.05, 4.01, .025)[:, None]
    right = forward * np.linspace(-math.tan(s.card._config.half_fov_rad),
                                   math.tan(s.card._config.half_fov_rad), 80)
    for tick in range(300):
        s.pose(x=x, y=y, yaw=yaw)
        px = x + forward * math.cos(yaw) + right * math.sin(yaw)
        py = y + forward * math.sin(yaw) - right * math.cos(yaw)
        # Project the wall and its reveal into a synthetic forward metric depth image.
        hits = (px >= 1.4) & (px < 1.7) & (np.abs(py) >= .45)
        scan = np.min(np.where(hits, forward, 4.), axis=0)
        s.card._set_depth_map(np.broadcast_to(scan, (60, 80)), source_ms=int(s.now[0] * 1000))
        if tick == 0:
            reply = s.start()
            assert reply.get("action_id"), reply
        s.card._tick()
        if s.card._last_decision.status == "arrived":
            break
        vx, vy, *_, wz = s.packets[-1]["values"]
        x += .1 * (vx * math.cos(yaw) - vy * math.sin(yaw))
        y += .1 * (vx * math.sin(yaw) + vy * math.cos(yaw))
        yaw += .1 * wz
        if 1.4 <= x <= 1.7:
            assert abs(y) + .45 * abs(math.sin(yaw)) + .30 * abs(math.cos(yaw)) < .45
        s.now[0] += .1
    assert s.card._last_decision.status == "arrived", (x, y, s.card._last_decision)
    assert s.packets[-1]["values"] == [0.] * 6
    assert math.hypot(3. - x, y) <= .20


def test_whole_card_stop_publishes_even_when_observation_pipeline_fails(place_card, monkeypatch):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    s.start()
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0

    def broken_observation():
        raise RuntimeError("sensor unavailable")

    monkeypatch.setattr(s.card, "observation", broken_observation)
    assert s.card.dispatch("navi", {"action": "stop"}) == {"state": "stopped"}
    assert s.packets[-1]["values"] == [0.] * 6


@pytest.mark.parametrize("place_card", ["door"], indirect=True)
def test_real_depth_pivot_vetoed_with_rear_corner_inside_doorway(place_card, monkeypatch):
    s = place_card
    cells = np.zeros((80, 140), dtype=np.int8)
    cells[:31, 56:84] = cells[49:, 56:84] = 100
    s.grid(cells=base64.b64encode(zlib.compress(cells.tobytes())).decode(),
           width=140, height=80, resolution_m=.05, origin={"x": -2., "y": -2., "yaw": 0.},
           places=[{"name": "前台", "x": 3., "y": .10}])
    s.pose(x=1.55, y=.10)
    depth = np.full((60, 80), 4.)
    depth[:, :36] = .48  # New obstruction on the left, steering requests a right pivot.
    s.card._set_depth_map(depth, source_ms=int(s.now[0] * 1000))
    reply = s.start()
    assert reply.get("action_id"), reply
    local = []
    decide = plugin.policy_mod.decide_command

    def record(**kwargs):
        result = decide(**kwargs)
        local.append((result.values[5], result.checked_pivot_wz))
        return result

    monkeypatch.setattr(plugin.policy_mod, "decide_command", record)
    s.card._tick()
    assert local[0][0] < 0. and local[0][1] < 0.
    assert s.packets[-1]["values"] == [0.] * 6
