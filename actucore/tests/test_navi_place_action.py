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
    topics = ["/cam/visual_depth", "/slam/scene"]
    profile = getattr(request, "param", None)
    if profile == "vop":
        topics.append("/cam/objects")
    if profile in ("door", "door_gait"):
        topics.append("/base/state/odom")
    descriptor = _descriptor()
    if profile in ("door", "door_gait", "slow"):
        descriptor["footprint"] = {"half_length": .45, "half_width": .30}
    if profile == "door_gait":
        descriptor["limits"]["min_magnitude"] = [0.] * 6
        descriptor["limits"]["min_magnitude_moving"] = [0.] * 5 + [.7]
    if profile == "slow":
        descriptor["rate"] = {"expected_hz": 1}
    if profile == "step_limits":
        descriptor["footprint"] = {"half_width": .30, "half_length": .30, "source": "estimate"}
        descriptor["rate"]["watchdog_ms"] = 500
        descriptor["limits"].update(lower=[-.5, 0., 0., 0., 0., -1.],
                                    upper=[.5, 0., 0., 0., 0., 1.],
                                    max_delta_per_step=[.03, 1e-6, 1e-6, 1e-6, 1e-6, .1],
                                    zero_immediate=True)
    if profile == "missing_half_length":
        descriptor["footprint"] = {"half_width": .30, "source": "estimate"}
    reply = card.dispatch("navi", {"action": "start", "input_topics": topics,
                                  "input_bindings": {topics[1]: "data/navigation-map"},
                                  "control_interface": descriptor})
    assert reply["state"] == "running", reply
    subs = {t: (cb, qos) for _, t, cb, qos in node.subscription_details}
    assert subs[topics[1]][1].reliability == "reliable"
    assert subs[topics[1]][1].durability == "transient_local"
    assert subs[topics[1]][1].depth == 8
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
        send(1, dict({"schema": "motus.map_pose/1", "map_id": "office", "revision": 1,
                      "segment_id": "floor", "frame_id": "map", "stamp_ms": stamp, "last_match_stamp_ms": stamp,
                      "x": 0., "y": 0., "yaw": 0., "status": "localized"}, **updates))

    def depth(distance=4.):
        stamp = int(now[0] * 1000)
        header = SimpleNamespace(stamp=SimpleNamespace(sec=stamp // 1000, nanosec=stamp % 1000 * 10**6))
        row_mm = np.rint(np.broadcast_to(distance, (80,)) * 1000).astype("<u2")
        raw = np.repeat(row_mm, 8).tobytes() * 480
        subs[topics[0]][0](SimpleNamespace(header=header, data=zlib.compress(raw)))

    def odom(vx):
        send(topics.index("/base/state/odom"), {"schema": "motus.odom/1", "frame": "body",
                                               "twist": [vx, 0., 0., 0., 0., 0.]})

    def start():
        return card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "前台"})

    return SimpleNamespace(card=card, now=now, grid=grid, pose=pose, depth=depth,
                           packets=packets, completions=completions, start=start, odom=odom,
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


@pytest.mark.parametrize("loss_stamp", [0, 1000050])
def test_loss_requires_new_geometric_match_even_with_fresh_odom(place_card, loss_stamp):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    action = s.start()["action_id"]
    s.card._tick()
    s.now[0] += .05
    s.pose(status="lost", stamp_ms=loss_stamp)
    assert s.packets[-1]["values"] == [0.] * 6
    s.now[0] += .05
    # Delayed odometry extrapolated from a scan before the loss.
    s.pose(x=3., last_match_stamp_ms=1000020)
    s.card._tick()
    assert s.card._last_decision.status == "blind"
    assert not s.completions
    s.now[0] += .02
    s.pose()
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0
    assert s.card._acp_action_id == action


def test_duplicate_pose_after_unstamped_reset_cannot_clear_brake(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    s.start()
    s.card._tick()
    s.pose(status="lost", stamp_ms=0)
    assert s.packets[-1]["values"] == [0.] * 6
    s.pose()
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    s.now[0] += .01
    s.pose()
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0


def test_failed_loss_brake_sent_before_reacquired_motion(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    action = s.start()["action_id"]
    s.card._tick()
    s.publisher.fail = True
    s.now[0] += .05
    s.pose(status="lost")
    assert len(s.packets) == 1 and s.packets[-1]["values"][0] > 0
    s.publisher.fail = False
    s.now[0] += .05
    s.pose()
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0
    assert s.card._acp_action_id == action


def test_reordered_loss_and_same_odom_stamp_after_new_match(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    s.start()
    s.card._tick()
    s.now[0] += .20
    # The odometry is newer than the most recently matched scan.
    s.pose(last_match_stamp_ms=1000100)
    s.pose(status="lost", stamp_ms=1000120)
    assert s.packets[-1]["values"] == [0.] * 6
    s.pose(last_match_stamp_ms=1000150)
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0
    count = len(s.packets)
    s.pose(status="lost", stamp_ms=1000120)
    assert len(s.packets) == count
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0


def test_expired_geometry_cannot_complete_action_at_goal(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    action = s.start()["action_id"]
    s.card._tick()
    s.now[0] += (max(15000, s.card._config.max_obs_age_ms) + 10) / 1000.
    s.depth()
    s.pose(x=3., last_match_stamp_ms=1000000)
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    assert s.card._last_decision.status == "blind"
    assert s.card._acp_action_id == action


def test_long_loss_keeps_action_pending(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    action = s.start()["action_id"]
    s.card._tick()
    s.pose(status="lost")
    s.now[0] += s.card._config.idle_timeout_s + 1.
    s.depth()
    s.card._tick()
    assert s.card._last_decision.status == "blind"
    assert not s.completions
    s.pose()
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0
    assert s.card._acp_action_id == action


def test_reacquired_pose_off_route_can_reach_same_goal(place_card):
    import math

    s = place_card
    cells = np.zeros((60, 80), dtype=np.int8)
    cells[37:39, 10:42] = 100
    s.grid(cells=base64.b64encode(zlib.compress(cells.tobytes())).decode())
    s.pose()
    s.depth()
    action = s.start()["action_id"]
    s.card._tick()
    s.now[0] += .05
    s.pose(status="lost")
    assert s.packets[-1]["values"] == [0.] * 6
    x, y, yaw = 0., 1.8, 0.
    for _ in range(350):
        s.now[0] += .1
        s.pose(x=x, y=y, yaw=yaw)
        s.depth()
        s.card._tick()
        if s.card._last_decision.status == "arrived":
            break
        assert s.card._last_decision.status != "failed", s.card._last_decision
        vx, vy, *_, wz = s.packets[-1]["values"]
        x += .1 * (vx * math.cos(yaw) - vy * math.sin(yaw))
        y += .1 * (vx * math.sin(yaw) + vy * math.cos(yaw))
        yaw += .1 * wz
        if any((vx, vy, wz)):
            assert s.card._acp_action_id == action
        else:
            time.sleep(.001)  # Let the replacement route search run.
    assert s.card._last_decision.status == "arrived", (x, y, s.card._last_decision)
    assert math.hypot(3. - x, y) <= .20


def test_stop_navigation_during_recovery_search_retires_route(place_card, monkeypatch):
    import threading

    s = place_card
    cells = np.zeros((60, 80), dtype=np.int8)
    cells[37:39, 10:42] = 100
    s.grid(cells=base64.b64encode(zlib.compress(cells.tobytes())).decode())
    s.pose()
    s.depth()
    action = s.start()["action_id"]
    s.card._tick()
    s.now[0] += .05
    s.pose(status="lost")
    s.now[0] += .1
    s.pose(y=1.8)

    from plugins.navi.map_planner import NavigationMap

    entered, release = threading.Event(), threading.Event()
    workers = []
    plan = NavigationMap.plan_reference

    def wait_to_plan(grid, *args, **kwargs):
        workers.append(threading.current_thread())
        entered.set()
        assert release.wait(2)
        return plan(grid, *args, **kwargs)

    monkeypatch.setattr(NavigationMap, "plan_reference", wait_to_plan)
    s.card._tick()
    try:
        assert entered.wait(1)
        assert s.packets[-1]["values"] == [0.] * 6
        s.card.dispatch("navi", {"action": "stop_navigation"})
    finally:
        release.set()
        if workers:
            workers[0].join(2)
    count = len(s.packets)
    s.card._tick()
    assert len(s.packets) == count
    assert s.card.dispatch("navi", {"action": "info"})["place_route"] is None
    for _ in range(50):
        if s.completions:
            break
        time.sleep(.001)
    assert [(i, status) for i, status, _ in s.completions] == [(action, "failed")]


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


@pytest.mark.parametrize("place_card,y", [("door", .10), ("slow", 0.)], indirect=["place_card"])
def test_real_depth_pivot_vetoed_with_rear_corner_inside_doorway(place_card, monkeypatch, y):
    s = place_card
    cells = np.zeros((80, 140), dtype=np.int8)
    cells[:31, 56:84] = cells[49:, 56:84] = 100
    s.grid(cells=base64.b64encode(zlib.compress(cells.tobytes())).decode(),
           width=140, height=80, resolution_m=.05, origin={"x": -2., "y": -2., "yaw": 0.},
           places=[{"name": "前台", "x": 3., "y": y}])
    s.pose(x=1.55, y=y)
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
        # Simulate live-observed doorway jambs beside the robot at world y = +/-0.45 m
        # (rear corner protection is governed by live/remembered body points, not static cells).
        jambs = np.array([[-0.20, 0.45 - y], [-0.20, -0.45 - y], [0.0, 0.45 - y], [0.0, -0.45 - y]])
        if result.place_body_points is not None and len(result.place_body_points):
            result.place_body_points = np.vstack([result.place_body_points, jambs])
        else:
            result.place_body_points = jambs
        return result

    monkeypatch.setattr(plugin.policy_mod, "decide_command", record)
    s.card._tick()
    assert local[0][0] < 0. and local[0][1] < 0.
    assert s.packets[-1]["values"] == [0.] * 6
    if y == 0.:
        # The centred chassis clears the first 0.8 s of this pivot. At the
        # packet's actual 1 Hz lease the rear corner crosses the jamb.
        assert s.packets[-1]["ttl_ms"] == 2000


def _drive_to_unmapped_jamb(s, post_right, goal_y, last_tick, loss_tick=None, first_visible=0):
    s.grid(places=[{"name": "前台", "x": 3.5, "y": goal_y}])
    tangent = np.linspace(-1., 1., 80) * np.tan(s.card._config.half_fov_rad)
    # Supply straight odometry independently of commands. The front camera
    # first sees a right jamb 65 cm ahead of the nose, then loses it beside the base.
    for tick in range(last_tick + 1):
        x = .05 * tick
        forward = .65 - x
        scan = np.full(80, 4.)
        if tick >= first_visible and forward >= .17 and post_right / forward <= tangent[-1]:
            col = np.argmin(abs(tangent - post_right / forward))
            scan[max(0, col-1):col+2] = forward
        if tick == 29:
            scan[:25] = .51  # A new left obstacle would induce a right sidestep.
        s.depth(scan)
        s.odom(.5)
        if tick == loss_tick:
            s.pose(status="lost")
        elif loss_tick is None or tick < loss_tick or tick == last_tick:
            s.pose(x=x)
        if tick == 0:
            assert s.start().get("action_id")
        s.card._tick()
        if loss_tick is not None and loss_tick <= tick < last_tick:
            assert s.packets[-1]["values"] == [0.] * 6
        s.now[0] += .1


@pytest.mark.parametrize("place_card,post_right,goal_y,last_tick,loss_tick,first_visible", [
    ("door", .45, .5, 29, None, 0), ("door_gait", .38, 1.5, 24, None, 0),
    ("door", .45, .5, 29, 9, 0), ("door_gait", .38, 1.5, 24, 19, 0),
    ("door_gait", .38, 1.5, 24, 1, 1),
], indirect=["place_card"])
def test_unmapped_jamb_still_protects_rear_when_out_of_view(
        place_card, post_right, goal_y, last_tick, loss_tick, first_visible):
    s = place_card
    _drive_to_unmapped_jamb(s, post_right, goal_y, last_tick, loss_tick, first_visible)
    vx, vy, *_, wz = s.packets[-1]["values"]
    if last_tick == 29:
        assert (vx, vy, wz) == (0., 0., 0.)
    else:
        assert vx > 0 and (vy, wz) == (0., 0.)  # Continue straight until the rear clears.


@pytest.mark.parametrize("place_card,creep", [("door_gait", 0.), ("door_gait", .005)], indirect=["place_card"])
def test_measured_near_stationary_place_preserves_unseen_jamb_during_long_loss(place_card, creep):
    s = place_card
    _drive_to_unmapped_jamb(s, .38, 1.5, 24)
    assert s.packets[-1]["values"][5] == 0.
    s.odom(creep)
    s.pose(status="lost")
    for _ in range(70):
        s.depth()
        s.odom(creep)
        s.card._tick()
        assert s.packets[-1]["values"] == [0.] * 6
        s.now[0] += .1
    s.pose(x=1.2 + 7.1 * creep)
    s.depth()
    s.odom(creep)
    s.card._tick()
    vx, vy, *_, wz = s.packets[-1]["values"]
    assert vx > 0. and (vy, wz) == (0., 0.)


@pytest.mark.parametrize("place_card", ["step_limits"], indirect=True)
def test_place_checks_driver_limited_reversal_after_pose_correction(place_card):
    s = place_card
    cells = np.zeros((200, 300), dtype=np.int8)
    cells[118, 168] = 100  # Left jamb at x=.36, y=.36.
    s.grid(width=300, height=200, resolution_m=.02, origin=dict(x=-3., y=-2., yaw=0.),
           cells=base64.b64encode(zlib.compress(cells.tobytes())).decode(),
           places=[{"name": "前台", "x": 2., "y": -.5}])
    s.pose(x=-.7, yaw=-.9)
    s.depth()
    assert s.start().get("action_id")
    s.card._tick()
    assert s.packets[-1]["values"][5] > .4

    s.now[0] += .1
    s.pose(x=0., yaw=.1)
    s.depth()
    # Provide the left jamb at world (0.36, 0.36) in body frame at pose (0, 0, yaw=0.1)
    # as a live-observed obstacle point so driver-limited reversal checks protect against it.
    import math
    c, sn = math.cos(-.1), math.sin(-.1)
    jx, jy = 0.36 * c - 0.36 * sn, 0.36 * sn + 0.36 * c
    orig_decide = plugin.policy_mod.decide_command

    def with_jamb(**kw):
        dec = orig_decide(**kw)
        dec.place_body_points = np.array([[jx, jy]])
        return dec

    plugin.policy_mod.decide_command = with_jamb
    try:
        s.card._tick()
    finally:
        plugin.policy_mod.decide_command = orig_decide
    # A right arc clears the jamb, but the sink still applies a left turn
    # (+.34 rad/s). The checked pivot releases forward speed immediately.
    assert s.packets[-1]["values"][0] == 0. and s.packets[-1]["values"][5] < 0.


@pytest.mark.parametrize("place_card", ["step_limits"], indirect=True)
@pytest.mark.parametrize("warmup", [False, True])
def test_place_checks_limiter_from_rest_on_start_and_watchdog(place_card, monkeypatch, warmup):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    assert s.start().get("action_id")
    points = np.empty((0, 2))

    def propose(**kwargs):
        return plugin.policy_mod.Decision([.35, 0., 0., 0., 0., .13], "approaching",
                                          place_body_points=points)

    monkeypatch.setattr(plugin.policy_mod, "decide_command", propose)
    if warmup:
        for _ in range(12):
            s.pose()
            s.depth()
            s.card._tick()
            s.now[0] += .1
        assert s.packets[-1]["values"][5] == .13
        s.now[0] += .5  # The receive watchdog can have reset the driver to zero.
    points = np.array([[-.255, -.35]])
    s.pose()
    s.depth()
    s.card._tick()
    # (.35,.13) clears the jamb, but (.03,.10) consumes the 3 cm margin.
    assert s.packets[-1]["values"] == [.35, 0., 0., 0., 0., 0.]


@pytest.mark.parametrize("older", ["geometry", "depth"])
def test_delayed_place_packet_expires_with_its_oldest_observation(place_card, older):
    s = place_card
    s.grid()
    s.depth()
    s.pose()
    assert s.start()["action_id"]
    if older == "geometry":
        # The propagated body pose is current, its last scan approaches the 15000 ms match budget.
        s.now[0] += 14.95
        s.pose(last_match_stamp_ms=1_000_000)
        s.depth()
    else:
        s.now[0] += .40
        s.pose()
        s.card._config.max_depth_age_ms = 475
    s.card._tick()
    motion = s.packets[-1]
    assert any(motion["values"])
    if older == "geometry":
        assert motion["stamp_ms"] + motion["ttl_ms"] == 1_000_000 + 15000
    else:
        assert motion["obs_stamp_ms"] == 1_000_000
        assert motion["stamp_ms"] + motion["ttl_ms"] == 1_000_000 + 475
    assert s.card._published_until_s == pytest.approx((motion["stamp_ms"] + s.card._ttl_ms) / 1000.)


@pytest.mark.parametrize("elapsed", [.500, .501, -.01])
def test_place_brakes_if_deadline_or_clock_changes_while_planning(place_card, monkeypatch, elapsed):
    s = place_card
    s.grid()
    s.depth()
    s.pose()
    assert s.start()["action_id"]
    decide = s.card._place_decision

    def slow_decision(*args):
        result = decide(*args)
        assert any(result.values)
        s.now[0] += elapsed
        return result

    monkeypatch.setattr(s.card, "_place_decision", slow_decision)
    s.card._tick()
    brake = s.packets[-1]
    assert brake["values"] == [0.] * 6 and brake["ttl_ms"] == s.card._ttl_ms
    assert brake["stamp_ms"] == brake["obs_stamp_ms"] == int(s.now[0] * 1000)
    assert s.card._place_route.recovery and not s.card._state.arrived


@pytest.mark.parametrize("place_card", ["step_limits"], indirect=True)
def test_rear_sweep_includes_a_short_turn_packet_dropped_at_the_driver(place_card, monkeypatch):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    assert s.start().get("action_id")
    point = np.empty((0, 2))
    yaw_rate = .6

    def propose(**kwargs):
        return plugin.policy_mod.Decision([.30, 0., 0., 0., 0., yaw_rate], "approaching",
                                          place_body_points=point)

    monkeypatch.setattr(plugin.policy_mod, "decide_command", propose)
    for _ in range(12):
        s.pose()
        s.depth()
        s.card._tick()
        s.now[0] += .1
    assert s.card._limited_twists == ((.30, 0., .6),)
    yaw_rate = -.6
    s.now[0] = (s.card._map_pose["last_match_stamp_ms"] + 440) / 1000.
    s.depth()
    s.card._tick()
    assert s.packets[-1]["ttl_ms"] == 60 and s.packets[-1]["values"][5] == -.6
    s.now[0] += .1
    s.pose()
    s.depth()
    point = np.array([[-.230, -.358]])
    grid = s.card._place_route.grid
    for wz, clears in [(.4, True), (.5, False)]:
        assert grid.motion_clear((0., 0., 0.), (.30, 0., wz), s.card._config.reactive_hold_s,
                                 waypoint=(3., 0.), body_points=point) == clears
    s.card._tick()
    # Dropping the one-millisecond packet leaves the next turn at +.5 instead of
    # +.4. The former fails the conservative rear clearance check.
    assert s.packets[-1]["values"] == [.30, 0., 0., 0., 0., 0.]


@pytest.mark.parametrize("place_card", ["step_limits"], indirect=True)
def test_short_packets_keep_all_limiter_states_or_brake_and_resume(place_card):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    assert s.start().get("action_id")
    s.card._config.max_obs_age_ms = 100
    for _ in range(18):
        s.pose()
        s.depth()
        s.card._tick()
        assert len(s.card._limited_twists) <= plugin._MAX_LIMITER_STATES
        s.now[0] += .05
    assert all(p["values"][0] > 0 and p["ttl_ms"] == 100 for p in s.packets[:2])
    stop = next(i for i, p in enumerate(s.packets) if not any(p["values"]))
    assert s.packets[stop]["ttl_ms"] == s.card._ttl_ms
    assert s.packets[stop + 1]["values"][0] > 0


@pytest.mark.parametrize("place_card", ["step_limits"], indirect=True)
def test_sweep_checked_before_watchdog_cannot_drive_after_baseline_changes(place_card, monkeypatch):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    assert s.start().get("action_id")
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0
    s.now[0] += .49
    s.pose()
    s.depth()
    decide = s.card._place_decision

    def slow_sweep(*args):
        decision = decide(*args)
        assert any(decision.values)
        s.now[0] += .03
        return decision

    monkeypatch.setattr(s.card, "_place_decision", slow_sweep)
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    assert s.packets[-1]["ttl_ms"] == s.card._ttl_ms


@pytest.mark.parametrize("place_card", ["step_limits"], indirect=True)
def test_short_delivery_from_slow_sweep_preserves_prior_limiter_state(place_card, monkeypatch):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    assert s.start().get("action_id")
    s.card._tick()
    prior = s.card._limited_twists[0]
    s.now[0] += .1
    s.pose()
    s.depth()
    s.card._config.max_depth_age_ms = 200
    decide = s.card._place_decision

    def slow_decision(*args):
        decision = decide(*args)
        assert any(decision.values)
        s.now[0] += .05  # Observation approaches max_depth_age_ms, shortening delivery TTL below _ttl_ms.
        return decision

    monkeypatch.setattr(s.card, "_place_decision", slow_decision)
    s.card._tick()
    motion = s.packets[-1]
    assert any(motion["values"]) and motion["ttl_ms"] == s.card._ttl_ms - 50
    assert prior in s.card._limited_twists and s.card._uncertain_step


@pytest.mark.parametrize("place_card", ["step_limits"], indirect=True)
def test_watchdog_crossing_brake_updates_limiter_from_send_time(place_card, monkeypatch):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    assert s.start().get("action_id")
    s.card._descriptor["limits"]["zero_immediate"] = False
    for _ in range(5):
        s.pose()
        s.depth()
        s.card._tick()
        s.now[0] += .1
    assert s.card._limited_twists[0][0] > .1
    s.now[0] += .39  # 490 ms since last send (< 500 ms watchdog) at tick start.
    s.pose()
    s.depth()
    decide = s.card._place_decision

    def cross_watchdog(*args):
        decision = decide(*args)
        assert any(decision.values)
        s.now[0] += .03  # 520 ms at send time (> 500 ms watchdog).
        return decision

    monkeypatch.setattr(s.card, "_place_decision", cross_watchdog)
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    assert (0., 0., 0.) in s.card._limited_twists


def test_localized_off_route_detour_replans_instead_of_failing(place_card):
    s = place_card
    cells = np.zeros((100, 100), dtype=np.int8)
    cells[45:55, 25:75] = 100  # Horizontal wall dividing y < 0 and y > 0.
    s.grid(width=100, height=100, resolution_m=.1, origin=dict(x=-5., y=-5., yaw=0.),
           cells=base64.b64encode(zlib.compress(cells.tobytes())).decode(),
           places=[{"name": "前台", "x": 3.5, "y": 2.0}])
    s.pose(x=-3.5, y=2.0, yaw=0.)
    s.depth()
    assert s.start().get("action_id")
    assert not s.card._place_route.recovery
    # Local avoidance pushed the robot to the other side of the wall while still localized.
    s.now[0] += .1
    s.pose(x=0., y=-2.0, yaw=0.)
    s.depth()
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    assert not s.card._state.failed_reason
    deadline = time.monotonic() + 2.
    while s.card._place_route.recovery == "planning" and time.monotonic() < deadline:
        time.sleep(.01)
    assert s.card._place_route.recovery != "planning"
    s.now[0] += .1
    s.pose(x=0., y=-2.0, yaw=0.)
    s.depth()
    s.card._tick()
    assert not s.card._state.failed_reason
    assert any(s.packets[-1]["values"])


def test_sweep_rejection_scales_down_speed_before_full_brake(place_card, monkeypatch):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    assert s.start().get("action_id")
    s.card._config.floor_vx = .05

    def propose(**kwargs):
        return plugin.policy_mod.Decision([.40, 0., 0., 0., 0., .30], "approaching",
                                          checked_pivot_wz=0., place_body_points=np.array([[2.0, 0.0]]))

    monkeypatch.setattr(plugin.policy_mod, "decide_command", propose)
    # Full speed and pure straight fail, but 0.6x scaled arc clears.
    monkeypatch.setattr(s.card._place_route.grid, "motion_clear",
                        lambda pose, twist, hold, **kw: abs(twist[0]) <= .25 and abs(twist[2]) > 0.)
    s.card._tick()
    values = s.packets[-1]["values"]
    assert values[0] == pytest.approx(.24) and values[5] == pytest.approx(.18)


def test_sweep_rejection_tries_reduced_wz_and_floor_vx_fallbacks(place_card, monkeypatch):
    s = place_card
    s.grid()
    s.pose()
    s.depth()
    assert s.start().get("action_id")
    s.card._config.floor_vx = .25

    def propose(**kwargs):
        return plugin.policy_mod.Decision([.35, 0., 0., 0., 0., .60], "approaching",
                                          checked_pivot_wz=0., place_body_points=np.array([[2.0, 0.0]]))

    monkeypatch.setattr(plugin.policy_mod, "decide_command", propose)
    # 0.6x and 0.35x vx fall below floor_vx (0.25), pure straight fails,
    # but reduced wz (<= 0.35) at full vx clears.
    monkeypatch.setattr(s.card._place_route.grid, "motion_clear",
                        lambda pose, twist, hold, **kw: twist[0] > 0. and 0. < abs(twist[2]) <= .35)
    s.card._tick()
    values = s.packets[-1]["values"]
    assert values[0] == pytest.approx(.35) and values[5] == pytest.approx(.30)

    # Now require floor_vx straight creep (all turning and faster vx fail).
    s.now[0] += .1
    s.pose()
    s.depth()
    monkeypatch.setattr(s.card._place_route.grid, "motion_clear",
                        lambda pose, twist, hold, **kw: twist[0] <= .26 and twist[2] == 0.)
    s.card._tick()
    values = s.packets[-1]["values"]
    assert values[0] == pytest.approx(.25) and values[5] == 0.


def test_fresh_map_pose_tolerates_pipeline_latency_and_minor_clock_skew(place_card):
    s = place_card
    s.grid()
    s.depth()
    now_ms = int(s.now[0] * 1000)
    # 900 ms pipeline capture-to-publish latency + 2.5 s match age: still fresh on receipt.
    s.pose(stamp_ms=now_ms - 900, last_match_stamp_ms=now_ms - 2500)
    assert s.start()["state"] == "running"
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0

    # Minor +30 ms hardware-clock forward skew is tolerated.
    s.now[0] += .1
    now_ms = int(s.now[0] * 1000)
    s.depth()
    s.pose(stamp_ms=now_ms + 30, last_match_stamp_ms=now_ms - 100)
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0


def test_place_aligns_goal_yaw_and_unsticks_final_step(place_card):
    import math
    s = place_card
    s.grid(places=[{"name": "前台", "x": 3., "y": 0., "yaw": math.pi / 2}])
    s.depth()
    s.pose(x=2.95, y=0., yaw=0.)
    assert s.start()["state"] == "running"
    # At goal (0.05m <= 0.20m) with yaw=0 vs goal_yaw=pi/2 -> pivots to align before ARRIVED.
    s.card._tick()
    assert s.card._last_decision.status == "aligning"
    assert s.packets[-1]["values"][5] > 0 and s.packets[-1]["values"][0] == 0.
    # Once aligned within 15 deg -> ARRIVED.
    s.now[0] += .1
    s.depth()
    s.pose(x=2.95, y=0., yaw=math.pi / 2 - math.radians(8))
    s.card._tick()
    assert s.card._last_decision.status == "arrived"


def test_place_does_not_complete_when_blocked_outside_arrival_radius(place_card):
    s = place_card
    s.grid(places=[{"name": "前台", "x": 3., "y": 0.}])
    s.depth(distance=.35)  # Close obstacle blocks forward motion at 0.35 m (> 0.20 m at_goal).
    s.pose(x=2.65, y=0., yaw=0.)
    assert s.start()["state"] == "running"
    for _ in range(20):
        s.now[0] += .1
        s.depth(distance=.35)
        s.pose(x=2.65, y=0., yaw=0.)
        s.card._tick()
    assert s.card._last_decision.status != "arrived"
    assert not s.card._state.arrived
    assert not any(s.packets[-1]["values"])


def test_place_requires_explicit_navigation_map_wire(place_card):
    s = place_card
    node = s.card._node
    bound, err = s.card._bind_inputs(
        node,
        ["/cam/depth", "/pointcloud_slam/unknown_pose"],
        input_bindings={"/cam/depth": "image/depth-zlib",
                        "/pointcloud_slam/unknown_pose": "state/map-pose"},
    )
    assert err != ""
    assert bound["navigation_map"] == ""


def test_place_binds_explicit_namespaced_navigation_map_via_input_bindings(place_card):
    s = place_card
    node = s.card._node
    bound, err = s.card._bind_inputs(
        node,
        ["/cam/depth", "/floor2/nav_grid"],
        input_bindings={"/cam/depth": "image/depth-zlib",
                        "/floor2/nav_grid": "data/navigation-map"},
    )
    assert err == ""
    assert bound["navigation_map"] == "/floor2/nav_grid"


def test_place_escapes_occupied_start_cell_under_live_depth_then_hands_over(place_card):
    import base64, math, zlib
    s = place_card
    # Wall at x < 0.0 (cols 0..19 on an 80x40 0.10 m grid), free space x >= 0.0.
    grid_bytes = bytearray()
    for _ in range(40):
        grid_bytes.extend([100] * 20 + [0] * 60)
    s.grid(width=80, height=40, resolution_m=.10, origin={"x": -2.0, "y": -2.0, "yaw": 0.},
           cells=base64.b64encode(zlib.compress(bytes(grid_bytes))).decode(),
           places=[{"name": "前台", "x": 2.5, "y": 0.}])
    # Robot starts at x=-0.05 (inside static occupied edge cell), facing AWAY from free space (yaw=pi).
    s.depth(distance=2.0)
    s.pose(x=-.05, y=0., yaw=math.pi)
    res = s.start()
    assert res["state"] == "running"
    # First tick: robot turns in place toward free space (+x) instead of failing or freezing.
    s.now[0] += .1
    s.depth(distance=2.0)
    s.pose(x=-.05, y=0., yaw=math.pi)
    s.card._tick()
    assert abs(s.packets[-1]["values"][5]) > 0.
    # Once robot moves into clear free space (x=0.65, yaw=0), continues driving smoothly along path.
    s.now[0] += .1
    s.depth(distance=2.0)
    s.pose(x=.65, y=0., yaw=0.)
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0.


def test_place_fails_cleanly_when_goal_occupied_without_progress(place_card):
    s = place_card
    s.grid(places=[{"name": "前台", "x": 3., "y": 0.}])
    s.depth(distance=.50)
    s.pose(x=2.2, y=0., yaw=0.)
    assert s.start()["state"] == "running"
    # Simulate circling / stalling around an occupied goal at ~0.8 m for > 10 s.
    for i in range(105):
        s.now[0] += .1
        s.depth(distance=.50)
        s.pose(x=2.2, y=.15 if (i % 2) else -.15, yaw=0.)
        s.card._tick()
        if s.card._state.failed_reason:
            break
    assert "目标点附近被障碍物占据" in s.card._state.failed_reason
    assert s.card._last_decision.status == "failed"
    assert not any(s.packets[-1]["values"])


def test_place_monotonic_age_accepts_clock_skew_and_head_ignores_place_tag_vop(place_card):
    s = place_card
    s.grid(places=[{"name": "chair", "x": 3., "y": 0.}])
    s.depth(distance=2.5)
    # Sensor stamp lags wall clock by 3.5 s, but monotonic pose_age_ms/match_age_ms are fresh (50 ms).
    skewed_ms = int(s.now[0] * 1000) - 3500
    s.pose(x=0., y=0., yaw=0., stamp_ms=skewed_ms, last_match_stamp_ms=skewed_ms,
           pose_age_ms=50, match_age_ms=50)
    assert s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "chair"})["state"] == "running"
    s.now[0] += .1
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0., stamp_ms=skewed_ms + 100, last_match_stamp_ms=skewed_ms + 100,
           pose_age_ms=50, match_age_ms=50)
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0.
    # _box_stats must not match roadside VOP 'chair' detections during place navigation.
    s.card._objects = {"objects": [{"name": "chair", "bbox_norm": [0.1, 0.1, 0.3, 0.3]}]}
    stats = s.card._box_stats()
    assert stats["matching_target"] == 0


@pytest.mark.parametrize("place_card", ["missing_half_length"], indirect=True)
def test_place_missing_half_length_emits_degraded_warning_and_falls_back_conservatively(place_card):
    s = place_card
    s.grid(places=[{"name": "前台", "x": 3., "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0.)
    degraded = s.card._info().get("degraded") or []
    assert any("half_length" in msg for msg in degraded)
    assert s.start()["state"] == "running"
    # Without declared half_length, NavigationMap falls back conservatively to 1.5 * half_width.
    assert s.card._cached_nav_map is not None
    grid = s.card._cached_nav_map[1]
    assert grid._rect is not None
    assert grid._rect[0] * grid.resolution == pytest.approx(1.5 * s.card._config.half_width_m)
    assert grid._rect[1] * grid.resolution == pytest.approx(s.card._config.half_width_m)


def test_place_honors_turn_radius_for_rounded_chassis(place_card):
    s = place_card
    s.card._config.half_width_m = 0.275
    s.card._config.reactive_rear_m = None
    s.card._config.turn_radius_m = 0.32
    s.grid(places=[{"name": "前台", "x": 3., "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0.)
    assert s.start()["state"] == "running"
    assert s.card._cached_nav_map is not None
    grid = s.card._cached_nav_map[1]
    assert grid._rect is None
    assert grid._radius * grid.resolution == pytest.approx(0.32 + 0.10 * 0.275, abs=1e-6)


def test_place_keeps_rectangular_corner_check_when_length_declared_despite_small_turn_radius(place_card):
    s = place_card
    s.card._config.half_width_m = 0.275
    s.card._config.reactive_rear_m = 0.90  # half_length = 0.45 m
    s.card._config.turn_radius_m = 0.32    # smaller than rect_radius=0.527 m
    s.grid(places=[{"name": "前台", "x": 3., "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0.)
    assert s.start()["state"] == "running"
    grid = s.card._cached_nav_map[1]
    assert grid._rect is not None
    assert grid._rect[0] * grid.resolution == pytest.approx(0.45)
    assert grid._rect[1] * grid.resolution == pytest.approx(0.275)


def test_place_snapped_start_sets_escape_target_instead_of_replan_loop(place_card):
    import math
    s = place_card
    # Place a wall along x < 0.2 (cols < 22 with origin_x=-2.0, res=0.1) so start (0.55, 0.0)
    # is within footprint radius of the wall and grid.plan() snaps start to a clear cell (x > 0.55).
    cells = np.zeros((60, 80), dtype=np.int8)
    cells[:, :22] = 100
    encoded = base64.b64encode(zlib.compress(cells.tobytes())).decode()
    s.grid(cells=encoded, places=[{"name": "前台", "x": 3.0, "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0.55, y=0., yaw=0.)
    res = s.start()
    assert res["state"] == "running"
    route = s.card._place_route
    assert route is not None
    s.now[0] += .1
    s.depth(distance=2.5)
    s.pose(x=0.55, y=0., yaw=0.)
    s.card._tick()
    # Must actively drive along the reference trajectory instead of triggering a replan loop.
    assert route.recovery == ""
    assert s.packets[-1]["values"][0] > 0.


def test_place_escape_does_not_stall_near_boundary_and_replan_resets_timer(place_card):
    s = place_card
    cells = np.zeros((60, 80), dtype=np.int8)
    cells[:, :22] = 100
    encoded = base64.b64encode(zlib.compress(cells.tobytes())).decode()
    s.grid(cells=encoded, places=[{"name": "前台", "x": 3.0, "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0.55, y=0., yaw=0.)
    assert s.start()["state"] == "running"
    route = s.card._place_route
    assert route is not None
    # Even near the static wall boundary with a lateral offset, geometric lookahead
    # drives smoothly at healthy speed under live depth guard without stalling.
    s.now[0] += .1
    s.depth(distance=2.5)
    s.pose(x=0.60, y=0.03, yaw=0.)
    s.card._tick()
    assert s.packets[-1]["values"][0] >= 0.15
    # Mid-run replan resets accumulated escape_s and succeeds cleanly.
    route.escape_s = 12.0
    s.card._replan_place(route, (0.55, 0., 0.))
    assert route.escape_s == 0.


def test_place_bridges_transient_depth_dropout_with_fresh_verified_lidar(place_card):
    s = place_card
    s.grid(places=[{"name": "前台", "x": 3.0, "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0.)
    # Feed a fresh verified 360-deg LiDAR ring at 3.5 m.
    angles = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    lidar_pts = np.column_stack((3.5 * np.cos(angles), -3.5 * np.sin(angles))).astype(np.float32)
    lidar_meta = {"verified_mount": True, "far_returns": lidar_pts}
    s.card._store_lidar_scan(lidar_pts, lidar_meta, int(s.now[0] * 1000))
    assert s.start()["state"] == "running"

    # Simulate a 2.5 s depth hiccup (common on Tianyi: 1.0–4.1 s) while LiDAR & pose stay fresh.
    s.now[0] += 2.5
    now_ms = int(s.now[0] * 1000)
    s.card._store_lidar_scan(lidar_pts, lidar_meta, now_ms)
    s.pose(x=0.2, y=0., yaw=0.)
    s.card._tick()
    pkt = s.packets[-1]
    assert pkt["values"][0] >= 0.15, f"expected smooth LiDAR-bridged forward motion, got {pkt}"
    assert now_ms - pkt["obs_stamp_ms"] <= 200

    # Beyond the 5 s transient bridge window, place nav must still fail-safe to zero.
    s.now[0] += 3.0
    now_ms = int(s.now[0] * 1000)
    s.card._store_lidar_scan(lidar_pts, lidar_meta, now_ms)
    s.pose(x=0.3, y=0., yaw=0.)
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6


def test_place_sweep_fallback_prefers_forward_arc_over_inplace_pivot(place_card, monkeypatch):
    s = place_card
    s.grid(places=[{"name": "前台", "x": 3.0, "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0.)
    assert s.start()["state"] == "running"
    route = s.card._place_route
    assert route is not None

    # Force policy to request a forward+turn command with a non-zero checked_pivot_wz,
    # where the requested turn clips a static obstacle, but straight (vx, 0, 0) and
    # in-place pivot (0, 0, pivot) are both clear. Must preserve forward motion!
    from plugins.navi import policy as policy_mod
    monkeypatch.setattr(
        policy_mod, "decide_command",
        lambda **kw: policy_mod.Decision(
            [0.25, 0., 0., 0., 0., 0.45], policy_mod.APPROACHING, "test",
            distance_m=2.0, bearing=0.1, checked_pivot_wz=0.45,
            place_body_points=np.array([[2.0, 0.0]], dtype=float),
        ),
    )
    orig_clear = route.grid.motion_clear

    def fake_motion_clear(pose, twist, duration_s, *, waypoint=None, body_points=None, static_map=True):
        vx, vy, wz = twist
        if vx > 0. and wz >= 0.40:
            return False
        return orig_clear(pose, twist, duration_s, waypoint=waypoint, body_points=body_points, static_map=static_map)

    monkeypatch.setattr(route.grid, "motion_clear", fake_motion_clear)
    s.now[0] += .1
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0.)
    s.card._tick()
    pkt = s.packets[-1]
    assert pkt["values"][0] == pytest.approx(0.25)
    assert pkt["values"][5] == pytest.approx(0.0)


def test_place_freshness_guard_brakes_smoothly_before_sink_drop_without_lost_churn(place_card):
    """When monotonic-age map_pose pauses past max_obs_age_ms - 50 ms (but within
    1500 ms pose_max_age_ms lost hysteresis), navi must emit a clean zero brake
    with fresh obs_stamp_ms and full ttl_ms instead of sending a stale non-zero
    command that ControlSink silently drops and trips watchdog."""
    s = place_card
    s.grid(places=[{"name": "P0", "x": 3.0, "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0., pose_age_ms=30, match_age_ms=80)
    assert s.start()["state"] == "error"  # fixture helper requests '前台'
    res = s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P0"})
    assert res["state"] == "running"
    route = s.card._place_route

    # Fresh pose -> normal forward motion with full TTL.
    s.card._tick()
    pkt = s.packets[-1]
    assert pkt["values"][0] > 0.
    assert pkt["ttl_ms"] == s.card._ttl_ms
    assert pkt["stamp_ms"] - pkt["obs_stamp_ms"] <= 50

    # 460 ms pause (remaining obs budget 40 ms < 50 ms transport margin): clean
    # zero brake, fresh obs_stamp_ms, ordinary TTL, NO lost recovery churn.
    s.now[0] += .46
    s.depth(distance=2.5)
    s.card._tick()
    brake_margin = s.packets[-1]
    assert brake_margin["values"] == [0.] * 6
    assert brake_margin["obs_stamp_ms"] == brake_margin["stamp_ms"]
    assert brake_margin["ttl_ms"] == s.card._ttl_ms
    assert s.card._last_decision.status == "blind"
    assert route.recovery == ""

    # 700 ms pause (> 500 ms max_obs_age_ms, < 1500 ms pose_max_age_ms):
    # still smooth zero brake with NO lost churn.
    s.now[0] += .24
    s.depth(distance=2.5)
    s.card._tick()
    brake_pause = s.packets[-1]
    assert brake_pause["values"] == [0.] * 6
    assert brake_pause["obs_stamp_ms"] == brake_pause["stamp_ms"]
    assert brake_pause["ttl_ms"] == s.card._ttl_ms
    assert route.recovery == ""

    # Fresh map_pose arrives -> immediately resumes driving smoothly.
    s.now[0] += .05
    s.depth(distance=2.5)
    s.pose(x=0.1, y=0., yaw=0., pose_age_ms=20, match_age_ms=60)
    s.card._tick()
    assert s.packets[-1]["values"][0] > 0.
    assert route.recovery == ""

    # Pause exceeding 1500 ms monotonic pose_max_age_ms triggers lost recovery.
    s.now[0] += 1.55
    s.depth(distance=2.5)
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6
    assert route.recovery == "reconnect"


def test_near_goal_stall_resets_on_loss_replan_exit_and_pauses_when_blind_or_stale(place_card):
    s = place_card
    s.grid(places=[{"name": "前台", "x": 3.0, "y": 0.}])
    s.depth(distance=.50)
    s.pose(x=2.3, y=0., yaw=0., pose_age_ms=20, match_age_ms=50)
    assert s.start()["state"] == "running"
    route = s.card._place_route

    # Accumulate near-goal stall inside near_goal_zone_m (~1.05 m).
    for _ in range(30):
        s.now[0] += .1
        s.depth(distance=.50)
        s.pose(x=2.3, y=0., yaw=0., pose_age_ms=20, match_age_ms=50)
        s.card._tick()
    stalled_before_pause = route.near_goal_stall_s
    assert stalled_before_pause >= 2.5

    # Freshness-guard brake (map_pose paused 600 ms -> BLIND without lost) must
    # NOT increment near_goal_stall_s.
    s.now[0] += .55
    for _ in range(4):
        s.now[0] += .1
        s.depth(distance=.50)
        s.card._tick()
        assert s.card._last_decision.status == "blind"
        assert route.recovery == ""
    assert route.near_goal_stall_s == pytest.approx(stalled_before_pause)

    # Localization loss resets near_goal_stall_s and near_goal_best_m.
    s.pose(status="lost")
    assert route.near_goal_stall_s == 0.0
    assert route.near_goal_best_m is None

    # Re-localize and accumulate stall again, then verify successful replan resets it.
    for _ in range(25):
        s.now[0] += .1
        s.depth(distance=.50)
        s.pose(x=2.3, y=0., yaw=0., pose_age_ms=20, match_age_ms=50)
        s.card._tick()
    assert route.near_goal_stall_s >= 2.0
    s.card._replan_place(route, (2.3, 0., 0.))
    assert route.near_goal_stall_s == 0.0
    assert route.near_goal_best_m is None

    # Accumulate stall again, then move outside near_goal_zone_m + 0.15 (~1.20 m):
    # tightened hysteresis must clear stale stall time (previously required > 1.55 m).
    for _ in range(25):
        s.now[0] += .1
        s.depth(distance=.50)
        s.pose(x=2.3, y=0., yaw=0., pose_age_ms=20, match_age_ms=50)
        s.card._tick()
    assert route.near_goal_stall_s >= 2.0
    s.now[0] += .1
    s.depth(distance=2.5)
    s.pose(x=1.70, y=0., yaw=0., pose_age_ms=20, match_age_ms=50)  # goal_dist = 1.30 m > 1.20 m
    s.card._tick()
    assert route.near_goal_stall_s == 0.0
    assert route.near_goal_best_m is None


def test_place_lookup_is_case_sensitive_and_lists_available_places(place_card):
    s = place_card
    s.grid(places=[{"name": "P0", "x": 2.0, "y": 0.}, {"name": "P1", "x": 3.0, "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0.)

    # Place names are strictly case-sensitive: 'p1' must fail and list available places.
    wrong_case = s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "p1"})
    assert wrong_case["state"] == "error"
    assert "P0" in wrong_case["message"] and "P1" in wrong_case["message"]

    # Exact case match succeeds.
    exact = s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P1"})
    assert exact["state"] == "running", exact
    assert exact["tag_name"] == "P1"
    assert s.card._state.target == "P1"

    # Missing tag also lists available places.
    missing = s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P9"})
    assert missing["state"] == "error"
    assert "P0" in missing["message"] and "P1" in missing["message"]


def test_place_deadlock_allows_lateral_sidestep_below_pivot_floor_checked_by_static_map(place_card):
    """When front+pivot are deadlocked at last_clearance=0.08 m (< pivot_floor)
    by a blind-zone obstacle, a holonomic base may sidestep laterally if the side
    corridor is clear, and NavigationMap.clear() still checks static walls."""
    s = place_card
    s.card._config.half_width_m = 0.21
    s.card._config.reactive_rear_m = 0.24
    s.card._config.obstacle_stop_m = 0.60
    s.card._config.vx_max = 0.55
    s.card._config.vx_min = -0.55
    s.card._config.floor_vx = 0.25
    s.card._config.vy_max = 0.20
    s.card._config.floor_vy = 0.12
    s.card._config.use_lateral = True
    s.grid(places=[{"name": "P0", "x": 3.0, "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0.)
    assert s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P0"})["state"] == "running"

    # Inject a blind-zone low obstacle at f=0.08 m, r=+0.05 m (right of center):
    # last_clearance=0.08 < pivot_floor=0.45 and inside turn circle, left is clear.
    s.card._state.reactive.near_points = np.array([[0.08, 0.05, float("nan"), 0.0]])
    s.now[0] += .1
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0.)
    s.card._tick()
    vx, vy, *_, wz = s.packets[-1]["values"]
    assert vx == 0.0 and wz == 0.0 and vy == pytest.approx(0.12)

    # Now add a live-observed obstacle on the LEFT (y = +0.27 m in body frame)
    # alongside the low obstacle dead-center (f=0.08, r=0.0): clear_live() must veto
    # left sidestep and fall back to the checked right sidestep (vy == -0.12).
    assert s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P0"})["state"] == "running"
    s.card._state.reactive.near_points = np.array([[0.08, 0.0, float("nan"), 0.0]])
    s.card._state.reactive.side = 1  # prefers left first
    s.now[0] += .1
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0.)
    orig_decide = plugin.policy_mod.decide_command

    def with_left_wall(**kw):
        dec = orig_decide(**kw)
        dec.place_body_points = np.array([[0.0, 0.27]])
        return dec

    plugin.policy_mod.decide_command = with_left_wall
    try:
        s.card._tick()
    finally:
        plugin.policy_mod.decide_command = orig_decide
    vx2, vy2, *_, wz2 = s.packets[-1]["values"]
    assert vx2 == 0.0 and wz2 == 0.0 and vy2 == pytest.approx(-0.12)


@pytest.mark.parametrize("place_card", ["door"], indirect=True)
def test_place_static_map_guarded_reverse_escape_without_lidar_bounded_and_safe(place_card):
    """In place_route without LiDAR, front+pivot deadlock with no lateral escape
    allows bounded slow reverse (<= 0.20 m, respecting floor_vx) ONLY when BOTH
    near_points behind AND static NavigationMap behind are clear."""
    s = place_card
    s.card._config.half_width_m = 0.21
    s.card._config.reactive_rear_m = 0.24
    s.card._config.obstacle_stop_m = 0.60
    s.card._config.vx_max = 0.55
    s.card._config.vx_min = -0.55
    s.card._config.floor_vx = 0.25
    s.card._config.use_lateral = False
    s.card._config.reverse_escape_wait_s = 0.5

    def start_trapped(cells, rear_near=None):
        s.grid(cells=base64.b64encode(zlib.compress(cells.tobytes())).decode(),
               places=[{"name": "P0", "x": 3.0, "y": 0.}])
        s.now[0] += .1
        s.depth(distance=2.5)
        s.odom(0.0)
        s.pose(x=0., y=0., yaw=0.)
        assert s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P0"})["state"] == "running"
        pts = [[0.08, -0.10, float("nan"), 0.0], [0.08, 0.0, float("nan"), 0.0], [0.08, 0.10, float("nan"), 0.0]]
        if rear_near is not None:
            pts.append(rear_near)
        s.card._state.reactive.near_points = np.array(pts, dtype=float)

    # 1) Open static map behind + no rear near_points -> bounded reverse at -floor_vx (-0.25)
    #    stops cleanly once <= 0.20 m total backoff is consumed.
    open_cells = np.zeros((60, 80), dtype=np.int8)
    start_trapped(open_cells)
    rev_ticks = 0
    x = 0.0
    vx_odom = 0.0
    for _ in range(25):
        s.now[0] += .1
        s.depth(distance=2.5)
        s.odom(vx_odom)
        s.pose(x=x, y=0., yaw=0.)
        # Keep a fixed world-frame front box so we test the 0.20 m cap cleanly.
        s.card._state.reactive.near_points = np.array(
            [[0.08, -0.10, float("nan"), 0.0], [0.08, 0.0, float("nan"), 0.0], [0.08, 0.10, float("nan"), 0.0]]
        )
        s.card._tick()
        cmd_vx = s.packets[-1]["values"][0]
        if cmd_vx < 0.0:
            assert cmd_vx == pytest.approx(-0.25)
            rev_ticks += 1
        vx_odom = cmd_vx
        x += cmd_vx * 0.1
    assert 6 <= rev_ticks <= 9  # ~0.15-0.20 m at -0.25 m/s * 0.1 s/tick
    assert abs(x) <= 0.225
    assert s.packets[-1]["values"] == [0.] * 6

    # 2) Static wall directly behind robot (x <= -0.20 m, cols <= 18) -> VETOED!
    rear_wall = np.zeros((60, 80), dtype=np.int8)
    rear_wall[:, :18] = 100  # origin x=-2.0, res=0.1 -> col 18 is x=-0.20 m
    start_trapped(rear_wall)
    for _ in range(12):
        s.now[0] += .1
        s.depth(distance=2.5)
        s.odom(0.0)
        s.pose(x=0., y=0., yaw=0.)
        s.card._tick()
        assert s.packets[-1]["values"][0] == 0.0

    # 3) Remembered near_points obstacle behind tail (f=-0.30, r=0.0) -> VETOED!
    start_trapped(open_cells, rear_near=[-0.30, 0.0, float("nan"), 0.0])
    for _ in range(12):
        s.now[0] += .1
        s.depth(distance=2.5)
        s.odom(0.0)
        s.pose(x=0., y=0., yaw=0.)
        s.card._tick()
        assert s.packets[-1]["values"][0] == 0.0


@pytest.mark.parametrize("place_card", ["door"], indirect=True)
def test_place_rgbd_only_soft_guidance_and_full_ttl_without_lidar(place_card, monkeypatch):
    """Without 2D LiDAR, stale static obstacles must not hard-refuse start/motion,
    and full negotiated TTL + downstream max_obs_age_ms must prevent stutter brakes."""
    s = place_card
    # Simulate a pinched/stale static map where start and goal are surrounded by unknown/noise cells.
    cells = np.full((60, 80), -1, dtype=np.int8)
    cells[25:35, 22:55] = 0
    cells[28:32, 35:37] = 100  # Stale obstacle pinching the corridor in the saved map.
    s.grid(cells=base64.b64encode(zlib.compress(cells.tobytes())).decode(),
           places=[{"name": "P0", "x": 3.0, "y": 0.}])
    # Downstream driver declares max_obs_age_ms=1000, NO LiDAR connected.
    s.card._descriptor["rate"]["max_obs_age_ms"] = 1000
    s.card._config.max_depth_age_ms = None
    s.depth(distance=3.0)
    s.odom(0.0)
    s.pose(x=0.0, y=0.0, yaw=0.0)
    res = s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P0"})
    assert res["state"] == "running", res

    # Simulate 600 ms depth age (odom continuous, no LiDAR!) + 60 ms tick compute time:
    # must still emit forward velocity with full negotiated ttl_ms (not shrunk or braked).
    for _ in range(3):
        s.now[0] += 0.20
        s.odom(0.0)
    s.pose(x=0.1, y=0.0, yaw=0.0)
    decide = s.card._place_decision

    def slow_tick(*args):
        out = decide(*args)
        s.now[0] += 0.06
        return out

    monkeypatch.setattr(s.card, "_place_decision", slow_tick)
    s.card._tick()
    pkt = s.packets[-1]
    assert pkt["values"][0] > 0.0
    assert pkt["ttl_ms"] == s.card._ttl_ms


@pytest.mark.parametrize("place_card", ["door"], indirect=True)
def test_place_goal_position_lock_and_overshoot_capture(place_card):
    """Once inside goal tolerance during goal_yaw alignment, a 0.28 m jitter
    must keep ALIGNING instead of abandoning alignment; overshooting past a goal
    on final leg must lock arrival instead of triggering a 180-deg turnaround."""
    import math
    s = place_card
    cells = np.zeros((60, 80), dtype=np.int8)
    s.grid(cells=base64.b64encode(zlib.compress(cells.tobytes())).decode(),
           places=[{"name": "P0", "x": 1.5, "y": 0.0, "yaw": math.radians(90.0)}])
    s.depth(distance=2.5)
    s.odom(0.0)
    s.pose(x=0.0, y=0.0, yaw=0.0)
    assert s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P0"})["state"] == "running"

    # 1) Enter tolerance (0.10 m <= 0.20 m) facing 0 deg while goal_yaw is 90 deg -> ALIGNING.
    s.now[0] += 0.1
    s.depth(distance=2.5)
    s.odom(0.0)
    s.pose(x=1.40, y=0.0, yaw=0.0)
    s.card._tick()
    assert s.card._place_route.goal_position_locked is True
    assert s.card._last_decision.status == "aligning"

    # 2) Simulate 0.28 m localization jitter back to x=1.12 (goal_dist=0.38 m < 0.50 m unlock):
    #    must stay locked in ALIGNING rather than restarting approach.
    s.now[0] += 0.1
    s.depth(distance=2.5)
    s.odom(0.0)
    s.pose(x=1.12, y=0.0, yaw=0.0)
    s.card._tick()
    assert s.card._place_route.goal_position_locked is True
    assert s.card._last_decision.status == "aligning"
    assert s.packets[-1]["values"][0] == 0.0

    # 3) Large drift (> 0.50 m unlock, x=0.80 -> goal_dist=0.70 m) unlocks position.
    s.now[0] += 0.1
    s.depth(distance=2.5)
    s.odom(0.0)
    s.pose(x=0.80, y=0.0, yaw=0.0)
    s.card._tick()
    assert s.card._place_route.goal_position_locked is False

    # 4) Overshoot capture on final leg: pass at 0.28 m, then end 0.35 m PAST goal facing away
    #    (yaw_err = 180 deg > 105 deg) -> locks arrival instead of turning around to go back.
    s.now[0] += 0.1
    s.depth(distance=2.5)
    s.odom(0.0)
    s.pose(x=1.50, y=0.28, yaw=0.0)
    s.card._tick()
    assert s.card._place_route.final_approach_min_m == pytest.approx(0.28, abs=1e-3)

    s.now[0] += 0.1
    s.depth(distance=2.5)
    s.odom(0.0)
    s.pose(x=1.85, y=0.0, yaw=0.0)
    s.card._tick()
    assert s.card._place_route.goal_position_locked is True
    assert s.card._last_decision.status == "aligning"
    assert s.packets[-1]["values"][0] == 0.0


def test_place_fresh_lidar_keeps_full_ttl_across_700ms_map_pose_pause(place_card):
    """When verified 360-deg LiDAR is fresh and max_depth_age_ms is unset,
    a 700 ms map_pose pause (< 1500 ms pose_max_age_ms) must keep full ttl_ms
    and continuous forward motion without short_delivery or BLIND brakes."""
    s = place_card
    s.grid(places=[{"name": "P0", "x": 3.0, "y": 0.}])
    s.depth(distance=2.5)
    s.pose(x=0., y=0., yaw=0., pose_age_ms=30, match_age_ms=80)
    angles = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    lidar_pts = np.column_stack((3.5 * np.cos(angles), -3.5 * np.sin(angles))).astype(np.float32)
    lidar_meta = {"verified_mount": True, "far_returns": lidar_pts}
    s.card._store_lidar_scan(lidar_pts, lidar_meta, int(s.now[0] * 1000))
    assert s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P0"})["state"] == "running"

    s.now[0] += 0.70
    now_ms = int(s.now[0] * 1000)
    s.depth(distance=2.5)
    s.card._store_lidar_scan(lidar_pts, lidar_meta, now_ms)
    s.card._tick()
    pkt = s.packets[-1]
    assert pkt["values"][0] > 0.0
    assert pkt["ttl_ms"] == s.card._ttl_ms
    assert not s.card._uncertain_step
    assert s.card._place_route.recovery == ""

    # Still fail-closed once monotonic pose_max_age_ms (1500 ms) is exceeded.
    s.now[0] += 0.90
    now_ms = int(s.now[0] * 1000)
    s.depth(distance=2.5)
    s.card._store_lidar_scan(lidar_pts, lidar_meta, now_ms)
    s.card._tick()
    assert s.packets[-1]["values"] == [0.] * 6


def test_place_stamps_blocked_zone_and_replans_alternate_corridor_before_timeout(place_card):
    """When a closed door blocks the shorter corridor en route, navi must stamp a
    blocked zone after ~4.5 s (well before the 12 s blocked timeout), replan onto
    the alternate corridor, reset blocked_for_s, and continue navigating."""
    import time as real_time

    s = place_card
    # 80x60 grid at 0.1 m/cell (8 m x 6 m), origin (-2, -3).
    # Top corridor (y in [-1.5, -0.5] -> rows 15..25) is shorter; bottom corridor
    # (y in [1.0, 2.2] -> rows 40..52) is an open alternate route around a central island.
    cells = np.full((60, 80), 100, dtype=np.int8)
    cells[15:25, 15:65] = 0   # top corridor (y = -1.5 .. -0.5)
    cells[40:52, 15:65] = 0   # bottom corridor (y = +1.0 .. +2.2)
    cells[15:52, 15:27] = 0   # west connector (x = -0.5 .. +0.7)
    cells[15:52, 53:65] = 0   # east connector (x = +3.3 .. +4.5)
    s.grid(
        cells=base64.b64encode(zlib.compress(cells.tobytes())).decode(),
        places=[{"name": "P2", "x": 3.8, "y": -1.0}],
    )
    s.depth(distance=2.5)
    s.pose(x=0.0, y=-1.0, yaw=0.0)
    res = s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P2"})
    assert res["state"] == "running", res
    route = s.card._place_route
    assert max(p[1] for p in route.path) < 0.0

    # Block the shorter top corridor directly ahead (depth = 0.40 m) for ~5.0 s.
    replanned = False
    for _ in range(55):
        s.now[0] += 0.1
        s.depth(distance=0.40)
        s.pose(x=0.0, y=-1.0, yaw=0.0)
        s.card._tick()
        if route.blocked_zones:
            replanned = True
            break
    assert replanned, f"expected blocked_zone stamp before timeout, route_block_s={route.route_block_s}"
    assert route.blocked_replans == 1
    assert not s.card._state.failed_reason

    # Wait briefly for the background replan thread to install the alternate route.
    deadline = real_time.monotonic() + 2.0
    while route.recovery == "planning" and real_time.monotonic() < deadline:
        real_time.sleep(0.01)
    assert route.recovery == ""
    assert max(p[1] for p in route.path) >= 1.0, (route.blocked_zones, route.path)
    assert s.card._state.blocked_for_s == 0.0
    assert not s.card._state.failed_reason


def test_place_in_place_alignment_turn_does_not_stamp_fake_blocked_zone(place_card):
    """Rotating in place to face a waypoint behind the robot must not count as a blocked passage."""
    import math

    s = place_card
    s.grid(places=[{"name": "P2", "x": 3.5, "y": 0.0}])
    s.depth(distance=3.0)
    # Robot faces 180 deg away from P2 in completely clear space.
    s.pose(x=0.0, y=0.0, yaw=math.pi)
    res = s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P2"})
    assert res["state"] == "running", res
    route = s.card._place_route
    for _ in range(55):
        s.now[0] += 0.1
        s.depth(distance=3.0)
        s.pose(x=0.0, y=0.0, yaw=math.pi)
        s.card._tick()
    assert route.blocked_zones == [], f"unexpected fake blocked zones during turn: {route.blocked_zones}"
    assert route.route_block_s == 0.0


def test_place_cross_track_replan_is_non_blocking(place_card):
    """Moderate 1.5..2.5 m detour refreshes the route in background without hard-braking."""
    import time as real_time

    s = place_card
    s.grid(places=[{"name": "P2", "x": 3.5, "y": 0.0}])
    s.depth(distance=3.0)
    s.pose(x=0.0, y=0.0, yaw=0.0)
    res = s.card.dispatch("navi", {"action": "navigate_to_place", "tag_name": "P2"})
    assert res["state"] == "running", res
    route = s.card._place_route
    # Move 1.8 m off-track in open free space.
    s.now[0] += 0.1
    s.depth(distance=3.0)
    s.pose(x=0.5, y=1.8, yaw=0.0)
    s.card._tick()
    assert route.recovery == ""
    assert s.card._last_decision.status != plugin.policy_mod.BLIND
    deadline = real_time.monotonic() + 2.0
    while route.replanning and real_time.monotonic() < deadline:
        real_time.sleep(0.01)
    assert route.replanning is False
    assert route.recovery == ""


def test_dwa_threads_narrow_doorway_without_veering_into_room():
    """A 1.1 m doorway centered ahead should keep unified DWA driving straight through."""
    from plugins.navi import dwa as dwa_mod

    # Wall at f=0.95 m with an open 1.1 m doorway in r in [-0.55, +0.55].
    left_wall = np.column_stack([np.full(30, 0.95), np.linspace(0.56, 2.0, 30)])
    right_wall = np.column_stack([np.full(30, 0.95), np.linspace(-2.0, -0.56, 30)])
    res = dwa_mod.solve(
        np.vstack([left_wall, right_wall]),
        goal_yaw=0.0, goal_dist=2.0,
        v_cur=0.25, w_cur=0.0,
        v_max=0.35, w_max=0.65, v_floor=0.10, w_floor=0.10,
        half_width=0.33, rear=0.66, margin=0.04,
    )
    assert res is not None
    assert res.vx >= 0.15
    assert abs(res.wz) <= 0.20, f"expected straight doorway passage, got wz={res.wz:.3f}"


def test_open_turn_sign_prefers_goal_side_when_both_sides_feasible():
    from plugins.navi.local_esdf import LocalEsdf

    esdf = LocalEsdf()
    # Small obstacle right in front, both sides genuinely open (>= 0.38 m clearance), right slightly wider.
    pts = np.array([[0.35, 0.0], [0.35, 1.15], [0.35, -1.25]])
    esdf.update(pts, now_s=1.0)
    assert esdf.open_turn_sign(0.30, 0.08, goal_yaw_rad=0.5) == 1.0
    assert esdf.open_turn_sign(0.30, 0.08, goal_yaw_rad=-0.5) == -1.0


def test_place_controller_pivots_toward_open_side_on_front_block():
    """Unified place_controller pivots toward open space on front blocks without deadlocking."""
    import math
    from types import SimpleNamespace
    from plugins.navi import place_controller as pc, policy as P
    from plugins.navi.local_esdf import LocalEsdf

    cfg = P.Config(vx_max=0.40, wz_max=0.80, floor_vx=0.05, floor_wz=0.12,
                   half_width_m=0.28, clearance_margin_m=0.08)
    route = SimpleNamespace(
        local_esdf=LocalEsdf(), escape_turn_sign=0,
        turn_sign=0, blocked_zones=[], route_block_s=0.0,
        route_block_anchor=None, blocked_replans=0, replanning=False, recovery="",
    )
    # Front-right obstacle; left side is open.
    pts = np.vstack([
        np.column_stack([np.full(20, 0.45), np.linspace(-1.50, 0.15, 20)]),
    ])
    state = P.State(target="外面", mode="place")
    state.reactive.front_blocked = True
    dec = P.Decision([0.0] * 6, P.AVOIDING, "前向受阻",
                     distance_m=2.0, bearing=0.0, place_body_points=pts)
    out = pc.refine_place_decision(
        dec, route=route, config=cfg, state=state, depth={}, odom={"vx": 0.0, "vy": 0.0, "wz": 0.0},
        published_twist=(0.0, 0.0, 0.0), live_near_pts=pts, distance=2.0, yaw_err=0.0,
        on_final_leg=False, at_goal=False, onward=(2.0, 0.0), now=1.0, dt=0.1,
        depth_mount_required=False, clear_live=lambda t: True, clear_static=lambda t, o: True,
    )
    assert out.values[5] > 0.0  # pivots left toward open side

    # Large-angle (>85 deg) front block pivots toward open side instead of deadlocking.
    route.local_esdf = LocalEsdf()
    wall_front = np.column_stack([np.full(15, 0.55), np.linspace(-0.25, 0.25, 15)])
    state.reactive.front_blocked = True
    dec_blk = P.Decision([0.0] * 6, P.AVOIDING, "前向制动",
                         distance_m=2.0, bearing=0.0, place_body_points=wall_front)
    out_blk = pc.refine_place_decision(
        dec_blk, route=route, config=cfg, state=state, depth={}, odom={"vx": 0.0, "vy": 0.0, "wz": 0.0},
        published_twist=(0.0, 0.0, 0.0), live_near_pts=wall_front, distance=2.0,
        yaw_err=math.radians(140), on_final_leg=False, at_goal=False, onward=(-2.0, 0.0),
        now=1.1, dt=0.1, depth_mount_required=False,
        clear_live=lambda t: True, clear_static=lambda t, o: True,
    )
    assert out_blk.values[0] == 0.0 and out_blk.values[5] > 0.0


def test_open_turn_sign_scales_probe_offsets_for_wide_agv_chassis():
    """A wide AGV (half_width=0.55 m) must probe outside its own body width rather
    than sampling fixed 0.35 m indoor offsets."""
    from plugins.navi.local_esdf import LocalEsdf

    esdf = LocalEsdf()
    # Wall blocking right flank at y=-0.70 m; left flank is completely open.
    right_wall = np.column_stack([np.linspace(0.0, 0.9, 20), np.full(20, -0.70)])
    esdf.update(right_wall, now_s=1.0)
    assert esdf.open_turn_sign(radius_m=0.55, safety_margin_m=0.08) == 1.0


def test_place_navigation_binds_lidar_only_wheeled_robot_without_depth_camera(place_card):
    """A wheeled robot with only a verified 2D/3D LiDAR (no depth camera) can
    bind and start place navigation with data/navigation-map + sensor/pointcloud."""
    s = place_card
    node = s.card._node
    bound, err = s.card._bind_inputs(
        node,
        ["/pointcloud_slam/navigation_map", "/base/laser_scan/points"],
        input_bindings={
            "/pointcloud_slam/navigation_map": "data/navigation-map",
            "/base/laser_scan/points": "sensor/pointcloud",
        },
        scan_info={"/base/laser_scan/points": {
            "schema": "motus.scan/1",
            "frame_id": "base_link",
            "mount_to_base": {"x": 0.0, "y": 0.0, "yaw": 0.0, "source": "measured"},
        }},
    )
    assert err == ""
    assert bound["navigation_map"] == "/pointcloud_slam/navigation_map"
    assert bound["lidar"] == "/base/laser_scan/points"
    assert bound["depth_map"] == ""


def test_dwa_high_speed_initiates_early_detour_at_1_8m():
    """At 0.9 m/s cruise speed, DWA probes ~2.0 m ahead and curves around a
    centerline obstacle at 1.8 m instead of waiting until 1.15 m."""
    from plugins.navi import dwa as dwa_mod

    # Obstacle dead ahead at f=1.80 m, r in [-0.25, +0.25], open space on both sides.
    obs = np.column_stack((np.full(11, 1.80), np.linspace(-0.25, 0.25, 11)))
    res = dwa_mod.solve(
        obs,
        goal_yaw=0.0, goal_dist=4.0,
        v_cur=0.90, w_cur=0.0,
        v_max=0.95, w_max=0.80, v_floor=0.10, w_floor=0.08,
        half_width=0.28, rear=0.50, margin=0.04,
        nominal_v=0.90, nominal_w=0.0,
    )
    assert res is not None
    assert abs(res.wz) >= 0.12, f"expected early proactive curve at 1.8m, got wz={res.wz:.3f}"


def test_proactive_path_blockage_stamps_zone_after_persistence_without_stopping():
    """A full-corridor blockage 2.0 m ahead triggers proactive background replan
    after 0.8 s, while a narrow obstacle in a wide open room does not."""
    from plugins.navi import policy as policy_mod
    from plugins.navi.map_planner import NavigationMap
    from plugins.navi.place_controller import PlaceRoute, detect_proactive_path_blockage

    def _mk_map(cells, res=0.05):
        h, w = cells.shape
        return NavigationMap({
            "schema": "motus.navigation_map/1", "available": True,
            "map_id": "m", "revision": 1, "segment_id": "s", "frame_id": "map",
            "width": w, "height": h, "resolution_m": res,
            "origin": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            "cells": base64.b64encode(zlib.compress(cells.astype(np.int8).tobytes())).decode(),
            "places": [],
        }, radius_m=0.28)

    # Narrow 1.0 m corridor along y=1.5 m (walls at y=0.9 m and y=2.1 m).
    res = 0.05
    w, h = 120, 60  # 6.0 m x 3.0 m
    cells = np.full((h, w), 100, dtype=np.int8)
    cells[18:42, 6:114] = 0  # y in [0.9, 2.1] m free
    nav_map = _mk_map(cells, res=res)
    route = PlaceRoute(nav_map, [(0.8, 1.5), (4.8, 1.5)], index=1)
    cfg = policy_mod.Config(half_width_m=0.28, clearance_margin_m=0.05)
    state = policy_mod.State(target="P0")

    # Full-width barrier across corridor at x = 2.8 m (2.0 m ahead of robot at x=0.8, yaw=0).
    ys = np.linspace(-0.55, 0.55, 23)
    barrier = np.column_stack((np.full_like(ys, 2.0), ys))
    dec = policy_mod.Decision([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], policy_mod.APPROACHING, "moving",
                              place_body_points=barrier)

    # Single tick (0.1 s) does not trigger yet (filters transient crossings).
    assert detect_proactive_path_blockage(
        dec, route=route, config=cfg, state=state, x=0.8, y=1.5, yaw=0.0,
        goal_dist=4.0, at_goal=False, was_recovering=False, dt=0.1,
    ) is False

    triggered = False
    for _ in range(10):
        if detect_proactive_path_blockage(
            dec, route=route, config=cfg, state=state, x=0.8, y=1.5, yaw=0.0,
            goal_dist=4.0, at_goal=False, was_recovering=False, dt=0.1,
        ):
            triggered = True
            break
    assert triggered is True
    assert len(route.blocked_zones) == 1
    assert 2.3 <= route.blocked_zones[0][0] <= 3.1

    # Wide open room (6 m x 6 m) with a small 0.30 m chair ahead: lateral bypass is free -> no global replan!
    wide_cells = np.zeros((120, 120), dtype=np.int8)
    wide_map = _mk_map(wide_cells, res=res)
    wide_route = PlaceRoute(wide_map, [(0.8, 3.0), (4.8, 3.0)], index=1)
    chair = np.column_stack((np.full(7, 2.0), np.linspace(-0.15, 0.15, 7)))
    dec_chair = policy_mod.Decision([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], policy_mod.APPROACHING, "moving",
                                    place_body_points=chair)
    for _ in range(12):
        assert detect_proactive_path_blockage(
            dec_chair, route=wide_route, config=cfg, state=state, x=0.8, y=3.0, yaw=0.0,
            goal_dist=4.0, at_goal=False, was_recovering=False, dt=0.1,
        ) is False
    assert wide_route.blocked_zones == []


def test_backed_up_against_charging_dock_pulls_forward_before_pivoting():
    """When backed up close to a rear wall/charging dock and asked to pivot in
    place, refine_place_decision must pull forward into open space first."""
    import math
    from plugins.navi import policy as policy_mod
    from plugins.navi.map_planner import NavigationMap
    from plugins.navi.place_controller import PlaceRoute, refine_place_decision

    cells = np.zeros((80, 80), dtype=np.int8)
    nav_map = NavigationMap({
        "schema": "motus.navigation_map/1", "available": True,
        "map_id": "m", "revision": 1, "segment_id": "s", "frame_id": "map",
        "width": 80, "height": 80, "resolution_m": 0.05,
        "origin": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        "cells": base64.b64encode(zlib.compress(cells.tobytes())).decode(),
        "places": [],
    }, radius_m=0.35)
    route = PlaceRoute(nav_map, [(1.0, 2.0), (1.0, 3.5)], index=1)
    cfg = policy_mod.Config(half_width_m=0.275, vx_max=0.30, wz_max=0.80, floor_vx=0.10, floor_wz=0.15)
    state = policy_mod.State(target="外面")
    # Charging dock behind the robot at x = -0.48 m (inside rear_sweep_r ~ 0.71 m), front open.
    rear_dock = np.column_stack((np.full(9, -0.48), np.linspace(-0.25, 0.25, 9)))
    dec = policy_mod.Decision([0.0, 0.0, 0.0, 0.0, 0.0, 0.60], policy_mod.ALIGNING, "turning",
                              place_body_points=rear_dock)
    out = refine_place_decision(
        dec,
        route=route, config=cfg, state=state, depth=None, odom={"vx": 0.0, "vy": 0.0, "wz": 0.0},
        published_twist=(0.0, 0.0, 0.0), live_near_pts=rear_dock, distance=2.0,
        yaw_err=math.radians(150), on_final_leg=False, at_goal=False, onward=(1.0, 3.5),
        now=1.0, dt=0.1, depth_mount_required=False,
        clear_live=lambda t: True, clear_static=lambda t, o: True,
    )
    assert out.values[0] >= 0.10, f"expected forward pull-out away from rear dock, got {out.values}"
    assert out.values[5] == 0.0
