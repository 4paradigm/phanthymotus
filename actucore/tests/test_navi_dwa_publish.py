"""DWA plans and their bounded publication through the real JSON writer."""
import json
import logging
import queue
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from navi_acquisition import acquired_scene, paired_step
from plugins.navi import dwa, local_path, motion, plugin, policy
from test_navi_dwa_integration import advance_case, card_for_case, observation_case, observe_selector


def observation_card(monkeypatch, *, body=True, live_target=False, mount_forward=None,
                     confirm_stamps=(700, 800, 900), detector_timestamp=True, target_range=None, target="person"):
    config, state, depth, odom = observation_case(body=body)
    if target_range is not None:
        depth["map"][:160] = target_range
        depth["source_stamp_ns"] = depth["capture_ms"] * 10**6
    if mount_forward is not None:
        mount = config.scan_geometry.base_from_optical.copy()
        mount[0, 3] = mount_forward
        config.scan_geometry = replace(config.scan_geometry, base_from_optical=mount)
    objects = None
    if live_target:
        state.target = target
        objects = {"timestamp": 1., "count": 1, "objects": [
            {"name": target, "position": [0., -.6], "confidence": .95}]}
        if not detector_timestamp:
            del objects["timestamp"]
        # Establish the measured target on the 5 m background above the
        # 2 m obstacle using earlier detector frames.
        for stamp in confirm_stamps:
            paired_step(state.tracker.step,
                detections=(dict(objects, timestamp=stamp / 1000) if detector_timestamp else objects),
                depth=dict(depth, frame_id=stamp, capture_ms=stamp,
                           control_ms=stamp, source_stamp_ns=stamp * (10**6 if target_range is not None else 1)),
                target=state.target, config=config, ego=(0., 0., 0.),
                ego_measured=True, dt=.1)
        state.goal_anchor = None
        state.escape_side = 1.
        policy._remember_detour_goal(state, config, state.tracker.track, odom)
        state.escape_side = 0.
    card, packets = card_for_case(monkeypatch, config, state, depth, odom)
    clock = [1000]
    snapshot = [acquired_scene(objects, depth, odom, 1000)]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0] / 1000)
    monkeypatch.setattr(plugin.time, "monotonic", lambda: clock[0] / 1000)
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: snapshot[0])
    return card, packets, clock, snapshot


def selected_card(monkeypatch, *, body=True, live_target=False):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=body, live_target=live_target)
    message = card.next_command()
    assert card._last_decision.dwa_acceptance is not None
    assert any(message["values"])
    return card, packets, clock, snapshot, message


def advance_snapshot(snapshot, clock, stamp, *, obstacle=False, vx=.1, record_speed=False):
    objects, depth, odom, target_ms = snapshot[0]
    image = depth["map"].copy()
    if obstacle:
        image[220:370, 302:338] = .25
    clock[0] = stamp
    odom = dict(odom, vx=vx, received_ms=stamp, source_sample_id=stamp)
    if record_speed:
        odom["velocity_history"] = (*odom.get("velocity_history", ()), (stamp, stamp, (vx, odom["vy"], odom["wz"])))
    snapshot[0] = (objects, dict(depth, map=image, frame_id=stamp, capture_ms=stamp,
                                 control_ms=stamp, source_stamp_ns=stamp),
                   odom, target_ms)


@pytest.mark.parametrize("scene", ["still", "real-slip", "flat", "repeated"])
def test_stationary_depth_can_calibrate_lateral_pose_without_changing_speed(monkeypatch, scene):
    card, _, clock, _ = observation_card(monkeypatch, body=False)
    card._state.target = ""
    card._config.use_lateral = True
    intrinsics = card._config.local_geometry.horizontal
    card._config.depth_intrinsics = intrinsics
    image = np.full((480, 640), 1.)
    if scene != "flat":
        image[:, 180:460] = 3.
    fx, _ = intrinsics.for_width(image.shape[1])
    speed = .0355
    for ms in range(1000, 1601, 50):
        clock[0] = ms
        payload = {"schema": "motus.odom/1", "stamp_ms": ms, "frame": "body",
                   "twist": [0., speed, None, None, None, 0.], "pose": None,
                   "units": {"linear": "m/s", "angular": "rad/s", "length": "m"}}
        card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))
        if (ms - 1000) % 300 == 0:
            shift = round(fx * speed * (ms - 1000) / 1000) if scene == "real-slip" else 0
            source = 1000 if scene == "repeated" else ms
            card._set_depth_map(np.roll(image, shift, axis=1), capture_ms=source)

    _, _, odom, _ = plugin.NaviPlugin._observation_snapshot(card, with_capture_timing=True)
    assert odom["vy"] == speed
    assert odom["velocity_history"][-1][2][1] == speed
    assert odom.get("lateral_pose_bias", 0.) == pytest.approx(speed if scene == "still" else 0.)


@pytest.mark.parametrize("first,last,yaw,settled", [
    (1005, 1010, 0., True), (995, 1010, 0., False),
    (1005, 1005, 0., False), (1005, 1010, .4, False)])
def test_source_switch_shortens_hold_only_after_measured_stop(monkeypatch, first, last, yaw, settled):
    card, _, clock, snapshot = observation_card(monkeypatch)
    state = card._state
    state.motion_source = "command"
    state.commanded = (.15, 0., 0.)
    # The guard brackets a real stop write; a preview cannot stop the chassis.
    card._publish_command(card.next_command())
    assert "等待底盘停稳" in card._last_decision.reason
    advance_snapshot(snapshot, clock, 1010, vx=0.)
    odom = snapshot[0][2]
    odom.update(stamp_ms=last, velocity_history=((first, first, (0., 0., 0.)), (last, last, (0., 0., yaw))))
    card.next_command()
    assert (state.feedback_guard_s == 0.) == settled


@pytest.mark.parametrize("timing", ["speed_field", "sample_receipt", "declared_receipt"])
@pytest.mark.parametrize("samples,settled", [
    ([(1010, 1005, 0.), (1050, 1040, 0.), (1060, 1040, 0.)], True),
    ([(1050, 1010, 0.), (1050, 1040, 0.)], False),  # Queue drained together.
    ([(1010, 995, 0.), (1050, 1040, 0.)], False),
    ([(1010, 1005, 0.), (1050, 1005, 0.)], False),
    ([(1010, 1005, 0.), (1050, None, 0.)], False),
    ([(1010, 1005, 0.), (1050, 1040, .4)], False),
])
def test_received_speed_recovery_uses_driver_speed_updates(monkeypatch, samples, settled, timing):
    card, _, clock, snapshot = observation_card(monkeypatch)
    state = card._state
    state.motion_source = "command"
    state.commanded = (.15, 0., 0.)
    card._publish_command(card.next_command())
    assert "等待底盘停稳" in card._last_decision.reason
    if timing == "declared_receipt":
        card._odom_interface = {"timing": {"stamp_source": "received"}}
    for receipt, speed_stamp, yaw in samples:
        clock[0] = receipt
        vendor = {} if timing == "declared_receipt" else {"stamp_source": "received"}
        if timing == "speed_field":
            vendor["sample_timestamps_ms"] = {"speed": speed_stamp}
        payload = dict(schema="motus.odom/1", frame="body", vendor=vendor,
                       stamp_ms=receipt if timing == "speed_field" else speed_stamp,
                       twist=[0., 0., None, None, None, yaw])
        card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))
    clock[0] = 1070
    objects, depth, _, receipt = snapshot[0]
    odom = plugin.NaviPlugin._observation_snapshot(card, with_capture_timing=True)[2]
    assert "stamp_ms" not in (odom or {})
    snapshot[0] = objects, dict(depth, control_ms=1070), odom, receipt
    card.next_command()
    assert (state.feedback_guard_s == 0.) == settled


@pytest.mark.parametrize("update", [{"valid": False}, {"twist": [None, None, None, None, None, 0.]}])
def test_invalid_or_partial_speed_cannot_confirm_standstill(monkeypatch, update):
    card, _, clock, snapshot = observation_card(monkeypatch)
    for receipt in (1010, 1050):
        clock[0] = receipt
        payload = dict(schema="motus.odom/1", frame="body", stamp_ms=receipt - 5,
                       twist=[0., 0., None, None, None, 0.], vendor={"stamp_source": "received"})
        payload.update(update)
        card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))
    odom = plugin.NaviPlugin._observation_snapshot(card, with_capture_timing=True)[2]
    assert "received_speed_pair" not in odom
    objects, depth, _, receipt = snapshot[0]
    snapshot[0] = objects, dict(depth, control_ms=1050), odom, receipt
    card.next_command()
    assert not card._state.uses_received_speed


@pytest.mark.parametrize("late_repeat", [False, True])
def test_lost_received_speed_holds_after_source_guard_expires(monkeypatch, late_repeat):
    card, _, clock, snapshot = observation_card(monkeypatch)
    objects, depth, odom, receipt = snapshot[0]
    snapshot[0] = objects, depth, dict(odom, received_speed_ms=1000), receipt
    card.next_command()
    for stamp in range(1100, 2400, 100):
        clock[0] = stamp
        # An old speed payload may arrive after a transport stall.
        repeat = dict(odom, received_speed_ms=1000, received_ms=stamp) if late_repeat else None
        snapshot[0] = objects, dict(depth, frame_id=stamp, control_ms=stamp), repeat, receipt
        card.next_command()
    assert card._state.feedback_guard_s == 0.
    assert card._last_decision.reason == "运动反馈已到期，停车等待新速度"
    assert not any(card._last_decision.values)


@pytest.mark.parametrize("event", ["clear", "source_switch", "registration_missing", "obstacle", "long_gap", "target"])
def test_search_turn_uses_its_checked_window_through_a_speed_miss(monkeypatch, event):
    card, packets, clock, snapshot = observation_card(monkeypatch)
    card._command_timer = object()
    config, state = card._config, card._state
    config.use_obstacle_history = False
    state.goal_anchor = None
    state.commanded = (0., 0., 0.)
    state.missing_frames = config.lost_frames - 1
    _, depth, odom, _ = snapshot[0]
    clear = np.full_like(depth["map"], 5.)
    objects = {"timestamp": 1.0, "objects": []}
    measured = dict(odom, vx=0., received_speed_ms=1000,
                    velocity_history=((1000, 1000, (0., 0., 0.)),))
    snapshot[0] = acquired_scene(objects, dict(depth, map=clear), measured, 1000)
    card._tick()
    first, = packets
    assert first["values"][5] and not any(first["values"][:5])
    window = card._scheduled_command
    assert state.search_feedback_ms == 1000

    stamp = {"source_switch": 1310, "registration_missing": 1330, "long_gap": 1450}.get(event, 1100)
    clock[0] = stamp
    frame = clear.copy()
    if event == "obstacle":
        frame[220:370, 302:338] = .25
    if event == "target":
        objects = {"timestamp": 1.1, "objects": [
            {"name": "person", "position": [0., 0.], "confidence": .95}]}
    invalid = dict(vx=None, vy=None, wz=None, received_ms=stamp, received_speed_ms=None,
                   velocity_history=(*measured["velocity_history"], (stamp, stamp, None)))
    if event == "registration_missing":
        invalid = dict(vx=0., vy=0., wz=0., received_speed_ms=1000)
    snapshot[0] = acquired_scene(objects, dict(depth, map=frame, frame_id=stamp, capture_ms=stamp,
                                 control_ms=stamp, source_stamp_ns=stamp), invalid, stamp)
    card._tick()
    if event == "clear":
        assert packets == [first]
        assert card._scheduled_command is window
        assert state.searched_rad == pytest.approx(.1 * abs(first["values"][5]))
        clock[0] = 1200
        normal = dict(measured, received_ms=1200, received_speed_ms=1200, source_sample_id=1200,
                      velocity_history=(*invalid["velocity_history"], (1200, 1200, (0., 0., 0.))))
        snapshot[0] = acquired_scene(objects, dict(depth, map=clear, control_ms=1200), normal, stamp)
        card._tick()
        assert len(packets) == 2 and packets[-1]["values"] == first["values"]
    else:
        assert len(packets) == 2 and not any(packets[-1]["values"])


@pytest.mark.parametrize("body", [True, False], ids=["direct", "scheduled"])
def test_selected_route_first_write_reuses_unchanged_planning_proof(monkeypatch, body):
    card, packets, _, _, message = selected_card(monkeypatch, body=body, live_target=True)
    origin = card._staged_dwa_command[1]
    assert origin.acceptance.route_points
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: pytest.fail("publisher sampled a new scene"))
    if body:
        card._publish_command(message)
    else:
        assert card._stage_command(message, card._output_epoch)
    packet, = packets
    assert packet["values"] == message["values"]
    assert packet["obs_stamp_ms"] == message["obs_stamp_ms"]
    assert packet["stamp_ms"] + packet["ttl_ms"] == message["stamp_ms"] + message["ttl_ms"]


@pytest.mark.parametrize("detector_missing", [False, True])
def test_committed_arc_sees_a_new_obstacle_at_the_next_plan(monkeypatch, detector_missing):
    card, packets, clock, snapshot, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    advance_snapshot(snapshot, clock, 1100, obstacle=True)
    if detector_missing:
        _, depth, odom, _ = snapshot[0]
        snapshot[0] = acquired_scene({"timestamp": 1.1, "objects": []}, depth, odom, 1100)
    card._dispatch_command()
    assert packets[-1]["values"] == first["values"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] == first["stamp_ms"] + first["ttl_ms"]
    card._tick()
    assert 0. <= packets[-1]["values"][0] < first["values"][0]
    new_guard = card._last_decision.dwa_acceptance.motion_guard
    assert new_guard.trace.stopped and new_guard.check.accepted


def test_followup_prefers_the_already_published_route(monkeypatch):
    card, packets, clock, snapshot, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    assert len(packets) == 1
    original = card._wire_dwa_origin.acceptance
    advance_snapshot(snapshot, clock, 1100, vx=first["values"][0])
    next_message = card.next_command()
    assert card._state.dwa_trace.get("retained_route")
    assert card._state.dwa_trace["select_calls"] == 1
    assert card._state.dwa_trace["sampled_candidates"] <= 3
    assert next_message["values"][0] > 0.
    assert len(card._last_decision.dwa_acceptance.route_points) == len(original.route_points)


def test_latest_only_detour_can_keep_its_checked_route_after_the_obstacle_leaves_view(monkeypatch):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    card._config.use_obstacle_history = False
    first = card.next_command()
    assert card._stage_command(first, card._output_epoch)
    assert card._wire_dwa_origin.acceptance.passage_exit is None
    advance_snapshot(snapshot, clock, 1100, vx=first["values"][0])
    snapshot[0][1]["map"].fill(5.)

    following = card.next_command()

    assert card._state.dwa_trace.get("retained_route")
    assert card._last_decision.dwa_acceptance.motion_guard.check.accepted
    assert not card._last_decision.dwa_acceptance.motion_guard.remembered
    assert card._stage_command(following, card._output_epoch)
    assert packets[-1]["values"][0] > 0.


def test_retained_route_budget_does_not_start_searching_alternate_paths(monkeypatch):
    card, _, clock, snapshot, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    advance_snapshot(snapshot, clock, 1100, vx=first["values"][0])
    attempted = []

    def timeout(depth, config, state, route, *args, **kwargs):
        attempted.append(kwargs.get("follow_published", False))
        state.dwa_trace["fallback_reason"] = "search_deadline"
        return None

    monkeypatch.setattr(policy, "_dwa_detour", timeout)
    candidate = card.next_command()
    assert attempted == [True]
    assert card._state.dwa_trace["wait_for_committed_route"]
    assert not any(candidate["values"])


@pytest.mark.parametrize("lost_target", [False, True])
def test_stopped_detour_rechecks_the_same_route_before_new_motion(monkeypatch, lost_target):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    card._config.use_obstacle_history = False
    first = card.next_command()
    assert card._stage_command(first, card._output_epoch)
    committed = card._state.committed_route
    side = card._state.escape_side
    assert committed is not None and committed.route_points

    clock[0] = 1050
    card._cancel_scheduled_motion(stop=(1050, "new depth must be checked", False),
                                  dwa_reason="target_missing" if lost_target else "footprint_collision")
    assert not any(packets[-1]["values"])
    advance_snapshot(snapshot, clock, 1100, vx=0.)
    objects, depth, odom, _ = snapshot[0]
    if lost_target:
        snapshot[0] = acquired_scene({"timestamp": 1.1, "objects": []}, depth, odom, 1100)

    attempts = []

    def blocked(depth, config, state, route, *args, **kwargs):
        attempts.append(kwargs.get("follow_published", False))
        state.dwa_trace["fallback_reason"] = "no_admissible_candidates"
        return None

    with monkeypatch.context() as patch:
        patch.setattr(policy, "_dwa_detour", blocked)
        stop = card.next_command()
        assert attempts == [True]
        assert not any(stop["values"])
        assert card._state.committed_route is committed
        assert card._state.escape_side == side

    advance_snapshot(snapshot, clock, 1200, vx=0.)
    _, depth, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene(dict(objects, timestamp=1.2), depth, odom, 1200)
    resumed = card.next_command()
    assert card._state.dwa_trace.get("retained_route")
    assert resumed["values"][0] > 0.
    assert card._stage_command(resumed, card._output_epoch)
    assert packets[-1]["values"][0] > 0.


def test_retained_route_with_no_target_range_reaches_the_wire(monkeypatch):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    card._config.use_obstacle_history = False
    assert card._stage_command(card.next_command(), card._output_epoch)
    committed = card._state.committed_route
    assert committed is not None

    card._state.goal_anchor = None
    card._state.tracker.track = None
    advance_snapshot(snapshot, clock, 1100)
    _, depth, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene({"timestamp": 1.1, "objects": []}, depth, odom, 1100)
    message = card.next_command()

    assert card._last_decision.distance_m is None
    assert card._state.dwa_trace.get("retained_route")
    assert card._stage_command(message, card._output_epoch)
    assert len(packets) == 2 and packets[-1]["values"][0] > 0.


@pytest.mark.parametrize("fresh", [False, True])
def test_original_depth_window_expires_before_a_replacement_plan(monkeypatch, fresh):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    card._descriptor["rate"]["max_obs_age_ms"] = 100
    card._tick()
    first, = packets
    assert first["stamp_ms"] + first["ttl_ms"] == 1100
    clock[0] = 1100
    card._dispatch_command()
    assert packets == [first] and card._scheduled_command is None
    if fresh:
        advance_snapshot(snapshot, clock, 1110, vx=first["values"][0])
        objects, depth, odom, _ = snapshot[0]
        snapshot[0] = acquired_scene(dict(objects, timestamp=1.11), depth, odom, 1110)
        card._tick()
        assert packets[-1]["values"][0] > 0. and packets[-1]["obs_stamp_ms"] == 1110
    else:
        objects, depth, odom, receipt = snapshot[0]
        snapshot[0] = objects, dict(depth, control_ms=1100), odom, receipt
        card._tick()
        assert not any(any(packet["values"]) for packet in packets[1:])


@pytest.mark.parametrize("after", ["stop", "expired", "new_depth", "new_rgb", "foreign_frame",
                                   "unregistered_rgb", "stale_depth", "during_encode", "revised_pose"])
def test_view_projects_only_the_live_wire_route_on_its_own_exposure(monkeypatch, after):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    objects, depth, odom, receipt = snapshot[0]
    ns = receipt * 10**6
    if after == "revised_pose":
        from plugins.navi.odom import PlanarPose

        capture = PlanarPose(receipt - 10, ("map",), 0., 0., 0.)
        current = PlanarPose(receipt, ("map",), .001, 0., .001)
        ns = capture.stamp_ns
        card._obstacle_poses.extend(((ns, capture), (current.stamp_ns, current)))
        depth = dict(depth, capture_ms=capture.stamp_ms, obstacle_capture_pose=capture)
        odom = dict(odom, obstacle_pose=current, motion_pose=current)
    ground = np.zeros_like(depth["map"], dtype=bool)
    ground[400:] = True
    snapshot[0] = objects, dict(depth, source_stamp_ns=ns, ground=ground), odom, receipt
    card._depth_vendor = dict(timestamp_semantics="source_capture_mapped",
        clock_reference=dict(domain_id="test", clock_id="host_realtime", timestamp_basis="host_realtime"))
    card._depth_map, card._depth_ground = depth["map"], ground
    card._depth_ms, card._depth_source_ns = receipt, ns
    card._depth_coordinate_frame = card._view_registered_frame = "front_optical"
    card._ttl_ms = 32  # The published packet expires ahead of the plan and hardware watchdog.
    image = SimpleNamespace(data=b"original RGB", header=SimpleNamespace(
        frame_id="front_optical", stamp=SimpleNamespace(sec=ns // 10**9, nanosec=ns % 10**9)))
    card._on_image(image)
    message = card.next_command()
    assert card._stage_command(message, card._output_epoch)
    assert len(packets) == 1 and packets[0]["values"][0] > 0.
    original = card._wire_dwa_origin.acceptance.route_points
    card._state.view_detour = local_path.Detour(None, ((0., 0.), (.3, -.2)), card._config.local_geometry)
    card._view_queue, card._view_hz = queue.Queue(maxsize=1), 10

    def view():
        card._view_next_at = 0.
        card._publish_view()
        return card._view_queue.get_nowait()

    first = view()
    assert first["jpeg"] == b"original RGB"
    if after == "revised_pose":
        # Rotating about the chassis also moves the front camera's grid origin.
        lever = card._config.local_geometry.lens_front_offset
        c, s = np.cos(current.yaw), np.sin(current.yaw)
        expected = [(current.x + (lever + x) * c + y * s - lever, -(lever + x) * s + y * c)
                    for x, y in original]
        np.testing.assert_allclose(first["executing"].points, expected, atol=1e-10)
        card._obstacle_poses[0] = ns, replace(capture, x=.1)
        assert view()["executing"] is None
        return
    assert first["executing"].points == original
    if after == "during_encode":
        from plugins.navi import view as view_mod

        rendered, emitted = [], []
        card._view_stop = threading.Event()
        card._view_publisher = SimpleNamespace(publish=emitted.append)
        monkeypatch.setattr(view_mod, "render", lambda **kwargs: rendered.append(kwargs["executing"]))

        def encode(_):
            card._publish_command(card._command_message([0.]*6, clock[0]/1000, clock[0]))
            card._view_stop.set()
            return b"stale overlay"

        monkeypatch.setattr(view_mod, "encode", encode)
        card._view_queue.put(first)
        card._view_worker()
        assert len(rendered) == 1 and rendered[0].points == original
        assert not emitted and not any(packets[-1]["values"])
        return
    if after == "stop":
        card._publish_command(card._command_message([0.]*6, clock[0]/1000, clock[0]))
        assert not any(packets[-1]["values"])
    elif after == "expired":
        clock[0] = packets[0]["stamp_ms"] + packets[0]["ttl_ms"]
    elif after == "new_depth":
        card._depth_source_ns += 1
    elif after == "stale_depth":
        card._depth_source_ns -= card._config.depth_age_limit_ms * 10**6
    elif after == "unregistered_rgb":
        card._view_registered_frame = None
    else:
        if after == "new_rgb":
            image.header.stamp.nanosec += 1
        else:
            image.header.frame_id = "other_optical"
        card._on_image(image)
    after_view = view()
    assert after_view["executing"] is None
    assert after_view["jpeg"] == b"original RGB"
    if after == "stale_depth":
        assert after_view["corridor_input"] is None


@pytest.mark.parametrize("blocked", [False, True])
def test_plan_holds_after_loss_of_required_speed_feedback(monkeypatch, blocked):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    card._config.use_obstacle_history = False
    packet = card.next_command()
    assert card._stage_command(packet, card._output_epoch)
    work = card._scheduled_command
    expiry = work.expires_ms
    advance_snapshot(snapshot, clock, 1080, obstacle=blocked)
    objects, depth, odom, receipt = snapshot[0]
    snapshot[0] = objects, depth, dict(odom, vx=None, vy=None, wz=None), receipt

    card._tick()

    assert packets[-1]["values"] == [0.] * 6
    assert card._scheduled_command is None
    assert work.expires_ms == expiry


def planned_camera_card(monkeypatch, *, target_missing=False, mounted=False):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    state, config = card._state, card._config
    state.motion_source = "command"
    objects, depth, _, received = snapshot[0]
    if target_missing:
        objects = {"timestamp": .95, "objects": []}
        received = 950
    snapshot[0] = objects, depth, None, received
    geometry = config.local_geometry
    if mounted:
        state.use_body_mount = True
        matrix = geometry.base_from_optical.copy()
        geometry = geometry.mounted(matrix)
        snapshot[0] = objects, dict(depth, body_mount_required=True, body_from_optical=matrix,
                                    mount_accuracy_validated=True), None, received
    route = local_path.Detour(None, ((0., 0.), (.7, 0.), (1.2, .65)), geometry)

    def select_camera_arc(**kwargs):
        state.active_scan.observe_single(kwargs["depth"], geometry,
                                         config.depth_age_limit_ms, clock[0])
        state.active_scan.observed_grid()
        _, _, _, status, reason = policy._use_camera_route(state, route, (.18, 0., -.08),
                                                         corner_only=target_missing)
        return policy.Decision([.18, 0., 0., 0., 0., -.08], status, reason,
                               distance_m=None if target_missing else 3.)

    monkeypatch.setattr(policy, "step", select_camera_arc)
    return card, packets, clock, snapshot


@pytest.mark.parametrize("mounted", [False, True])
def test_camera_first_write_uses_configured_age_without_a_driver_declaration(monkeypatch, mounted):
    card, packets, _, _ = planned_camera_card(monkeypatch, mounted=mounted)
    card._descriptor["rate"].pop("max_obs_age_ms")
    card._config.max_obs_age_ms = 150
    message = card.next_command()
    assert any(message["values"])
    assert card._staged_forward_check[1].camera_passage is not None
    assert card._stage_command(message, card._output_epoch)
    packet, = packets
    assert packet["stamp_ms"] + packet["ttl_ms"] == packet["obs_stamp_ms"] + card._config.max_obs_age_ms


def test_camera_corner_without_target_uses_depth_stamp_for_admission(monkeypatch):
    card, packets, _, snapshot = planned_camera_card(monkeypatch, target_missing=True)
    message = card.next_command()
    check = card._staged_forward_check[1]
    assert check.target_ms == 0 and check.target_receipt_ms == snapshot[0][3]
    assert card._stage_command(message, card._output_epoch)
    packet, = packets
    assert packet["obs_stamp_ms"] == snapshot[0][1]["capture_ms"] and packet["values"][0] > 0.


def test_reused_route_can_repeat_within_its_original_deadline(monkeypatch):
    card, packets, clock, _, message = selected_card(monkeypatch, body=False, live_target=True)
    card._descriptor["rate"]["watchdog_ms"] = card._config.watchdog_ms
    assert card._stage_command(message, card._output_epoch)
    active = card._scheduled_command
    assert active.expires_ms == message["stamp_ms"] + message["ttl_ms"]
    origin = replace(active.dwa_origin, acceptance=replace(active.dwa_origin.acceptance, followed_route=True))
    active.dwa_origin = card._wire_dwa_origin = origin
    clock[0] = packets[0]["stamp_ms"] + packets[0]["ttl_ms"] - 50

    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: pytest.fail("publisher sampled a new scene"))
    card._dispatch_command()
    first, repeat = packets
    assert repeat["values"] == first["values"]
    assert repeat["obs_stamp_ms"] == first["obs_stamp_ms"]
    assert repeat["stamp_ms"] + repeat["ttl_ms"] == first["stamp_ms"] + first["ttl_ms"]


def test_newly_planned_arc_can_replace_a_live_arc_before_the_cutoff(monkeypatch):
    card, packets, clock, snapshot, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    original = card._scheduled_command
    advance_snapshot(snapshot, clock, 1100, vx=first["values"][0])
    successor = card.next_command()
    assert card._stage_command(successor, card._output_epoch)
    assert card._scheduled_command is not original
    assert all(any(packet["values"]) for packet in packets)
    assert len(packets) == 2 and packets[-1]["seq"] > packets[0]["seq"]
    assert packets[-1]["stamp_ms"] < original.expires_ms
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] == successor["stamp_ms"] + successor["ttl_ms"]


def test_operator_can_cancel_an_admitted_arc(monkeypatch):
    card, packets, clock, _, message = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(message, card._output_epoch)
    assert card._arc_in_progress(card._scheduled_command, clock[0])
    card._cancel_scheduled_motion(block=True)
    assert packets[-1]["values"] == [0.] * 6
    assert card._scheduled_command is None


@pytest.mark.parametrize("body", [True, False], ids=["direct", "scheduled"])
def test_real_dwa_publication_counts_only_successful_wire_packets(monkeypatch, body):
    calls = observe_selector(monkeypatch)
    card, packets, _, _, message = selected_card(monkeypatch, body=body)
    if body:
        card._publish_command(message)
    else:
        assert card._stage_command(message, card._output_epoch)
    assert len(packets) == 1
    assert packets[0]["values"] == message["values"]
    assert not any("dwa" in key for key in packets[0]), "Provenance is internal, not a wire extension"
    stats = card._info()["dwa"]
    assert stats["decision"]["wire_values"] == stats["publication"]["wire_values"] == packets[0]["values"]
    assert stats["decision"]["wire_seq"] == stats["publication"]["wire_seq"] == packets[0]["seq"]
    assert stats["publication"]["decision_id"] == stats["decision"]["decision_id"]
    assert stats["totals"]["attempted_ticks"] == 1
    assert stats["totals"]["select_calls"] == len(calls)
    assert stats["totals"]["published_decisions"] == 1
    assert stats["totals"]["published_packets"] == 1


@pytest.mark.parametrize("body", [True, False], ids=["direct", "scheduled"])
@pytest.mark.parametrize("change", ["deadband", "cap", "twist", "expiry"])
def test_changed_or_expired_candidate_cannot_reach_the_wire(monkeypatch, body, change):
    card, packets, clock, _, message = selected_card(monkeypatch, body=body)
    if change == "deadband":
        card._descriptor["limits"] = {"min_magnitude": [.3, 0., 0., 0., 0., 0.]}
    elif change == "cap":
        card._config.vx_max = .01
    elif change == "twist":
        message["values"][5] += .1
    else:
        clock[0] += message["ttl_ms"]
    if body:
        card._publish_command(message)
    else:
        card._stage_command(message, card._output_epoch)
    assert not packets
    assert card._state.dwa_trace["accepted_twist"] is None
    assert card._state.dwa_trace["proposed_twist"] is not None
    assert card._state.dwa_trace["select_calls"] > 0
    assert card._state.dwa_trace["veto_reason"] == (
        "publish_expired" if change == "expiry" else "postcheck_veto")
    assert card._state.dwa_totals.get("published_packets", 0) == 0


@pytest.mark.parametrize("change,detail", [("values", "values_changed"), ("cap", "constraints_changed"),
                                           ("deadband", "constraints_changed"), ("wire_limit", "constraints_changed")])
def test_veto_identifies_changed_values_or_limits(monkeypatch, change, detail):
    card, packets, _, _, message = selected_card(monkeypatch, body=False)
    if change == "values":
        message["values"][0] *= .5
    elif change == "cap":
        card._config.vx_max = .01
    elif change == "deadband":
        card._descriptor["limits"] = {"min_magnitude": [.31, 0., 0., 0., 0., 0.]}
    else:
        card._descriptor["limits"] = {"lower": [-1.] * 6, "upper": [.01, 1., 1., 1., 1., 1.]}
    assert not card._stage_command(message, card._output_epoch)
    assert not packets
    publication = card._info()["dwa"]["publication"]
    assert publication["event"] == "veto" and publication["reason"] == "postcheck_veto"
    assert publication["veto_stage"] == "publish_contract" and publication["veto_detail"] == detail
    assert card._state.dwa_trace["veto_detail"] == detail


@pytest.mark.parametrize("expired", [False, True])
def test_dwa_postcheck_uses_time_after_plan_window(monkeypatch, expired):
    card, packets, clock, _ = observation_card(monkeypatch, body=False, live_target=True)
    plan_window = card._plan_window
    deadline = None

    def later_window(message, *args, **kwargs):
        nonlocal deadline
        clock[0] += 2
        window = plan_window(message, *args, **kwargs)
        assert window is not None and message["stamp_ms"] == clock[0]
        deadline = message["stamp_ms"] + message["ttl_ms"]
        if expired:
            clock[0] = deadline
        return window

    monkeypatch.setattr(card, "_plan_window", later_window)
    message = card.next_command()
    if expired:
        assert not any(message["values"])
        card._stage_command(message, card._output_epoch)
        assert not any(any(packet["values"]) for packet in packets)
        assert card._state.dwa_trace["veto_reason"] == "publish_expired"
    else:
        assert any(message["values"])
        assert card._stage_command(message, card._output_epoch)
        assert packets and packets[-1]["values"] == message["values"]
        assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] == deadline


def test_planning_expiry_clears_acceptance_but_retains_real_attempts(monkeypatch):
    config, state, depth, odom = observation_case()
    card, packets = card_for_case(monkeypatch, config, state, depth, odom)
    clock = [1000]
    select = dwa.select

    def delayed_select(**kwargs):
        choice = select(**kwargs)
        clock[0] = 1900
        return choice

    monkeypatch.setattr(plugin.time, "time", lambda: clock[0] / 1000)
    monkeypatch.setattr(plugin.time, "monotonic", lambda: clock[0] / 1000)
    monkeypatch.setattr(dwa, "select", delayed_select)
    message = card.next_command()
    card._publish_command(message)
    assert not any(any(p["values"]) for p in packets)
    assert not state.dwa_selected
    assert card._last_decision.dwa_acceptance is None
    assert state.dwa_trace["accepted_twist"] is None
    assert state.dwa_trace["proposed_twist"] is not None
    assert state.dwa_trace["veto_reason"] == "publish_expired"
    assert state.dwa_trace["fallback_reason"] == "publication_veto"
    assert card._dwa_publication["event"] == "stopped"
    assert card._dwa_publication["wire_values"] == [0.] * 6
    assert card._dwa_publication["decision_id"] == state.decision_id
    assert state.dwa_totals["attempted_ticks"] == 1
    assert state.dwa_totals["accepted_ticks"] == 0


@pytest.mark.parametrize("body", [True, False], ids=["direct", "scheduled"])
def test_publish_error_never_counts_a_dwa_success(monkeypatch, body):
    card, _, _, _, message = selected_card(monkeypatch, body=body)
    attempts = []

    def fail(payload):
        attempts.append(json.loads(payload.data)["values"])
        raise RuntimeError("transport failed")

    card._publisher = SimpleNamespace(publish=fail)
    if body:
        with pytest.raises(RuntimeError, match="transport failed"):
            card._publish_command(message)
    else:
        card._stage_command(message, card._output_epoch)
        assert not card._scheduled_command.sent
        assert card._scheduled_command.expires_ms == message["stamp_ms"] + message["ttl_ms"]
    assert attempts == [message["values"]]
    assert card._published == 0
    assert not card._wire_moving
    assert card._state.dwa_totals.get("published_packets", 0) == 0
    assert card._state.dwa_totals.get("published_decisions", 0) == 0
    assert card._info()["dwa"]["publication"]["reason"] == "publish_error"
    assert "wire_values" not in card._dwa_publication
    assert "wire_seq" not in card._state.dwa_trace



@pytest.mark.parametrize("expired", [False, True])
def test_failed_motion_write_retries_only_within_its_original_window(monkeypatch, expired):
    card, packets, clock, _, message = selected_card(monkeypatch, body=False)
    attempted_seqs = []
    publish = card._publisher.publish
    def fail_once(payload):
        attempted_seqs.append(json.loads(payload.data)["seq"])
        if len(attempted_seqs) == 1:
            raise RuntimeError("missed motion packet")
        publish(payload)
    card._publisher.publish = fail_once
    assert card._stage_command(message, card._output_epoch)
    assert not packets and not card._wire_moving
    end = message["stamp_ms"] + message["ttl_ms"]
    clock[0] = end if expired else end - 30
    card._dispatch_command()
    if expired:
        assert len(attempted_seqs) == 1 and card._scheduled_command is None
    else:
        assert len(attempted_seqs) == 2 and attempted_seqs[1] > attempted_seqs[0]
        written, = packets
        assert written["values"] == message["values"] and written["ttl_ms"] == 30
        assert written["obs_stamp_ms"] == message["obs_stamp_ms"]
        assert card._state.dwa_totals["published_packets"] == 1


def test_expiry_reports_the_sent_decision_while_the_planner_selects_another(monkeypatch):
    card, packets, clock, _, message = selected_card(monkeypatch, body=False, live_target=True)
    original = card._last_decision.dwa_acceptance
    assert card._stage_command(message, card._output_epoch)
    card._state.dwa_trace = {"decision_id": original.decision_id + 1}
    clock[0] = packets[0]["stamp_ms"] + packets[0]["ttl_ms"]
    card._dispatch_command()
    assert len(packets) == 1 and card._scheduled_command is None
    assert card._info()["dwa"]["publication"]["decision_id"] == original.decision_id
    assert card._state.dwa_trace == {"decision_id": original.decision_id + 1}


@pytest.mark.parametrize("change", ["deadband", "cap"])
def test_card_postselection_limits_cannot_modify_a_real_candidate(monkeypatch, change):
    config, state, depth, odom = observation_case()
    card, packets = card_for_case(monkeypatch, config, state, depth, odom)
    step = policy.step

    def change_after_selection(**kwargs):
        decision = step(**kwargs)
        assert decision.dwa_acceptance is not None
        if change == "deadband":
            card._descriptor["limits"] = {"min_magnitude": [abs(decision.values[0]) + .01, 0., 0., 0., 0., 0.]}
        else:
            config.vx_max = .01
        return decision

    monkeypatch.setattr(policy, "step", change_after_selection)
    message = card.next_command()
    assert message["values"] == [0.] * 6
    assert card._last_decision.dwa_acceptance is None
    card._publish_command(message)
    assert not any(any(p["values"]) for p in packets)
    assert not state.dwa_selected
    assert state.dwa_trace["veto_reason"] == "postcheck_veto"
    assert state.dwa_trace["veto_detail"] == (
        "deadband_changed" if change == "deadband" else "constraints_changed")


@pytest.mark.parametrize("body,event", [(False, event) for event in
                                        ("pause", "target", "epoch", "new_obstacle")]
                         + [(True, event) for event in ("pause", "target", "epoch")])
def test_queued_dwa_stops_on_cancellation_or_new_obstacle(monkeypatch, body, event):
    card, packets, clock, snapshot, message = selected_card(monkeypatch, body=body, live_target=True)
    if body:
        card._publish_command(message)
    else:
        assert card._stage_command(message, card._output_epoch)
    assert any(packets[0]["values"])
    if event == "pause":
        card._halt(True)
    elif event == "target":
        card._navigate_to({"target": "chair"})
    elif event == "epoch":
        card._cancel_scheduled_motion()
    else:
        objects, depth, odom, target_ms = snapshot[0]
        clock[0] = 1100
        image = depth["map"].copy()
        image[220:370, 302:338] = .25
        snapshot[0] = (objects, dict(depth, map=image, frame_id=1100, capture_ms=1100,
                                     control_ms=1100, source_stamp_ns=1100),
                       dict(odom, received_ms=1100, source_sample_id=1100), target_ms)
        card._dispatch_command()
        assert len(packets) == 2 and packets[-1]["values"] == message["values"]
        card._tick()
        assert len(packets) == 3 and 0. <= packets[-1]["values"][0] < message["values"][0]
        return
    card._dispatch_command()
    assert card._scheduled_command is None
    assert packets[-1]["values"] == [0.] * 6
    assert len([packet for packet in packets if any(packet["values"])]) == 1
    if card._state.dwa_trace:
        assert card._state.dwa_trace["accepted_twist"] is None


@pytest.mark.parametrize("body", [True, False], ids=["direct", "scheduled"])
@pytest.mark.parametrize("live_target", [True, False], ids=["live", "remembered"])
@pytest.mark.parametrize("obstacle", [True, False], ids=["blocked", "clear"])
def test_real_tick_sends_the_plan_selected_before_a_new_depth_arrival(monkeypatch, body, live_target, obstacle):
    calls = observe_selector(monkeypatch)
    card, packets, clock, snapshot = observation_card(monkeypatch, body=body, live_target=live_target)
    publish = card._publish_command

    def input_arrives(message, **kwargs):
        if any(message["values"]):
            advance_snapshot(snapshot, clock, 1010, obstacle=obstacle)
        return publish(message, **kwargs)

    monkeypatch.setattr(card, "_publish_command", input_arrives)
    card._tick()
    assert calls and any(choice is not None for _, choice in calls)
    accepted = [choice for _, choice in calls if choice is not None][-1]
    packet, = packets
    assert tuple(packet["values"][i] for i in (0, 1, 5)) == accepted.command
    assert packet["stamp_ms"] + packet["ttl_ms"] <= 1250
    assert card._state.dwa_totals["published_packets"] == 1


def test_pause_stops_direct_motion_before_an_in_progress_plan_finishes(monkeypatch):
    card, packets, _, _, message = selected_card(monkeypatch)
    card._publish_command(message)
    entered, release, cancelled = threading.Event(), threading.Event(), threading.Event()
    step, cancel = policy.step, card._cancel_scheduled_motion

    def blocked_step(**kwargs):
        entered.set()
        assert release.wait(2.)
        return step(**kwargs)

    def observed_cancel(**kwargs):
        result = cancel(**kwargs)
        cancelled.set()
        return result

    monkeypatch.setattr(policy, "step", blocked_step)
    monkeypatch.setattr(card, "_cancel_scheduled_motion", observed_cancel)
    planner = threading.Thread(target=card._tick)
    pauser = threading.Thread(target=card._halt, args=(True,))
    planner.start()
    try:
        assert entered.wait(2.)
        assert card._staged_dwa_command is None
        pauser.start()
        assert cancelled.wait(2.)
        assert planner.is_alive()
        assert packets[-1]["values"] == [0.] * 6
        assert not card._wire_moving
    finally:
        release.set()
        planner.join(2.)
        if pauser.ident is not None:
            pauser.join(2.)
    assert not planner.is_alive() and not pauser.is_alive()


def test_command_timer_keeps_original_deadline_while_planning_is_blocked(monkeypatch):
    card, packets, clock, _, message = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(message, card._output_epoch)
    first, = packets
    deadline = first["stamp_ms"] + first["ttl_ms"]
    entered, release, dispatched = threading.Event(), threading.Event(), threading.Event()
    step = policy.step

    def blocked_step(**kwargs):
        entered.set()
        assert release.wait(2.)
        return step(**kwargs)

    def dispatch():
        clock[0] = first["stamp_ms"] + 20
        card._dispatch_command()
        clock[0] = deadline
        card._dispatch_command()
        dispatched.set()

    monkeypatch.setattr(policy, "step", blocked_step)
    clock[0] += 1
    planner = threading.Thread(target=card._tick)
    publisher = threading.Thread(target=dispatch)
    planner.start()
    try:
        assert entered.wait(2.)
        publisher.start()
        assert dispatched.wait(2.) and planner.is_alive()
        repeated, = [packet for packet in packets[1:] if any(packet["values"])]
        assert repeated["values"] == first["values"]
        assert repeated["stamp_ms"] == first["stamp_ms"] + 20
        assert repeated["stamp_ms"] + repeated["ttl_ms"] == deadline
        assert card._scheduled_command is None
    finally:
        release.set()
        planner.join(2.)
        if publisher.ident is not None:
            publisher.join(2.)
    assert not planner.is_alive() and not publisher.is_alive()


def test_real_tick_keeps_publish_error_through_cleanup(monkeypatch):
    card, _, _, _ = observation_card(monkeypatch)

    def fail(_):
        raise RuntimeError("transport failed at real tick")

    card._publisher = SimpleNamespace(publish=fail)
    card._tick()
    assert "transport failed at real tick" in card._last_error
    assert card._state.dwa_trace["veto_reason"] == "publish_error"
    assert card._info()["dwa"]["publication"]["reason"] == "publish_error"
    assert card._state.dwa_totals.get("published_packets", 0) == 0
    assert card._state.dwa_totals.get("published_decisions", 0) == 0


def test_expired_old_work_preserves_the_last_write_and_newer_planner_trace(monkeypatch):
    card, packets, clock, _, message = selected_card(monkeypatch, body=False)
    original = card._last_decision.dwa_acceptance
    assert card._stage_command(message, card._output_epoch)
    next_trace = dict(decision_id=original.decision_id + 1, veto_reason="newer_decision_reason",
                      accepted_twist=(.1, 0., 0.))
    card._state.dwa_trace = dict(next_trace)
    clock[0] = message["stamp_ms"] + message["ttl_ms"]
    card._dispatch_command()
    assert len(packets) == 1 and card._scheduled_command is None
    assert card._state.dwa_trace == next_trace
    assert card._state.dwa_totals.get("stop_packets", 0) == 0
    publication = card._info()["dwa"]["publication"]
    assert publication["decision_id"] == original.decision_id
    assert publication["wire_seq"] == packets[0]["seq"]
    assert publication["event"] == "published"


def test_dwa_logs_sample_steady_output_and_report_transitions(monkeypatch, caplog):
    card, packets, _, _ = observation_card(monkeypatch)
    state = card._state
    state.active_scan.current_frame = 0
    state.decision_id = 0

    def step(**_):
        state.decision_id += 1
        stopping = state.decision_id == 102
        state.dwa_trace = dict(decision_id=state.decision_id, controller_used="legacy",
                               branch="direct", select_calls=0)
        return policy.Decision([0. if stopping else .2, 0., 0., 0., 0., 0.], policy.APPROACHING)

    monkeypatch.setattr(policy, "step", step)
    with caplog.at_level(logging.INFO, logger=plugin.__name__):
        for _ in range(104):
            card._publish_command(card.next_command())

    decisions, publications = [], []
    for record in caplog.records:
        if record.msg == "navi dwa decision: %s":
            decisions.append(json.loads(record.args[0])["decision_id"])
        elif record.msg == "navi dwa publication: %s":
            event = json.loads(record.args[0])
            publications.append((event["decision_id"], event["event"]))
    assert decisions == [1, 100, 102, 103]
    assert publications == [(1, "published"), (100, "published"), (102, "stopped"), (103, "published")]
    assert len(packets) == 104
    assert [pkt["seq"] for pkt in packets if not any(pkt["values"])] == [packets[101]["seq"]]
    assert card._info()["dwa"]["publication"]["wire_seq"] == packets[-1]["seq"]
    assert card._info()["dwa"]["totals"]["stop_packets"] == 1


def test_remembered_goal_guard_cannot_renew_the_original_command_window(monkeypatch):
    card, packets, clock, snapshot, message = selected_card(monkeypatch, body=False)
    assert card._stage_command(message, card._output_epoch)
    check = card._scheduled_command.forward_check
    assert check is not None and not check.renewable
    assert check.target_ms == 0 and check.checked_ms == 1000
    for stamp in (1100, 1200):
        advance_snapshot(snapshot, clock, stamp)
        card._dispatch_command()
        assert packets[-1]["values"] == message["values"]
        assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] == message["stamp_ms"] + message["ttl_ms"]
    count = len(packets)
    clock[0] = message["stamp_ms"] + message["ttl_ms"]
    card._dispatch_command()
    assert len(packets) == count and card._scheduled_command is None


@pytest.mark.parametrize("body", [True, False])
def test_duplicate_receipts_keep_the_original_first_send_deadline(monkeypatch, body):
    card, packets, clock, snapshot, message = selected_card(monkeypatch, body=body)
    objects, depth, odom, target_ms = snapshot[0]
    clock[0] = 1010
    snapshot[0] = (objects, dict(depth, frame_id=1010, control_ms=1010),
                   dict(odom, received_ms=1010), target_ms)
    if body:
        card._publish_command(message)
    else:
        card._stage_command(message, card._output_epoch)
    assert len(packets) == 1 and packets[0]["values"] == message["values"]
    assert packets[0]["obs_stamp_ms"] == message["obs_stamp_ms"]
    assert packets[0]["stamp_ms"] + packets[0]["ttl_ms"] <= message["stamp_ms"] + message["ttl_ms"]


@pytest.mark.parametrize("twist", [(0., .1, 0.), (0., 0., .25)])
def test_capture_guard_for_nonforward_dwa_commands(monkeypatch, twist):
    # This tests capture of an already accepted command, independently of
    # whether a particular reference makes the real selector prefer that axis.
    card, _, _, snapshot, _ = selected_card(monkeypatch, body=False)
    decision = card._last_decision
    decision.values = [twist[0], twist[1], 0., 0., 0., twist[2]]
    decision.dwa_acceptance = policy.DwaAcceptance(1, twist, 1.8)
    _, depth, odom, _ = snapshot[0]
    check = card._forward_check(decision, (0., 0., 0.), depth, odom, 0, renewable=False)
    assert check is not None and check.guard_horizon_s == 1.8
    assert not check.renewable and check.target_ms == 0


def test_fresh_obstacle_uses_the_translated_body_corridor(monkeypatch):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=True)
    config = card._config
    transform = config.scan_geometry.base_from_optical.copy()
    transform[1, 3] = .3
    geometry = replace(config.scan_geometry, base_from_optical=transform)
    config.local_geometry = config.scan_geometry = geometry
    config.depth_intrinsics = geometry.horizontal
    config.obstacle_stop_m, config.stop_distance_m, config.slow_distance_m = .85, 1., 1.4
    depth = snapshot[0][1]
    depth["map"].fill(5.)
    depth["map"][220:370, 365:400] = 2.
    message = card.next_command()
    assert card._last_decision.dwa_acceptance is not None
    advance_snapshot(snapshot, clock, 1010)
    fresh = snapshot[0][1]
    fresh["map"].fill(5.)
    fresh["map"][220:370, 607:637] = .37
    assert policy._clearance(fresh, config)[0] == pytest.approx(.37)
    _, occupied = local_path.project_observation(fresh, geometry, require_valid_depth=True)
    corridor = occupied & (local_path.FORWARD >= 0.) & (abs(local_path.RIGHT) <= policy._keepout_m(config))
    assert local_path.FORWARD[corridor].min() < config.obstacle_stop_m
    card._publish_command(message)
    assert packets[-1]["values"] == message["values"]
    replanned = card.next_command()
    assert not any(replanned["values"][:2])


@pytest.mark.parametrize("cap", [.30, 3.])
def test_feedback_change_rebuilds_complete_braking(monkeypatch, cap):
    config, state, depth, odom = advance_case(body=False)
    config.vx_max = cap
    state.active_scan.advance_m = 4.
    state.goal_anchor = policy.DetourGoal(5., 0.)
    card, packets = card_for_case(monkeypatch, config, state, depth, odom)
    clock = [1100]
    snapshot = [(None, depth, odom, 1100)]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0] / 1000)
    monkeypatch.setattr(plugin.time, "monotonic", lambda: clock[0] / 1000)
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: snapshot[0])
    message = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    assert accepted is not None and 0. < accepted.command[0] <= cap
    assert accepted.command[1:] == (0., 0.)
    advance_snapshot(snapshot, clock, 1110, vx=2.)
    fresh = snapshot[0][1]
    fresh["ground"] = depth["ground"].copy()
    fresh["map"][30:95, 76:85] = 4.6
    fresh["ground"][30:95, 76:85] = False
    predicted = dwa._predict(accepted.command, (2., 0., 0.), horizon=1.2, dt=.04,
                             acceleration=(.5, .5, 1.), braking=(.45, .45, .8), stop=True)
    assert predicted.duration > accepted.guard_horizon_s
    assert 5. - predicted.poses[-1][0] < config.stop_distance_m
    assert card._stage_command(message, card._output_epoch)
    assert packets[-1]["values"] == message["values"]
    replanned = card.next_command()
    assert not any(replanned["values"][:2])


@pytest.mark.parametrize("body", [True, False], ids=["direct", "scheduled"])
def test_failed_stop_is_attempted_once_per_dispatch_and_later_recovers(monkeypatch, body):
    card, packets, clock, _, message = selected_card(monkeypatch, body=body)
    if body:
        card._publish_command(message)
    else:
        card._stage_command(message, card._output_epoch)
    original = card._wire_dwa_origin
    attempts = []
    transport = card._publisher.publish

    def fail_four_stops(payload):
        packet = json.loads(payload.data)
        assert packet["values"] == [0.] * 6
        attempts.append(packet)
        if len(attempts) <= 4:
            raise RuntimeError("stop transport unavailable")
        transport(payload)

    card._publisher = SimpleNamespace(publish=fail_four_stops)
    clock[0] = message["stamp_ms"] + message["ttl_ms"]
    card._halt(True)
    assert len(attempts) == 1, "A failed zero must not recursively send another zero"
    epoch = card._output_epoch
    assert card._wire_moving and card._wire_dwa_origin is original
    assert card._state.dwa_totals.get("stop_packets", 0) == 0
    card._paused = card._output_blocked = True
    retry = card._tick if body else card._dispatch_command
    for expected in (2, 3, 4):
        clock[0] += 1000
        retry()
        assert len(attempts) == expected
        assert card._wire_moving and card._wire_dwa_origin is original
        assert card._output_epoch == epoch
    clock[0] += 1000
    retry()
    assert len(attempts) == 5 and len(packets) == 2
    assert attempts[-1]["stamp_ms"] == attempts[-1]["obs_stamp_ms"] == clock[0]
    assert not card._wire_moving and card._wire_dwa_origin is None
    assert card._output_epoch == epoch
    assert card._scheduled_command is None
    assert card._state.dwa_totals["stop_reasons"] == {"superseded": 1}

def test_duplicate_dispatch_does_not_extend_deadline(monkeypatch):
    card, packets, clock, _, message = selected_card(monkeypatch, body=False, live_target=True)
    card._stage_command(message, card._output_epoch)
    deadline = message["stamp_ms"] + message["ttl_ms"]
    for stamp in range(message["stamp_ms"] + 10, deadline, 10):
        clock[0] = stamp
        card._dispatch_command()
        assert card._scheduled_command.expires_ms == deadline
    assert len(packets) > 1
    assert all(p["stamp_ms"] + p["ttl_ms"] == deadline for p in packets)
    count = len(packets)
    clock[0] = deadline
    card._dispatch_command()
    assert len(packets) == count and card._scheduled_command is None

def test_unchanged_first_send_reuses_the_selected_motion_check(monkeypatch):
    card, packets, clock, _, message = selected_card(monkeypatch)
    selected = card._last_decision.dwa_acceptance.motion_guard
    def unexpected(*args, **kwargs):
        pytest.fail("A covered execution window should reuse the selected physical result")
    monkeypatch.setattr(motion, "predict_motion", unexpected)
    clock[0] += 10
    card._publish_command(message)
    assert packets[-1]["values"] == message["values"]
    assert card._wire_dwa_origin.forward_check.motion_guard.check is selected.check
    clock[0] = message["stamp_ms"] + message["ttl_ms"]
    card._publish_command(message)
    assert len(packets) == 1
    assert card._dwa_publication["reason"] == "publish_expired"


def test_contact_in_the_stopping_corridor_is_considered_on_the_next_plan(monkeypatch):
    card, packets, clock, snapshot, message = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(message, card._output_epoch)
    advance_snapshot(snapshot, clock, 1100, obstacle=True)
    snapshot[0][1]["map"][220:370, 302:338] = .10
    card._dispatch_command()
    assert packets[-1]["values"] == message["values"]
    card._tick()
    assert not any(packets[-1]["values"])


def test_negotiated_admission_is_inside_the_existing_hold(monkeypatch):
    card, _, _, _ = observation_card(monkeypatch)
    calls = observe_selector(monkeypatch)
    message = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    kwargs = next(k for k, choice in calls if choice and choice.command == accepted.command)
    admission = message["ttl_ms"] / 1000
    assert admission == .25
    assert kwargs["latency_s"] == admission
    assert kwargs["horizon"] == max(card._config.dwa_horizon_s, .8 + .5 + .05, admission + .5 + .05)
    trace = accepted.motion_guard.trace
    assert trace.times[trace.moving_count - 1] == pytest.approx(kwargs["horizon"])

@pytest.mark.parametrize("scheduled", [False, True], ids=["direct", "scheduled"])
@pytest.mark.parametrize("memory_frame", ["odom", "unregistered"])
def test_empty_near_projection_preserves_dwa_only_in_its_registered_frame(monkeypatch, scheduled, memory_frame):
    from plugins.navi.odom import PlanarPose

    card, packets, clock, snapshot = observation_card(monkeypatch, body=False)
    card._command_timer = object() if scheduled else None
    advance_snapshot(snapshot, clock, 21000)
    current = PlanarPose(21000, ("odom",), 0., 0., 0.)
    snapshot[0][2].update(obstacle_pose=current, motion_pose=current,
                          velocity_history=((21000, 21000, (.1, 0., 0.)),))
    scan, geometry = card._state.active_scan, card._config.local_geometry
    old = PlanarPose(20000, (memory_frame,), -2., 0., 0.)
    cells = np.isclose(local_path.FORWARD, .10) & np.isclose(local_path.RIGHT, .10)
    scan.near_obstacles.remember(scan._footprint_origin(old, geometry), cells)
    retained = set(scan.near_obstacles.cells)

    message = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    if memory_frame == "odom":
        assert accepted is not None and accepted.motion_guard.check.accepted
        assert accepted.motion_guard.trace.stopped and message["values"][0] > 0.
    else:
        assert accepted is None
        assert message is None or not any(message["values"][:2])
    assert scan.near_obstacles.has_occupied and scan.near_obstacles.cells == retained
    assert scan.near_hits is None and scan.near_squares is None
    if scheduled:
        card._stage_command(message, card._output_epoch)
    else:
        card._publish_command(message)

    if memory_frame == "odom":
        # The retained cell is 1.9 m behind this grid origin. A valid empty
        # projection must not erase the real selector's complete-stop proof.
        packet, = packets
        assert packet["values"] == message["values"]
        assert card._state.dwa_totals["published_decisions"] == 1
    else:
        # An unavailable projection is different: the old obstacle has no
        # registration to this robot pose and must still prevent publication.
        assert all(not any(p["values"][:2]) for p in packets)
        assert card._state.dwa_totals.get("published_decisions", 0) == 0
    assert scan.near_obstacles.cells == retained


@pytest.mark.parametrize("scheduled", [False, True], ids=["direct", "scheduled"])
@pytest.mark.parametrize("event", ["continuous", "feedback_gap", "expired"])
def test_first_absolute_pose_keeps_only_a_continuous_fresh_dwa_proof(monkeypatch, scheduled, event):
    from plugins.navi.odom import PlanarPose

    card, packets, clock, snapshot = observation_card(monkeypatch, body=False)
    card._command_timer = object() if scheduled else None
    advance_snapshot(snapshot, clock, 21000)
    snapshot[0][2]["velocity_history"] = ((21000, 21000, (.1, 0., 0.)),)
    card.next_command()
    assert card._last_decision.dwa_acceptance is not None
    scan, geometry = card._state.active_scan, card._config.local_geometry
    relative = ("navi_relative", scan.motion_frame)
    old = PlanarPose(20000, relative, -2., 0., 0.)
    cells = np.isclose(local_path.FORWARD, .10) & np.isclose(local_path.RIGHT, .10)
    scan.near_obstacles.remember(scan._footprint_origin(old, geometry), cells)
    retained = set(scan.near_obstacles.cells)

    stamp = 21400 if event == "feedback_gap" else 21100
    advance_snapshot(snapshot, clock, stamp)
    absolute = PlanarPose(stamp, ("odom",), 10., 20., .2)
    snapshot[0][2].update(obstacle_pose=absolute, motion_pose=absolute, velocity_history=(
        (21000, 21000, (.1, 0., 0.)), (stamp, stamp, (.1, 0., 0.))))
    message = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    if event == "feedback_gap":
        assert accepted is None and scan.pose_registration is None
        assert scan.motion_frame is not relative[1]
    else:
        assert accepted is not None and accepted.motion_guard.check.accepted
        assert accepted.motion_guard.pose.frame == absolute.frame
        assert scan.pose_registration[0].frame == scan.near_obstacles.frame == relative
        assert scan.near_hits is None and scan.near_squares is None
        assert message["values"][0] > 0.
    if event == "expired":
        clock[0] = message["stamp_ms"] + message["ttl_ms"]
    if scheduled:
        card._stage_command(message, card._output_epoch)
    else:
        card._publish_command(message)

    # The first absolute fix registers the existing relative memory; it
    # cannot discard that memory, bridge a feedback gap or extend a deadline.
    if event == "continuous":
        packet, = packets
        assert packet["values"] == message["values"]
    elif event == "expired":
        assert not packets
    else:
        assert all(packet["values"] == [0.] * 6 for packet in packets)
    assert bool(card._state.dwa_totals.get("published_decisions", 0)) is (event == "continuous")
    assert scan.near_obstacles.cells == retained


@pytest.mark.parametrize("layer", ["historical", "near-camera"])
@pytest.mark.parametrize("world_y,contact", [(.20, True), (.65, False)])
def test_planning_registers_the_remembered_obstacle_at_its_original_pose(monkeypatch, layer, world_y, contact):
    from plugins.navi.odom import PlanarPose
    card, packets, clock, snapshot = observation_card(monkeypatch, body=layer == "historical")
    card._config.vx_max = .15
    _, _, odom, _ = snapshot[0]
    old = PlanarPose(990, ("odom",), 0., 0., 0.)
    odom.update(obstacle_pose=old, motion_pose=PlanarPose(1000, old.frame, 0., -.5, 0.))
    scan = card._state.active_scan
    memory = scan.obstacles if layer == "historical" else scan.near_obstacles
    memory.frame = old.frame
    memory.cells.add((10, round(world_y / local_path.RESOLUTION)))
    message = card.next_command()
    assert card._last_decision.dwa_acceptance is not None
    if layer == "historical":
        assert scan.historical_hits.any()
    else:
        assert scan.near_revision == 990 and scan.near_squares.centers.size
    assert card._stage_command(message, card._output_epoch)
    assert packets[-1]["values"] == message["values"]
    advance_snapshot(snapshot, clock, 1110)
    fresh = PlanarPose(1109, old.frame, .50, 0., 1.57079632679)
    snapshot[0][2].update(obstacle_pose=fresh, motion_pose=fresh)
    updated = card.next_command()
    assert updated is not None
    if contact:
        assert not any(updated["values"])
    else:
        accepted = card._last_decision.dwa_acceptance
        assert any(updated["values"]) and accepted.motion_guard.check.accepted
        assert accepted.motion_guard.trace.stopped




@pytest.mark.parametrize("body", [True, False])
@pytest.mark.parametrize("right,contact", [(.30, False), (.25, True)])
def test_next_plan_registers_a_subcell_world_square(monkeypatch, body, right, contact):
    from plugins.navi.odom import PlanarPose

    card, packets, clock, snapshot = observation_card(monkeypatch, body=body)
    card._config.vx_max = .15
    pose = PlanarPose(1000, ("odom",), 0., -.026, 0.)
    snapshot[0][2].update(obstacle_pose=pose, motion_pose=pose)
    message = card.next_command()
    original = card._last_decision.dwa_acceptance
    assert original is not None
    geometry = card._config.scan_geometry or card._config.local_geometry
    scan = card._state.active_scan
    old = replace(pose, stamp_ms=950, y=0.)
    # The same occupied cell changes sides of the swept forward corner when
    # its lateral position shifts by one grid cell.
    cells = np.isclose(local_path.FORWARD, .30 if body else .10) & np.isclose(local_path.RIGHT, right)
    scan.obstacles.remember(scan._footprint_origin(old, geometry), cells)
    scan.project_history(scan._footprint_origin(pose, geometry))
    assert card._stage_command(message, card._output_epoch)
    assert packets[-1]["values"] == message["values"]
    updated = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    if contact:
        assert not any(updated["values"]) and accepted is None
    else:
        assert updated["values"][0] > 0.
        assert accepted is not None and accepted.motion_guard.check.accepted


@pytest.mark.parametrize("mode", ["direct", "scheduled", "copied_turn"])
@pytest.mark.parametrize("event", ["takeover", "cancel"])
def test_scan_returns_control_on_fresh_feasible_motion(monkeypatch, mode, event):
    scheduled = mode != "direct"
    config, state, depth, odom = advance_case(body=False)
    scan, anchor = state.active_scan, state.goal_anchor
    scan.phase, scan.route_segment = "turn", False
    scan.origin, scan.origin_set = scan.pose, True
    scan.advance_m = .90 if mode == "copied_turn" else None
    if mode == "copied_turn":
        config.local_controller = "legacy"
    scan.observed_vantages.append((0., 0., -.8))
    frame = scan.motion_frame
    card, packets = card_for_case(monkeypatch, config, state, depth, odom)
    card._command_timer = object() if scheduled else None
    clock = [1.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    monkeypatch.setattr(plugin.time, "monotonic", lambda: clock[0])
    def tick(stamp, source, wz):
        clock[0] = stamp / 1000
        feedback = dict(odom, received_ms=stamp, source_sample_id=stamp, wz=wz,
                        velocity_history=((stamp, stamp, (0., 0., wz)),))
        card._velocity_history.append((stamp, stamp, (0., 0., wz)))
        card._depth_ms, card._depth_map = stamp, depth["map"]
        view = dict(depth, frame_id=stamp, control_ms=stamp, source_stamp_ns=source)
        monkeypatch.setattr(card, "_observation_snapshot", lambda **_: (None, view, feedback, stamp))
        card._tick()
    # The existing view owns a bounded observation turn. A fresh source is
    # required to take over, even on a repeated receipt of the same view.
    tick(1000, 1000, 0.)
    if mode == "copied_turn":
        assert card._scheduled_command.turn is not None
        config.local_controller = "dwa"
    if scheduled:
        card._dispatch_command()
    assert packets and packets[-1]["values"][5] < 0. and packets[-1]["values"][0] == 0.
    old = packets[-1]["values"]
    if event != "takeover":
        select = card.next_command
        def interleave():
            message = select()
            assert card._last_decision.dwa_acceptance and message["values"][0] > 0.
            card._cancel_scheduled_motion(block=True)
            return message
        monkeypatch.setattr(card, "next_command", interleave)
    tick(1100, 1100, -.12)
    if event != "takeover":
        if scheduled:
            card._dispatch_command()
        assert packets[-1]["values"] == [0.] * 6
        assert all(not any(p["values"]) for p in packets[1:])
        return
    assert card._last_decision.dwa_acceptance is not None
    assert packets[-1]["values"][0] > 0.
    assert len(packets) == 2 and packets[-1]["seq"] > packets[0]["seq"]
    assert not scan.active and not scan.result_frame and not scan.directions
    assert state.goal_anchor is anchor and frame is scan.motion_frame
    assert (0., 0., -.8) in scan.observed_vantages and scan.views and scan.poses
    if scheduled:
        card._dispatch_command()
    assert all(p["values"] != old for p in packets[1:])


@pytest.mark.parametrize("scheduled", [False, True])
def test_first_blocked_frame_retries_failed_zero_before_new_motion(monkeypatch, scheduled):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=True)
    card._config.use_obstacle_history = False
    card._command_timer = object() if scheduled else None
    card._tick()
    assert packets[-1]["values"][0] > 0.
    clear = snapshot[0][1]["map"].copy()
    advance_snapshot(snapshot, clock, 1050, obstacle=True)
    publish = card._publisher.publish
    attempts = []
    attempted_seq = [packets[-1]["seq"]]

    def fail_first_stop(payload):
        packet = json.loads(payload.data)
        attempts.append(packet["values"])
        attempted_seq.append(packet["seq"])
        if len(attempts) == 1:
            raise RuntimeError("missed first zero")
        publish(payload)
    card._publisher.publish = fail_first_stop
    card._tick()
    assert attempts == [[0.] * 6]
    advance_snapshot(snapshot, clock, 1100)
    snapshot[0][1]["map"][:] = clear
    card._tick()
    assert attempts == [[0.] * 6, [0.] * 6]
    assert not card._wire_moving
    advance_snapshot(snapshot, clock, 1150)
    card._tick()
    assert packets[-1]["values"][0] > 0.
    # Only successful publishes are delivered. Mirror a sink rejecting
    # duplicates/reordering independently for each producer.
    last_seq = {}
    accepted = []
    for packet in packets:
        source, seq = packet["source"], packet["seq"]
        if seq > last_seq.get(source, -1):
            last_seq[source] = seq
            accepted.append(packet)
    assert [bool(any(p["values"])) for p in accepted] == [True, False, True], [
        (p["seq"], p["values"]) for p in packets]
    assert all(a["seq"] < b["seq"] for a, b in zip(packets, packets[1:]))
    assert all(a < b for a, b in zip(attempted_seq, attempted_seq[1:]))


def direct_tracking_card(monkeypatch, body):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=body, live_target=True)
    card._state.goal_anchor = None
    card._state.active_scan.attempted = False
    objects, depth, odom, stamp = snapshot[0]
    rows = np.arange(480)[:, None] - 240.
    floor = .35 * 420. / np.maximum(rows, 1.)
    depth = dict(depth, map=np.broadcast_to(np.minimum(floor, 5.), (480, 640)).copy(),
                 ground=np.broadcast_to((rows > 0.) & (floor < 5.), (480, 640)).copy())
    snapshot[0] = acquired_scene(objects, depth, odom, stamp)
    card._wire_seq = 40
    return card, packets, clock


@pytest.mark.parametrize("body", [True, False], ids=["direct", "scheduled"])
def test_normal_direct_tracking_is_not_no_reference(monkeypatch, body):
    card, packets, _ = direct_tracking_card(monkeypatch, body)
    message = card.next_command()
    trace = card._state.dwa_trace
    assert card._last_decision.status == policy.APPROACHING and message["values"][0] > 0.
    assert trace["fallback_reason"] == "not_needed"
    assert trace["select_calls"] == 0 and card._last_decision.dwa_acceptance is None
    if body:
        card._publish_command(message)
    else:
        card._stage_command(message, card._output_epoch)
    assert len(packets) == 1 and packets[0]["seq"] != message["seq"]
    assert card._dwa_publication["decision_id"] == trace["decision_id"]
    assert trace["wire_values"] == card._dwa_publication["wire_values"] == packets[0]["values"]
    assert trace["wire_seq"] == card._dwa_publication["wire_seq"] == packets[0]["seq"]
    assert card._state.dwa_totals.get("published_decisions", 0) == 0


@pytest.mark.parametrize("feedback, registered", [(True, True), (True, False), (False, False)],
                         ids=["registered", "camera-only", "command-only"])
def test_direct_approach_sweeps_the_remaining_measured_target_window(monkeypatch, feedback, registered):
    card, packets, clock = direct_tracking_card(monkeypatch, body=True)
    if feedback:
        card._binding["odom"] = "/test/odom"
    else:
        card._state.motion_source = "command"
        card._state.commanded = (0., 0., 0.)
    card._config.max_depth_age_ms = 300
    snapshot = [card._observation_snapshot(with_capture_timing=True)]

    if registered:
        snapshot[0][1].update(body_mount_required=True, body_from_optical=card._config.scan_geometry.base_from_optical)

    def observe(**kwargs):
        objects, depth, odom, stamp = snapshot[0]
        return objects, depth, odom if feedback else None, stamp

    monkeypatch.setattr(card, "_observation_snapshot", observe)
    assert card.next_command()["values"][0] > 0.
    fix = card._state.tracker.track.measured_point
    assert fix.state_deadline_ms == 1300
    # Fresh obstacle depth and bearing, with the earlier metric target still in use.
    advance_snapshot(snapshot, clock, 1240, record_speed=True)
    objects, depth, odom, _ = snapshot[0]
    depth.pop("target_observation")
    snapshot[0] = dict(objects, timestamp=1.24), depth, odom, 1240

    admissions, sweeps = [], []
    select, sweep = policy.select_direct_command, policy.direct_stopping_sweep

    def record_select(*args, **kwargs):
        admissions.append(kwargs["admission_ms"])
        return select(*args, **kwargs)

    def record_sweep(*args, **kwargs):
        checked = sweep(*args, **kwargs)
        sweeps.append(checked)
        return checked

    monkeypatch.setattr(policy, "select_direct_command", record_select)
    monkeypatch.setattr(policy, "direct_stopping_sweep", record_sweep)
    message = card.next_command()
    assert card._state.tracker.track.measured_point is fix
    card._publish_command(message)
    assert packets[-1]["values"] == message["values"]
    assert any(trace.stopped and check.accepted for trace, _, check in sweeps)
    admission, = admissions
    remaining = fix.state_deadline_ms - clock[0]
    if registered:
        assert card._last_decision.status == policy.APPROACHING and packets[-1]["values"][0] > 0.
        assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= fix.state_deadline_ms
        assert 0 < admission <= remaining
    elif feedback:
        assert admission > remaining and packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= fix.state_deadline_ms
    else:
        assert admission == card._config.depth_age_limit_ms
        assert packets[-1]["values"] == [0.] * 6


@pytest.mark.parametrize("feedback, late_feedback, expires, advances",
                         [(.35, None, False, True), (.40, None, False, False),
                          (0., .40, False, False), (.35, None, True, False)])
def test_close_lateral_person_approach_checks_the_full_stop_before_publishing(
        monkeypatch, feedback, late_feedback, expires, advances):
    card, packets, clock = direct_tracking_card(monkeypatch, body=False)
    card._config.use_lateral = True
    card._config.use_obstacle_history = False
    card._config.stop_distance_m = .60
    card._state.tracker = type(card._state.tracker)()
    objects, depth, odom, _ = card._observation_snapshot(with_capture_timing=True)
    depth["map"][72:160, 285:355] = .72
    depth["ground"][72:160, 285:355] = False
    person = dict(objects["objects"][0], bbox_norm=[.45, .15, .55, .333], position=[0., -.52])
    snapshot = [acquired_scene(dict(objects, objects=[person]), depth, dict(odom, vx=feedback), 1000)]
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: snapshot[0])
    message = card.next_command()
    if late_feedback is not None:
        assert message["values"][0] > 0.
        advance_snapshot(snapshot, clock, 1010, vx=late_feedback)
        message = card.next_command()
    if expires:
        guard = card._last_decision.dwa_acceptance.motion_guard
        assert message["values"][0] > 0. and guard.approach_standoff_m == card._config.arrival_min_distance_m
        clock[0] = guard.deadline_ms
    card._stage_command(message, card._output_epoch)
    if expires:
        assert not any(any(p["values"]) for p in packets)
        return
    assert packets
    vx = packets[-1]["values"][0]
    if advances:
        assert 0. < vx < .05
        guard = card._wire_dwa_origin.forward_check.motion_guard
        point, error = guard.measured_target
        assert not guard.finite_points and guard.approach_standoff_m == card._config.arrival_min_distance_m
        assert dwa.minimum_target_distance(guard.trace, point) >= guard.approach_standoff_m + error
    else:
        assert vx == 0.


@pytest.mark.parametrize("stage", ["direct", "scheduled", "timer"])
@pytest.mark.parametrize("near_person", [True, False], ids=["near-person", "small-foreground-patch"])
def test_next_direct_plan_uses_the_new_person_depth(monkeypatch, stage, near_person):
    card, packets, clock = direct_tracking_card(monkeypatch, body=True)
    snapshot = [card._observation_snapshot(with_capture_timing=True)]
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: snapshot[0])
    card._command_timer = object() if stage != "direct" else None
    message = card.next_command()
    assert message["values"][0] > 0. and card._last_decision.dwa_acceptance is None
    if stage == "timer":
        assert card._stage_command(message, card._output_epoch)
        assert packets[-1]["values"] == message["values"]
    stamp = message["stamp_ms"] + message["ttl_ms"] - 50 if stage == "timer" else 1010
    advance_snapshot(snapshot, clock, stamp)
    _, depth, odom, _ = snapshot[0]
    if near_person:
        depth["map"][35:100, 300:340] = card._config.stop_distance_m
    else:
        depth["map"][35:51, 315:325] = card._config.stop_distance_m
    person = {"name": "person", "confidence": .95, "position": [0., -.7],
              "bbox_norm": [.46, .07, .54, .21]}
    snapshot[0] = acquired_scene({"timestamp": stamp / 1000, "objects": [person]}, depth, odom, stamp)

    if stage == "direct":
        card._publish_command(message)
    elif stage == "scheduled":
        card._stage_command(message, card._output_epoch)
    else:
        card._dispatch_command()

    assert packets[-1]["values"] == message["values"]
    updated = card.next_command()
    if near_person:
        assert updated is None or not any(updated["values"][:2])
    else:
        # The small near patch leaves the median at 5 m, but the measured
        # standoff surface still prevents a forward sweep.
        fix = card._state.tracker.track.measured_point
        assert fix.point[0] == pytest.approx(5.)
        assert fix.standoff_point[0] == pytest.approx(card._config.stop_distance_m)
        assert updated is not None and not any(updated["values"][:2])


def test_planning_expiry_keeps_measured_dwa_progress(monkeypatch):
    card, _, clock, snapshot, first = selected_card(monkeypatch)
    card._publish_command(first)
    state = card._state
    state.idle_for_s = card._config.idle_timeout_s - .01
    advance_snapshot(snapshot, clock, 1200, vx=.30)
    select = dwa.select

    def slow_select(**kwargs):
        choice = select(**kwargs)
        clock[0] = 2050
        return choice

    monkeypatch.setattr(dwa, "select", slow_select)
    message = card.next_command()
    assert state.dwa_trace["proposed_twist"] and message["values"] == [0.] * 6
    assert state.dwa_trace["veto_reason"] == "publish_expired"
    assert state.idle_for_s == 0. and not state.failed_reason

@pytest.mark.parametrize("body", [True, False])
def test_direct_tracking_expired_during_planning_records_the_unpublished_decision(monkeypatch, body):
    card, packets, clock = direct_tracking_card(monkeypatch, body)
    choose = policy.step

    def slow_choice(**kwargs):
        choice = choose(**kwargs)
        assert choice.status == policy.APPROACHING and choice.dwa_acceptance is None
        clock[0] = 1950
        return choice

    monkeypatch.setattr(policy, "step", slow_choice)
    message = card.next_command()
    if body:
        card._publish_command(message)
    else:
        card._stage_command(message, card._output_epoch)
    assert not any(any(p["values"]) for p in packets)
    publication, trace = card._dwa_publication, card._state.dwa_trace
    assert publication["decision_id"] == trace["decision_id"]
    assert publication["reason"] == "publish_expired"
    assert trace["fallback_reason"] == "publication_veto"
    assert trace["final_twist"][0] > 0.
    if packets:
        assert publication["event"] == "stopped" and publication["wire_values"] == [0.] * 6
    else:
        assert "wire_values" not in publication and "wire_values" not in trace


def test_direct_tracking_reads_original_feedback_clocks_without_local_scan(monkeypatch):
    card, _, clock, snapshot = observation_card(monkeypatch, live_target=True)
    card._config.local_planning = False
    card._config.idle_timeout_s = .55
    card._state.goal_anchor = None
    objects, depth, _, _ = snapshot[0]
    monkeypatch.setattr(card, "_observation_snapshot", plugin.NaviPlugin._observation_snapshot.__get__(card))
    for stamp in range(1000, 2000, 100):
        clock[0] = stamp
        card._objects = dict(objects, timestamp=stamp / 1000)
        card._objects_ms = card._depth_ms = card._odom_ms = card._odom_received_ms = stamp
        card._depth_map = np.full_like(depth["map"], 5.)
        sample = dict(depth, map=card._depth_map, frame_id=stamp, capture_ms=stamp,
                      source_stamp_ns=stamp * 10**6, control_ms=stamp)
        card._target_observation = acquired_scene(card._objects, sample, None, stamp)[1]["target_observation"]
        card._odom = dict(vx=.2, vy=0., wz=0.)
        card._odom_source_ms = stamp
        message = card.next_command()
        assert card._last_decision.status == policy.APPROACHING and message["values"][0] > 0.
    assert card._state.idle_for_s < .3


@pytest.mark.parametrize("body", [True, False], ids=["direct", "scheduled"])
@pytest.mark.parametrize("newer_trace", [False, True], ids=["current", "new-decision"])
def test_superseded_ordinary_approach_records_its_unpublished_decision(monkeypatch, body, newer_trace):
    card, packets, _ = direct_tracking_card(monkeypatch, body)
    next_command, choose = card.next_command, policy.step
    epoch = card._output_epoch

    def invalidate_during_planning(**kwargs):
        decision = choose(**kwargs)
        assert card._state.dwa_trace["fallback_reason"] == "not_needed" and decision.values[0] > 0.
        assert decision.dwa_acceptance is None
        card._cancel_scheduled_motion(block=True)
        return decision

    def replace_trace_before_send():
        message = next_command()
        if newer_trace:
            card._state.dwa_trace = dict(decision_id=card._state.decision_id + 1)
        return message

    monkeypatch.setattr(policy, "step", invalidate_during_planning)
    monkeypatch.setattr(card, "next_command", replace_trace_before_send)
    card._tick()
    assert not packets
    event = card._dwa_publication
    assert event and (event["reason"], event["event"], event["epoch"]) == ("superseded", "veto", epoch)
    assert event["decision_id"] == card._state.decision_id and "wire_values" not in event and "wire_seq" not in event
    trace = card._state.dwa_trace
    if newer_trace:
        assert trace == dict(decision_id=card._state.decision_id + 1)
    else:
        assert (trace["fallback_reason"], trace["veto_reason"]) == ("publication_veto", "superseded")
        assert "wire_values" not in trace and "wire_seq" not in trace


@pytest.mark.parametrize("new_input", [False, True])
def test_sent_dwa_command_runs_to_its_wire_deadline_without_rechecking(monkeypatch, new_input):
    card, packets, clock, snapshot, message = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(message, card._output_epoch)
    assert len(packets) == 1 and any(packets[0]["values"])
    deadline = packets[0]["stamp_ms"] + packets[0]["ttl_ms"]
    if new_input:
        advance_snapshot(snapshot, clock, deadline - 1, obstacle=True)
    else:
        clock[0] = deadline - 1
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: pytest.fail("publication sampled a scene"))
    card._dispatch_command()
    assert len(packets) == 2 and packets[-1]["values"] == message["values"]
    assert packets[-1]["obs_stamp_ms"] == message["obs_stamp_ms"] and packets[-1]["ttl_ms"] == 1
    clock[0] = deadline
    card._dispatch_command()
    assert len(packets) == 2 and card._scheduled_command is None


def test_admitted_drive_outlives_its_packet_ttl_until_the_declared_watchdog(monkeypatch):
    card, packets, clock, _, message = selected_card(monkeypatch, body=False)
    card._descriptor["rate"]["watchdog_ms"] = card._config.watchdog_ms = 500
    card._ttl_ms = 500
    # Reselect with the negotiated watchdog included in the prediction.
    message = card.next_command()
    assert card._last_decision.dwa_acceptance
    message["ttl_ms"] = 112
    assert card._stage_command(message, card._output_epoch)
    packet, = packets
    assert packet["ttl_ms"] == 112 and packet["values"][0] > 0
    for stamp in (1112, 1285, 1499):
        clock[0] = stamp
        card._dispatch_command()
        assert len(packets) == 1
    clock[0] = 1500
    card._dispatch_command()
    assert len(packets) == 1 and card._scheduled_command is None


@pytest.mark.parametrize("depth_age_ms,search_ms", [(700, 225), (850, 125), (1000, None)])
def test_usable_input_window_bounds_dwa_search(monkeypatch, depth_age_ms, search_ms):
    card, _, clock, snapshot = observation_card(monkeypatch, live_target=True)
    card._descriptor["rate"]["max_obs_age_ms"] = 1000
    card._config.max_depth_age_ms = 1200
    advance_snapshot(snapshot, clock, 1500)
    objects, depth, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene(objects, dict(depth, frame_id=1500 - depth_age_ms, capture_ms=100), odom, 1500)

    def step(**kwargs):
        time_left = kwargs["dwa_time_left"]
        if search_ms is not None:
            assert time_left() == pytest.approx(search_ms / 1000)
            clock[0] += search_ms
            assert time_left() == pytest.approx(0.)
        else:
            assert time_left is None
        return policy.Decision(None, policy.SEARCHING)

    monkeypatch.setattr(policy, "step", step)
    assert card.next_command() is None


@pytest.mark.parametrize("update", ["new_depth", "obstacle", "unchanged"])
def test_route_expiring_during_planning_cannot_borrow_a_later_depth_receipt(monkeypatch, update):
    card, packets, clock, snapshot = observation_card(monkeypatch, live_target=True)
    card._config.max_obs_age_ms = 500
    card._config.max_depth_age_ms = 1200
    card._ttl_ms = 140
    step = policy.step
    planned = []

    def slow_plan(**kwargs):
        decision = step(**kwargs)
        planned.append(decision.dwa_acceptance)
        if update == "unchanged":
            clock[0] = 1160
        else:
            advance_snapshot(snapshot, clock, 1160, obstacle=update == "obstacle")
        return decision

    monkeypatch.setattr(policy, "step", slow_plan)
    message = card.next_command()

    accepted, = planned
    assert accepted.route_points and accepted.motion_guard.association is not None
    assert accepted.motion_guard.deadline_ms == 1140
    assert message is None or not any(message["values"])
    assert not packets


@pytest.mark.parametrize("stamp, speed_stamps, new_speed", [
    (1100, {}, True),
    (1100, {"sample_timestamps_ms": {"speed": 1100}}, True),
    (1000, {}, False),
    (995, {}, False),
    (1101, {}, False),
    (1100, {"sample_timestamps_ms": {"speed": 1000}}, False),
    (1100, {"sample_timestamps_ms": {"pose": 1100}}, False),
])
def test_route_timer_keeps_its_receipt_across_speed_samples(monkeypatch, stamp, speed_stamps, new_speed):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    card._descriptor["rate"]["watchdog_ms"] = card._config.watchdog_ms = 600

    def receive_odometry(stamp_ms, vendor):
        payload = dict(schema="motus.odom/1", frame="body", stamp_ms=stamp_ms, pose=None,
                       twist=[.1, 0., None, None, None, 0.],
                       vendor={"stamp_source": "received", **vendor})
        card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))
        odom = plugin.NaviPlugin._observation_snapshot(card, with_capture_timing=True)[2]
        objects, depth, _, receipt = snapshot[0]
        snapshot[0] = objects, depth, odom, receipt

    receive_odometry(1000, {})
    assert card._stage_command(card.next_command(), card._output_epoch)
    assert len(packets) == 1 and packets[0]["values"][0] > 0
    advance_snapshot(snapshot, clock, 1100)
    receive_odometry(stamp, speed_stamps)
    odom = snapshot[0][2]
    assert (odom is not None and odom.get("received_speed_ms") == 1100) == new_speed
    card._dispatch_command()
    assert packets[-1]["values"] == packets[0]["values"]
    assert packets[-1]["obs_stamp_ms"] == packets[0]["obs_stamp_ms"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] == packets[0]["stamp_ms"] + packets[0]["ttl_ms"]


def test_selected_bearing_only_visual_probe_survives_a_new_depth_receipt(monkeypatch):
    card, packets, clock, snapshot = observation_card(monkeypatch)
    _, depth, odom, _ = snapshot[0]
    depth["map"][48:145, 287:354] = 0.
    state, config = card._state, card._config
    state.goal_anchor = None
    config.depth_intrinsics = config.local_geometry.horizontal
    person = {"name": "person", "position": [0., -.6], "confidence": .95}
    for stamp in (700, 800, 900):
        objects = {"timestamp": stamp / 1000, "objects": [dict(person, bbox_norm=[.45, .10, .55, .30])]}
        paired_step(state.tracker.step, detections=objects, depth=dict(depth, frame_id=stamp, source_stamp_ns=stamp),
                           target=state.target, config=config, ego=(0., 0., 0.), ego_measured=True, dt=.1)
    snapshot[0] = acquired_scene({"timestamp": 1., "objects": [person]}, depth, odom, 1000)
    message = card.next_command()
    assert card._last_decision.dwa_acceptance.motion_guard.probe_region == ((0., -.6), ())
    advance_snapshot(snapshot, clock, 1010)
    card._publish_command(message)
    assert packets[-1]["values"] == message["values"] and message["values"][0] > 0.


def tracked_route_card(monkeypatch, *, latest_depth_only=False, target_range=None):
    """A sent route on measured poses, and a feeder for later odometry reports."""
    from plugins.navi.odom import PlanarPose

    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True, target_range=target_range)
    if latest_depth_only:
        card._config.use_obstacle_history = False
    card._descriptor["rate"]["watchdog_ms"] = card._config.watchdog_ms = 500
    _, depth, odom, _ = snapshot[0]
    pose = PlanarPose(1000, ("odom",), 0., 0., 0.)
    odom.update(motion_pose=pose, obstacle_pose=pose)
    depth["obstacle_capture_pose"] = pose
    assert card._stage_command(card.next_command(), card._output_epoch)
    assert len(packets) == 1 and packets[0]["values"][0] > .1

    def feed(stamp, rate, *, sample=None, frame=None, same_pose=False):
        # One report: a new pose, with either a new or a repeated speed sample.
        objects, image, previous, received = snapshot[0]
        current = PlanarPose(stamp, pose.frame, (stamp - 1000) / 10000, 0., 0.)
        if same_pose:
            current = replace(previous["motion_pose"], stamp_ms=stamp)
        if frame is not None:
            image = dict(image, map=frame, frame_id=stamp, capture_ms=stamp, control_ms=stamp,
                         source_stamp_ns=stamp, obstacle_capture_pose=current)
        sample = stamp if sample is None else sample
        snapshot[0] = objects, image, dict(
            previous, vx=rate, motion_pose=current, obstacle_pose=current, source_sample_id=sample,
            received_ms=stamp, velocity_history=(*previous["velocity_history"], (stamp, sample, (rate, 0., 0.)))), received
        clock[0] = stamp

    return card, packets, clock, snapshot, feed


def test_capture_successful_wire_packets_and_interrupted_route(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=plugin.log.name)
    card, packets, clock, _, _ = tracked_route_card(monkeypatch)
    previous = card._publisher.publish

    def failed_write(payload):
        raise RuntimeError("transport unavailable")

    card._publisher.publish = failed_write
    card._cancel_scheduled_motion(stop=(clock[0], "operator", False), dwa_reason="operator_stop")
    card._publisher.publish = previous
    card._dispatch_command()
    events = [json.loads(r.getMessage().removeprefix("navi wire write: ")) for r in caplog.records
              if r.getMessage().startswith("navi wire write: ")]
    assert len(packets) == len(events) == 2
    for packet, event in zip(packets, events):
        for key in ("seq", "values", "stamp_ms", "ttl_ms", "obs_stamp_ms", "source", "mode"):
            assert event[key] == packet[key]
        assert event["write_ms"] == clock[0] and event["write_monotonic_s"] == clock[0] / 1000
    assert any(events[0]["values"]) and not any(events[1]["values"])
    assert events[1]["reason"] == "operator_stop"
    assert events[1]["route_id"] == events[0]["seq"] == events[0]["route_id"]
    assert events[1]["seq"] > events[0]["seq"] + 1


def test_route_controller_slows_for_curvature_at_directional_yaw_limit():
    command, _ = dwa.track_route(((0., 0.), (.3, .4), (1., .4)), .4, 1., (-.1, .3),
                                 body_origin=(0., 0.), lateral=False)
    vx, vy, wz = command
    # 0.45 m along the first segment is (0.27, 0.36) in the body grid.
    assert 0. < vx < .4 and vy == 0. and wz == pytest.approx(-.1)
    assert wz / vx == pytest.approx(-2 * .36 / (.27 ** 2 + .36 ** 2))


@pytest.mark.parametrize("change", ["background", "new_detection", "changed_payload", "close_person", "expired_range", "expired_matching_range", "driver_expired"])
def test_same_detector_exposure_keeps_original_range_when_depth_advances(monkeypatch, change):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    card._descriptor["rate"]["watchdog_ms"] = card._config.watchdog_ms = 500
    if change.startswith("expired"):
        card._config.max_depth_age_ms = 80
    if change in ("background", "driver_expired"):
        objects, depth, odom, receipt = snapshot[0]
        snapshot[0] = acquired_scene(objects, dict(depth, capture_ms=950), odom, receipt)
    if change == "driver_expired":
        card._descriptor["rate"]["max_obs_age_ms"] = 130
    message = card.next_command()
    assert card._stage_command(message, card._output_epoch)
    original = card._wire_dwa_origin.forward_check
    advance_snapshot(snapshot, clock, 1100)
    objects, depth, odom, receipt = snapshot[0]
    # The detector centre was on the 5 m surface; a later depth exposure at
    # the same pixels has an unrelated range, outside the association gate.
    if change != "expired_matching_range":
        depth["map"][:185, :] = .30 if change == "close_person" else 12.
    if change == "new_detection":
        objects = dict(objects, timestamp=1.1)
        receipt = 1100
    elif change == "changed_payload":
        objects = dict(objects, objects=[dict(objects["objects"][0], confidence=.92)])
    snapshot[0] = (acquired_scene(objects, depth, odom, receipt) if change == "new_detection"
                   else (objects, depth, odom, receipt))
    card._dispatch_command()
    first = packets[0]
    end = first["stamp_ms"] + first["ttl_ms"]
    if clock[0] < end:
        assert len(packets) == 2
        repeat = packets[-1]
        assert repeat["values"] == first["values"]
        assert repeat["obs_stamp_ms"] == first["obs_stamp_ms"] == 1000
        assert repeat["stamp_ms"] + repeat["ttl_ms"] == end
        assert card._wire_dwa_origin.forward_check is original
        if change in ("background", "driver_expired"):
            assert original.target_source_ms == 950
            assert original.target_capture_ms == first["obs_stamp_ms"]
    else:
        assert packets == [first] and card._scheduled_command is None
    count = len(packets)
    clock[0] = end
    card._dispatch_command()
    assert len(packets) == count and card._scheduled_command is None


@pytest.mark.parametrize("change", ["clear", "different_goal", "near_person", "clear_track_only", "near_track_only"])
def test_first_detour_freezes_its_measured_goal_before_publish(monkeypatch, change):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=True)
    state, config = card._state, card._config
    state.goal_anchor = None
    config.depth_intrinsics = config.local_geometry.horizontal
    _, depth, odom, _ = snapshot[0]
    person = {"name": "person", "position": [0., -.6], "confidence": .95,
              "bbox_norm": [.45, .10, .55, .30]}
    for stamp in (700, 800, 900):
        objects = {"timestamp": stamp / 1000, "objects": [person]}
        paired_step(state.tracker.step, detections=objects, depth=dict(depth, frame_id=stamp, source_stamp_ns=stamp,
                           capture_ms=stamp), target="person", config=config, ego=(0., 0., 0.),
                           ego_measured=True, dt=.1)
    snapshot[0] = acquired_scene(objects, depth, odom, 900)
    if change in ("different_goal", "clear_track_only", "near_track_only"):
        remember = policy._remember_detour_goal
        def move_goal(*args):
            remember(*args)
            if change.endswith("track_only"):
                state.goal_anchor = None
            elif state.goal_anchor is not None:
                state.goal_anchor.x += .2
        monkeypatch.setattr(policy, "_remember_detour_goal", move_goal)
    message = card.next_command()
    check = card._staged_dwa_command[1].forward_check
    assert check.planning_guard.association is None and not check.renewable
    assert check.planning_guard.measured_target is not None
    assert (state.goal_anchor is None) == change.endswith("track_only")
    clock[0] = 1010
    if change in ("near_person", "near_track_only"):
        depth = dict(depth, map=depth["map"].copy())
        depth["map"][:150] = config.stop_distance_m
    snapshot[0] = acquired_scene(dict(objects, timestamp=1.01), depth, odom, 1010)
    card._publish_command(message)
    assert packets[-1]["values"] == message["values"] and message["values"][0] > 0
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= check.motion_guard.deadline_ms


@pytest.mark.parametrize("target_front,expected_speed", [(1.2, .105), (5., .3)])
def test_published_detour_uses_the_target_approach_speed(monkeypatch, target_front, expected_speed):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    card._config.use_obstacle_history = False
    first = card.next_command()
    assert card._stage_command(first, card._output_epoch)
    advance_snapshot(snapshot, clock, 1100, vx=first["values"][0])
    snapshot[0][1]["map"].fill(5.)
    card._config.k_fwd = .025
    origin = card._wire_dwa_origin
    guard = replace(origin.acceptance.motion_guard, measured_target=((target_front, 0.), 0.))
    origin = replace(origin, acceptance=replace(origin.acceptance, motion_guard=guard))
    card._scheduled_command.dwa_origin = card._wire_dwa_origin = origin

    following = card.next_command()

    assert card._state.dwa_trace.get("retained_route")
    assert following["values"][0] == pytest.approx(expected_speed, abs=.001)


def test_missing_depth_does_not_rewrite_the_sent_direct_command(monkeypatch):
    card, packets, clock = direct_tracking_card(monkeypatch, body=True)
    snapshot = [card._observation_snapshot(with_capture_timing=True)]
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: snapshot[0])
    card._command_timer = object()
    assert card._stage_command(card.next_command(), card._output_epoch)
    work = card._scheduled_command
    first, = packets
    assert work.sent and first["values"][0] > 0.
    original_window = work.expires_ms, work.expires_at
    clock[0] += 100
    objects, _, odom, target_ms = snapshot[0]
    snapshot[0] = objects, None, odom, target_ms

    card._dispatch_command()
    assert packets[-1]["values"] == first["values"] and packets[-1]["obs_stamp_ms"] == first["obs_stamp_ms"]
    assert (work.expires_ms, work.expires_at) == original_window
    card._tick()
    assert card._last_decision.status == policy.BLIND
    clock[0] = work.expires_ms
    count = len(packets)
    card._dispatch_command()
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] == work.expires_ms
    assert len(packets) == count and card._scheduled_command is None


@pytest.mark.parametrize("route", [False, True], ids=["direct", "detour"])
@pytest.mark.parametrize("expired", [False, True])
def test_person_dropout_continues_the_last_wire_twist(monkeypatch, route, expired):
    if route:
        card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    else:
        card, packets, clock = direct_tracking_card(monkeypatch, body=False)
        snapshot = [card._observation_snapshot(with_capture_timing=True)]
        monkeypatch.setattr(card, "_observation_snapshot", lambda **_: snapshot[0])
    card._config.use_obstacle_history = False
    card._descriptor["rate"]["watchdog_ms"] = card._config.watchdog_ms
    card._tick()
    first, = packets
    work = card._scheduled_command
    assert first["values"][0] > 0. and bool(work.dwa_origin) is route
    stamp = 1000 + round(card._config.idle_timeout_s * 1000) + 1 if expired else 1180
    advance_snapshot(snapshot, clock, stamp, vx=first["values"][0])
    _, depth, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene({"timestamp": stamp / 1000, "objects": []}, depth, odom, stamp)

    card._dispatch_command()
    if expired:
        assert not any(any(packet["values"][:2]) for packet in packets[1:])
    else:
        assert card._scheduled_command is work
        assert packets[-1]["values"] == first["values"]
        assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] == work.expires_ms
    card._tick()
    assert all(p["stamp_ms"] + p["ttl_ms"] <= 1000 + card._config.max_obs_age_ms
               for p in packets if any(p["values"][:2]))


def test_direct_target_loss_cannot_authorize_translation_after_range_expires(monkeypatch):
    card, packets, clock = direct_tracking_card(monkeypatch, body=False)
    snapshot = [card._observation_snapshot(with_capture_timing=True)]
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: snapshot[0])
    card._tick()
    first, = packets
    assert first["values"][0] > 0.
    for stamp in range(1100, 2601, 100):
        advance_snapshot(snapshot, clock, stamp, vx=first["values"][0])
        _, depth, odom, _ = snapshot[0]
        snapshot[0] = acquired_scene({"timestamp": stamp / 1000, "objects": []}, depth, odom, stamp)
        card._tick()
    assert card._state.tracker.track is None
    limit = first["obs_stamp_ms"] + card._config.max_obs_age_ms
    assert all(not any(packet["values"][:2]) for packet in packets if packet["stamp_ms"] >= limit)


@pytest.mark.parametrize("paired", [False, True])
def test_mounted_depth_is_paired_to_its_exposure_pose(monkeypatch, paired):
    config, _, view, _ = observation_case()
    card = plugin.NaviPlugin({}, executor=None)
    card._config = config
    card._depth_vendor = {"timestamp_semantics": "source_capture_mapped", "clock_reference": {
        "clock_id": "host_realtime", "timestamp_basis": "host_realtime", "domain_id": "test"}}
    card._binding = {"body_mount": "/test/mount"}
    card._depth_map, card._depth_ms = view["map"], 1300
    card._depth_source_ns = 1000 * 10**6
    card._mounts[card._depth_source_ns] = (config.scan_geometry.base_from_optical, True)
    frame = ("odom", "base_link")
    for stamp, x in ((975, .0), (1025, .02), (1300, .12)) if paired else ((1300, .12),):
        card._obstacle_poses.append((stamp * 10**6, policy.PlanarPose(stamp, frame, x, 0., 0.)))
    monkeypatch.setattr(plugin.time, "time", lambda: 1.30)

    _, depth, _, _ = card._observation_snapshot(with_capture_timing=True)

    assert depth["frame_id"] == 1300
    assert depth["capture_ms"] == 1000
    pose = depth.get("obstacle_capture_pose")
    if paired:
        assert pose.stamp_ms == 1000 and pose.x == pytest.approx(.01)
    else:
        assert pose is None


def test_route_renews_on_a_new_view_after_the_last_packet_expires(monkeypatch):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    card._config.use_obstacle_history = False
    card._tick()
    first, = packets
    work = card._scheduled_command
    assert work.dwa_origin.acceptance.route_points
    stamp = work.expires_ms + 1
    for t in (1100, 1200, stamp):
        advance_snapshot(snapshot, clock, t, vx=first["values"][0], record_speed=True)
    _, depth, odom, _ = snapshot[0]
    old_objects, _, _, _ = snapshot[0]
    snapshot[0] = acquired_scene(dict(old_objects, timestamp=stamp / 1000), depth, odom, stamp)

    card._dispatch_command()

    assert card._scheduled_command is None and packets == [first]
    card._tick()
    assert packets[-1]["stamp_ms"] == stamp and packets[-1]["values"][0] > 0.
    assert card._scheduled_command is not work


def test_search_handoff_from_pose_to_velocity_keeps_turning(monkeypatch):
    card, packets, clock, snapshot = observation_card(monkeypatch)
    card._command_timer = object()
    cfg, state = card._config, card._state
    cfg.use_obstacle_history = False
    state.goal_anchor = None
    state.commanded = (0., 0., 0.)
    state.missing_frames = cfg.lost_frames - 1
    _, depth, odom, _ = snapshot[0]
    frame = np.full_like(depth["map"], 5.)
    objects = {"timestamp": 1.0, "objects": []}
    measured = dict(odom, vx=0., received_speed_ms=1000,
                    velocity_history=((1000, 1000, (0., 0., 0.)),))
    snapshot[0] = acquired_scene(objects, dict(depth, map=frame), measured, 1000)
    card._tick()
    first, = packets
    assert first["values"][5] and not any(first["values"][:5])
    state.motion_source = "pose"
    advance_snapshot(snapshot, clock, 1110, vx=0.)
    objects, depth, odom, _ = snapshot[0]
    odom.update(received_speed_ms=1110, velocity_history=(*measured["velocity_history"], (1110, 1110, (0., 0., 0.))))
    snapshot[0] = acquired_scene(objects, depth, odom, 1000)

    card._tick()

    assert all(packet["values"] == first["values"] for packet in packets), card._last_decision
    assert state.feedback_guard_s == 0.
    assert state.motion_source == "measured"


@pytest.mark.parametrize("body", [True, False])
def test_negotiated_packet_delta_is_applied_before_the_selected_wire_sweep(monkeypatch, body):
    card, packets, _, _ = observation_card(monkeypatch, body=body)
    # Limits are in driver packet units, while the odometry body is already moving.
    card._config.command_step = (.08, .06, .12)
    prior = card._wire_twist or card._state.commanded
    message = card.next_command()
    assert message is not None and any(message["values"])
    cmd = tuple(message["values"][i] for i in (0, 1, 5))
    assert all(abs(v - p) <= step + 1e-10 for v, p, step in zip(cmd, prior, card._config.command_step))
    proof = card._last_decision.dwa_acceptance.motion_guard
    assert proof.trace.command == cmd and proof.trace.stopped
    if body:
        card._publish_command(message)
    else:
        assert card._stage_command(message, card._output_epoch)
    assert packets[-1]["values"] == message["values"]


@pytest.mark.parametrize("pending_first", [True, False])
def test_superseded_direct_range_is_not_restored_by_another_pending_detector(monkeypatch, pending_first):
    from plugins.navi.odom import PlanarPose

    card, packets, clock = direct_tracking_card(monkeypatch, body=False)
    objects, depth, odom, receipt = card._observation_snapshot(with_capture_timing=True)
    initial = depth["target_observation"]
    ns = receipt * 10**6
    card._depth_history.add(dict(initial.depth, source_key=initial.source_key, source_stamp_ns=ns))
    card._pair_source, card._pair_clock_mapped = initial.source_key, True
    card._pair_stamps_comparable = True  # This fixture injects a negotiated capture source.
    card._objects = initial.detections
    card._pending_detections[ns] = (card._objects, receipt)
    card._join_target(ns, receipt)
    original = card._target_observation
    assert original is not None and original.revision not in card._superseded_pair_revisions
    live = [objects, depth, odom, receipt]
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: (
        live[0], dict(live[1], target_observation=card._target_observation,
                      superseded_target_revisions=frozenset(card._superseded_pair_revisions)), live[2], live[3]))
    message = card.next_command()
    assert message["values"][0] > 0
    def correct():
        card._obstacle_poses.append((ns, PlanarPose(receipt, ("odom",), -.3, 0., 0.)))
        card._refresh_target_geometry()

    def pending():
        clock[0] += 10
        payload = dict(objects, timestamp=clock[0] / 1000, source_stamp_ns=clock[0] * 10**6)
        card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))
        live[0], live[3] = card._objects, card._objects_ms
        assert card._target_observation is None

    for event in ((pending, correct) if pending_first else (correct, pending)):
        event()
    assert original.revision in card._superseded_pair_revisions
    card._stage_command(message, card._output_epoch)
    assert packets[-1]["values"] == message["values"]
    card.next_command()
    assert card._last_decision.distance_m is None
    track = card._state.tracker.track
    assert track.measured_point is None and not track.navigation_range_known


def test_pause_can_write_while_the_next_command_is_serializing(monkeypatch):
    card, packets, clock, snapshot, feed = tracked_route_card(monkeypatch)
    feed(1100, .1, frame=snapshot[0][1]["map"])
    objects, depth, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene(dict(objects, timestamp=1.1), depth, odom, 1100)
    message = card.next_command()
    entered, release = threading.Event(), threading.Event()
    original = json.dumps
    def suspend(*args, **kwargs):
        if (threading.current_thread() is candidate and not entered.is_set()
                and isinstance(args[0], dict) and args[0].get("schema") == "motus.control/1"):
            entered.set()
            assert release.wait(3)
        return original(*args, **kwargs)
    monkeypatch.setattr(json, "dumps", suspend)
    candidate = threading.Thread(target=card._stage_command, args=(message, card._output_epoch))
    stopped = threading.Event()
    def pause():
        card._cancel_scheduled_motion(block=True, stop=(clock[0], "operator", True))
        stopped.set()
    pauser = threading.Thread(target=pause)
    candidate.start()
    try:
        assert entered.wait(2)
        pauser.start()
        assert stopped.wait(.5)
        assert len(packets) == 2 and not any(packets[-1]["values"])
    finally:
        release.set()
        candidate.join(3)
        if pauser.ident:
            pauser.join(3)
    assert len(packets) == 2


def test_same_depth_bytes_use_prepared_surface_classification():
    config, _, depth, _ = observation_case()
    geometry = config.scan_geometry
    frame = depth["map"].copy()
    patch = np.zeros(frame.shape, bool)
    patch[235:247, 311:329] = True
    frame[patch] = .55
    evidence = plugin.depth_mod.classify_surface(frame, geometry.horizontal, geometry.vertical, geometry=geometry)
    ground = evidence.ground & ~patch
    uncertain = replace(evidence, ground=ground, obstacle=evidence.obstacle & ~patch, unknown=evidence.unknown | patch)
    occupied = replace(uncertain, obstacle=uncertain.obstacle | patch, unknown=uncertain.unknown & ~patch)
    floor = replace(uncertain, ground=ground | patch, unknown=uncertain.unknown & ~patch)
    planes = [local_path.DepthProjection.received(frame, ground, surface).sweep_planes(
        geometry, config.half_width_m, False) for surface in (uncertain, occupied, floor)]
    uncertain, occupied, floor = planes
    assert uncertain.valid_rays == occupied.valid_rays == floor.valid_rays
    promoted = occupied.occupied & ~uncertain.occupied
    assert promoted and promoted & uncertain.ambiguous
    supported = floor.confirmed & ~uncertain.confirmed
    assert supported
    assert supported & ~uncertain.confirmed

def _during_packet_encoding(monkeypatch, callback):
    dumps = json.dumps
    def encode(data, *args, **kwargs):
        result = dumps(data, *args, **kwargs)
        if isinstance(data, dict) and data.get("schema") == "motus.control/1" and any(data["values"]):
            callback(data)
        return result
    monkeypatch.setattr(json, "dumps", encode)


def _committed_recovery_turn_card(monkeypatch, *, measured_pose, pivot=0.):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=True, live_target=True)
    if pivot:
        card._config.scan_geometry = replace(card._config.scan_geometry, rotation_center=(pivot, 0.))
    if measured_pose:
        pose = plugin.odom_mod.PlanarPose(1000, ("odom",), 0., 0., 0.)
        snapshot[0][2].update(motion_pose=pose, obstacle_pose=pose)
        snapshot[0][1]["obstacle_capture_pose"] = pose
    first = card.next_command()
    card._descriptor["rate"]["watchdog_ms"] = card._config.watchdog_ms
    assert card._stage_command(first, card._output_epoch)
    active = card._scheduled_command
    route = replace(card._state.committed_route, route_points=((0., 0.), (0., .7), (1., .7)),
                    locks_detour=True, passage_exit=None, blocker_exit=None)
    active.dwa_origin = card._wire_dwa_origin = replace(active.dwa_origin, acceptance=route)
    card._state.committed_route = route
    card._cancel_scheduled_motion(stop=(1000, "wait for measured stop", False))
    card._config.floor_vx = .15
    advance_snapshot(snapshot, clock, 1050, vx=0., record_speed=True)
    objects, depth, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene(dict(objects, timestamp=1.05), depth, odom, 1050)
    message = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    assert accepted is not None and accepted.route_recovery and accepted.command[:2] == (0., 0.)
    assert accepted.route_points and not accepted.angle_controlled
    advance_snapshot(snapshot, clock, 1060, vx=0., record_speed=True)
    card._stage_command(message, card._output_epoch)
    assert tuple(packets[-1]["values"][i] for i in (0, 1, 5)) == accepted.command
    assert card._wire_forward_check.motion_guard.trace.stopped
    return card, packets, clock, snapshot, accepted


@pytest.mark.parametrize("reject_write", [False, True])
def test_registered_repair_changes_logical_route_only_after_successful_write(monkeypatch, reject_write):
    card, packets, clock, snapshot, first = selected_card(monkeypatch, body=True, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    old = card._state.committed_route
    basis = card._state.route_commitment
    assert basis is not None
    card._cancel_scheduled_motion(stop=(1000, "measured standstill", False))
    assert card._wire_route_id is None and card._state.route_commitment is basis
    advance_snapshot(snapshot, clock, 1050, vx=0., record_speed=True)
    objects, depth, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene(dict(objects, timestamp=1.05), depth, odom, 1050)
    message = card.next_command()
    origin = card._staged_dwa_command[1]
    proposal = replace(origin.acceptance, followed_route=False, repair_parent=basis.route_id,
                       repair_side=basis.side)
    card._staged_dwa_command = message["seq"], replace(origin, acceptance=proposal)
    assert card._state.committed_route is old and card._state.route_commitment is basis
    if reject_write:
        # A different parent wins before this candidate reaches the output lock.
        card._state.route_commitment = replace(basis, route_id=("newer", 7))
    card._stage_command(message, card._output_epoch)
    if reject_write:
        assert not any(packets[-1]["values"])
        assert card._state.committed_route is old
    else:
        assert packets[-1]["values"] == message["values"] and any(packets[-1]["values"])
        installed = card._state.route_commitment
        assert installed.lineage == basis.lineage and installed.route_id == (card._wire_session, packets[-1]["seq"])
        assert installed.anchor is basis.anchor and installed.generation == basis.generation
        assert installed.axis == basis.axis and installed.side == basis.side


@pytest.mark.parametrize("failure", ["complete", "deadline", "missing_family", "occluded"])
def test_distinct_failed_views_gate_body_passage_side_comparison(monkeypatch, failure):
    card, _, _, snapshot, message = selected_card(monkeypatch, body=True, live_target=True)
    assert card._stage_command(message, card._output_epoch)
    state, cfg = card._state, card._config
    basis, old = state.route_commitment, state.committed_route
    original_anchor = state.goal_anchor
    scan = state.active_scan
    scan.motion = (0., 0., 0.)
    route = local_path.Detour(None, old.route_points, cfg.scan_geometry,
                              passage_exit=((.7, -.3), (.7, .1)), corridor_corner=True)
    calls = []
    def search(depth, config, active, geometry, ahead, directions, distance, bearing, *, repair, **kwargs):
        parent, constraint, incumbent = repair
        assert parent is basis and incumbent.passage_exit == route.passage_exit and incumbent.corridor_corner
        assert distance == pytest.approx(np.hypot(original_anchor.x, original_anchor.y))
        calls.append((depth["source_stamp_ns"], constraint[-1]))
        state.dwa_trace.setdefault("repair_searches", []).append(dict(blocked=failure == "complete"))
        return False
    monkeypatch.setattr(policy, "_start_detour_segment", search)
    for i, ns in enumerate((1001, 1001, 1002, 1003, 1003, 1004, 1005)):
        depth = dict(snapshot[0][1], capture_ms=1000+i, control_ms=1000+i, source_stamp_ns=ns,
                     source_key=("synthetic-camera", 1))
        scan.source_frame, scan.view_source_key = ns, depth["source_key"]
        state.dwa_trace = dict(attempts=[dict(
            committed_search_complete=failure == "complete",
            reason="search_deadline" if failure == "deadline" else "no_admissible_candidates",
            rejected={"occluded_prefix" if failure == "occluded" else "footprint_collision": 1},
            uncovered_families=["standing_turn"] if failure == "missing_family" else [])])
        assert policy._repair_committed_route(depth, cfg, state, cfg.scan_geometry, route, old.motion_guard.pose,
                                              state.dwa_trace["attempts"][-1]) is None
    assert state.goal_anchor is original_anchor and state.committed_route is old
    expected = [(1001, basis.side), (1001, basis.side), (1002, basis.side),
                (1003, basis.side), (1003, -basis.side), (1003, basis.side), (1003, -basis.side),
                (1004, basis.side), (1004, -basis.side), (1005, basis.side), (1005, -basis.side)]
    assert calls == (expected if failure == "complete" else [])


@pytest.mark.parametrize("switch_side,survey", [(False, "native"), (True, "native"), (True, "sparse"),
                                             (True, "current_knot"), (True, "paired_knots"),
                                             (True, "offset"), (True, "rolling_offset"),
                                             (True, "stale_feedback"), (True, "uncertain_branch")])
def test_current_failure_publishes_only_a_qualified_body_repair(monkeypatch, switch_side, survey):
    from plugins.navi.odom import VelocityTimeline

    sparse = survey == "sparse"
    card, packets, clock, snapshot = observation_card(monkeypatch, body=True, live_target=True)
    if sparse:
        card._config.use_lateral = True
    first = card.next_command()
    assert card._stage_command(first, card._output_epoch)
    state = card._state
    basis, old = state.route_commitment, state.committed_route
    card._cancel_scheduled_motion(stop=(1000, "stopped on retained route", False))
    select = policy._dwa_detour
    def retained_blocked(depth, cfg, state, route, *args, **kwargs):
        incumbent = kwargs.get("follow_published") and not kwargs.get("recovery")
        constraint = kwargs.get("side_constraint")
        if incumbent and switch_side:
            # Survey the local branch. Unrelated space behind the robot remains unknown.
            scan = state.active_scan
            observed = scan.observed_grid()
            view = scan.views[-1]
            free = ~observed[1] & (local_path.FORWARD >= -.30)
            if sparse:
                free[:] = False
                free[-1, -1] = True
            scan.views[-1] = (*view[:2], free, *view[3:])
        if incumbent or (switch_side and constraint is not None and constraint[-1] == basis.side):
            # Isolate repeatable completed failures of the incumbent. All new
            # references use the real route generator, voter, selector and wire proof.
            state.dwa_trace.setdefault("attempts", []).append(dict(reason="no_admissible_candidates",
                committed_search_complete=True, uncovered_families=[], rejected={"footprint_collision": 1}))
            state.dwa_trace["fallback_reason"] = "no_admissible_candidates"
            return None
        return select(depth, cfg, state, route, *args, **kwargs)
    monkeypatch.setattr(policy, "_dwa_detour", retained_blocked)
    compared = []
    use_timeline = survey not in ("native", "sparse")
    if use_timeline:
        compare = policy._repair_detour_segment
        def compare_with_timeline(depth, cfg, state, geometry, ahead, distance, bearing, commitment, constraint, route):
            if constraint[-1] != basis.side:
                return compare(depth, cfg, state, geometry, ahead, distance, bearing, commitment, constraint, route)
            capture, now = depth["capture_ms"], depth["control_ms"]
            compared.append((capture, now))
            scan = state.active_scan
            view = scan.views[-1]
            assert view[5][0] == capture < now
            timeline = VelocityTimeline()
            lag = {"offset": 1, "rolling_offset": 1, "stale_feedback": 15, "uncertain_branch": 15}.get(survey, 0)
            feedback = now - lag
            knots = (now,) if survey == "current_knot" else (capture, feedback)
            twist = (.025, 0., .03) if survey == "rolling_offset" else (0., 0., 0.)
            for stamp in knots:
                timeline = timeline.insert((stamp, stamp, twist), gap_ms=250)
            odom = {"velocity_timeline": timeline}
            measured = policy.dwa_grid_pose(scan, geometry, now, odom)
            at_capture = policy.dwa_grid_pose(scan, geometry, capture, odom)
            assert measured.stamp_ms == feedback
            assert (at_capture is not None) == (survey != "current_knot")
            if survey == "rolling_offset":
                assert measured.x != at_capture.x and measured.yaw != at_capture.yaw
            if survey == "stale_feedback":
                cfg = replace(cfg, max_feedback_gap_ms=lag)
            if survey == "uncertain_branch":
                # At the far end of the surveyed branch this angular envelope
                # can move collision evidence into a different measured cell.
                cfg = replace(cfg, gap_speed_bounds=(.30, .20, 3.))
            # Replace only the evidence available to this same-side comparison.
            # The alternate, if admitted, must reach the normal selector and writer.
            original, original_motion = state.dwa_odom, scan.motion
            try:
                state.dwa_odom, scan.motion = odom, twist
                scan.views[-1] = (*view[:5], (capture, None), *view[6:])
                return compare(depth, cfg, state, geometry, ahead, distance, bearing, commitment, constraint, route)
            finally:
                state.dwa_odom, scan.motion, scan.views[-1] = original, original_motion, view
        monkeypatch.setattr(policy, "_repair_detour_segment", compare_with_timeline)
    sources = (1020, 1020, 1040, 1060) if switch_side else (1020,)
    for i, source in enumerate(sources):
        now = 1040 + i * 20
        advance_snapshot(snapshot, clock, now, vx=0., record_speed=True)
        objects, depth, odom, _ = snapshot[0]
        depth = dict(depth, source_stamp_ns=source, capture_ms=source, source_key=("synthetic-camera", 1))
        snapshot[0] = acquired_scene(dict(objects, timestamp=now/1000), depth, odom, now)
        message = card.next_command()
        assert state.route_commitment is basis and state.committed_route is old
        if use_timeline and source == sources[-1]:
            assert compared == [(1020, 1040), (1020, 1060), (1040, 1080), (1060, 1100)]
        if survey in ("sparse", "current_knot", "stale_feedback", "uncertain_branch") or source < sources[-1]:
            assert not any(message["values"])
            if source == sources[-1]:
                assert not state.same_side_failures.samples
                assert state.dwa_trace["repair_searches"]
                assert all(s["side"] == basis.side and not s["complete"] for s in state.dwa_trace["repair_searches"])
                assert card._stage_command(message, card._output_epoch)
                assert not any(packets[-1]["values"])
        else:
            proposal = card._last_decision.dwa_acceptance
            assert proposal is not None, state.dwa_trace
            expected_side = -basis.side if switch_side else basis.side
            assert proposal.repair_parent == basis.route_id and proposal.repair_side == expected_side
            if switch_side:
                constraint = proposal.motion_guard.repair_constraint
                assert max(local_path.route_side_offset(f, r, constraint) for f, r in proposal.route_points) > local_path.RESOLUTION/2
                assert len(proposal.repair_evidence) == 3
            assert proposal.motion_guard.trace.stopped and proposal.motion_guard.check.accepted
            assert card._stage_command(message, card._output_epoch)
            assert packets[-1]["values"] == message["values"]
            assert state.route_commitment.lineage == basis.lineage and state.route_commitment.route_id != basis.route_id
            assert state.route_commitment.side == expected_side and state.goal_anchor is basis.anchor


def _registered_wall_card(monkeypatch):
    from plugins.navi.odom import PlanarPose
    card, packets, clock, snapshot = observation_card(monkeypatch, body=True, live_target=True)
    cfg = card._config
    cfg.use_lateral, cfg.vy_max = True, .30
    cfg.use_obstacle_history = True
    card._command_timer = object()
    card._descriptor["rate"]["watchdog_ms"] = cfg.watchdog_ms
    objects, depth, odom, receipt = snapshot[0]
    pose = PlanarPose(1000, ("odom",), 0.,0.,0.)
    odom.update(motion_pose=pose, obstacle_pose=pose)
    depth["obstacle_capture_pose"] = pose
    wall = np.isclose(local_path.RIGHT, .30)
    squares = local_path.occupied_squares(wall)
    # Supply the surveyed wall to the planner, preserving real target acquisition and motion checks.
    source = policy._dwa_motion_inputs
    def inputs(*args, **kwargs):
        result, grid = source(*args, **kwargs)
        return (replace(result, observed=(squares,)), (~wall, wall)) if result else (result,grid)
    monkeypatch.setattr(policy, "_dwa_motion_inputs", inputs)
    monkeypatch.setattr(card._state.active_scan, "_project_view", lambda *_: (~wall,wall))
    def block_path():
        nonlocal squares
        wall[np.isclose(local_path.FORWARD,.25) & np.isclose(local_path.RIGHT,0.)] = True
        squares = local_path.occupied_squares(wall)
    return card, packets, clock, snapshot, pose, block_path


@pytest.mark.parametrize("slope", [0., .25])
def test_policy_releases_short_portal_reference_after_generated_far_face(monkeypatch, slope):
    from plugins.navi.odom import PlanarPose
    card, _, clock, snapshot = observation_card(monkeypatch, body=True, live_target=True)
    objects, depth, odom, receipt = snapshot[0]
    pose = PlanarPose(1000, ("odom",), 0., 0., 0.)
    odom.update(motion_pose=pose, obstacle_pose=pose)
    depth["obstacle_capture_pose"] = pose
    cfg, state = card._config, card._state
    geom = cfg.scan_geometry
    initial = card.next_command()
    assert card._stage_command(initial, card._output_epoch)
    original = card._last_decision.dwa_acceptance
    assert original is not None
    f, r = local_path.FORWARD, local_path.RIGHT
    rails = (f >= .45-1e-8) & (f <= .95+1e-8) & (abs(abs(r-slope*(f-.55))-.35) <= .026)
    generated = next(local_path.opening_routes(depth["map"], rails, geom, .15, .55, (2., 0.), True, None, (0.,)*3))
    branch, clipped = policy._dwa_route_reference(generated, 2, (2.,0.), cfg.stop_distance_m, cfg.stop_tolerance_m)
    assert len(clipped.points) < len(generated.points)
    route = replace(original, locks_detour=True, route_points=clipped.points, passage_exit=clipped.passage_exit,
                    exit_face=clipped.exit_face, blocker_exit=clipped.blocker_exit)
    state.committed_route = state.published_dwa_route = route
    rear = geom.rear + route.motion_guard.footprint.clearance_margin_m
    for stamp, station, expect_release in ((1040, .90+rear, False), (1080, 1.03+rear, True)):
        clock[0] = stamp
        current = replace(pose, stamp_ms=stamp, x=station)
        state.dwa_odom = dict(odom, motion_pose=current, obstacle_pose=current, received_ms=stamp, source_sample_id=stamp)
        active = dict(depth, control_ms=stamp)
        policy._follow_published_route(active, cfg, state, geom, 3., 0., foreground=True)
        assert (state.committed_route is None) == expect_release


@pytest.mark.parametrize("block_at_write,slow_only", [(False, False), (False, True), (True, False)])
def test_ordinary_short_wall_reference_selects_a_stopped_successor_before_first_write(monkeypatch, block_at_write, slow_only):
    card, packets, _, _, _, block = _registered_wall_card(monkeypatch)
    if slow_only:
        card._config.vx_max = .075
        card._config.floor_vy_moving = .30
    detour = policy._dwa_detour
    def short_reference(depth, config, state, route, *args, **kwargs):
        kwargs["alternates"] = ()
        return detour(depth, config, state, replace(route, points=((0.,0.),(.32,0.))), *args, **kwargs)
    monkeypatch.setattr(policy, "_dwa_detour", short_reference)
    initial = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    assert accepted and accepted.route_points == ((0.,0.),(.32,0.))
    trace = accepted.motion_guard.trace
    assert trace.stopped and trace.travel_bound_m <= .32
    assert accepted.preserve_clearance_command and accepted.motion_guard.recovery_points == accepted.route_points
    if slow_only:
        assert accepted.command == (.075, 0., 0.) and trace.travel_bound_m == pytest.approx(.121, abs=.001)
    assert dwa.recovery_progress(accepted.route_points, trace, accepted.motion_guard.footprint.half_width) is not None
    if block_at_write:
        block()
    assert card._stage_command(initial, card._output_epoch)
    assert len(packets) == 1
    assert any(packets[-1]["values"]) and packets[-1]["values"] == initial["values"]
    assert card._wire_dwa_origin.acceptance is accepted
    assert card._wire_forward_check.motion_guard.trace.command == accepted.command
    if block_at_write:
        refreshed = card.next_command()
        assert not any(refreshed["values"][:2])


@pytest.mark.parametrize("pivot_forward", [0., .20])
def test_nearly_aligned_finite_leg_selects_a_stopped_trace(monkeypatch, pivot_forward):
    card, packets, clock, snapshot, pose, _ = _registered_wall_card(monkeypatch)
    cfg = card._config
    cfg.use_lateral, cfg.wz_max, cfg.floor_wz, cfg.floor_wz_moving = False, .4, .1, .5
    cfg.scan_geometry = replace(cfg.scan_geometry, rotation_center=(pivot_forward, 0.))
    # A nearly parallel finite leg starts ~4.8 cm to the right of the pivot.
    route = ((-.10, .0479), (1.20, .0492))
    detour = policy._dwa_detour
    def finite_leg(depth, config, state, reference, *args, **kwargs):
        kwargs.update(branch="route", alternates=())
        return detour(depth, config, state, replace(reference, points=route), *args, **kwargs)
    monkeypatch.setattr(policy, "_dwa_detour", finite_leg)
    message = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    assert accepted and accepted.command[0] > 0. and accepted.command[1:] == (0., 0.)
    assert accepted.motion_guard.trace.stopped and accepted.motion_guard.check.accepted
    assert card._stage_command(message, card._output_epoch)
    assert packets[0]["values"] == message["values"] and any(message["values"])
    assert card._wire_forward_check.motion_guard.trace.command == accepted.command


def test_ordinary_finite_standing_turn_selects_a_stopped_route(monkeypatch):
    from plugins.navi.odom import PlanarPose

    card, packets, clock, snapshot = observation_card(monkeypatch, body=True, live_target=True)
    card._config.floor_vx = .15
    card._state.commanded = (0., 0., 0.)
    objects, depth, odom, receipt = snapshot[0]
    pose = PlanarPose(1000, ("odom",), 0., 0., 0.)
    stopped = (0., 0., 0.)
    odom.update(vx=0., velocity_history=((1000, 1000, stopped),), motion_pose=pose, obstacle_pose=pose)
    depth["obstacle_capture_pose"] = pose
    angle = np.deg2rad(8.)
    route = ((0., 0.), (.10*np.cos(angle), -.10*np.sin(angle)))
    detour = policy._dwa_detour
    def finite_leg(depth, config, state, reference, *args, **kwargs):
        kwargs.update(branch="route", alternates=(), guidance=False)
        return detour(depth, config, state, replace(reference, points=route), *args, **kwargs)
    monkeypatch.setattr(policy, "_dwa_detour", finite_leg)

    message = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    assert accepted and not accepted.route_recovery and not accepted.preserve_clearance_command
    guard = accepted.motion_guard
    assert accepted.command[:2] == (0., 0.) and accepted.command[2] > 0.
    assert guard.trace.stopped and guard.check.accepted and guard.finite_points == route
    assert dwa.recovery_progress(route, guard.trace, guard.footprint.half_width) is not None

    assert card._stage_command(message, card._output_epoch)
    sent, = packets
    assert sent["values"] == message["values"] == [0., 0., 0., 0., 0., accepted.command[2]]
    assert card._wire_forward_check.motion_guard.trace.command == accepted.command
    assert sent["stamp_ms"] + sent["ttl_ms"] <= guard.deadline_ms
