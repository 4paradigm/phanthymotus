"""DWA keeps measured obstacles registered across optional absolute-pose delivery."""
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from navi_acquisition import paired_step
from plugins.navi import active_scan, local_path, plugin, policy
from plugins.navi.odom import PlanarPose
from test_navi_dwa_integration import observation_case


WORLD = ("odom", "base_link", "body", 4, "cal", 7, 3)


def measured_case(*, body=False):
    config, state, original, original_odom = observation_case(body=body, attempted=False)
    history = []

    def sample(index, *, absolute=False, frame=WORLD, offset_ms=0):
        stamp = 1000 + 100 * index
        history.append((stamp, stamp, (.1, 0., 0.)))
        depth = dict(original, frame_id=stamp, capture_ms=stamp, control_ms=stamp, source_stamp_ns=stamp)
        odom = dict(original_odom, received_ms=stamp, source_sample_id=stamp,
                    velocity_history=tuple(history))
        if absolute:
            # The body moves along world +y with its forward axis rotated 90 degrees.
            pose = PlanarPose(stamp + offset_ms, frame, 10., 20. + index * .01, math.pi / 2)
            odom.update(obstacle_pose=pose, motion_pose=pose)
            depth['obstacle_capture_pose'] = pose
        return depth, odom

    def step(index, **kwargs):
        depth, odom = sample(index, **kwargs)
        decision = policy.step(target_observation=None, detections=None, depth=depth, odom=odom, config=config,
                               state=state, dt=.1, dwa_admission_ms=100)
        return decision, depth, odom

    return config, state, sample, step


@pytest.mark.parametrize("body", [False, True], ids=["camera", "body"])
@pytest.mark.parametrize("first_absolute", [False, True], ids=["appears", "disappears"])
def test_continuous_measured_motion_keeps_dwa_after_absolute_pose_handoff(body, first_absolute):
    _, state, _, step = measured_case(body=body)
    for index in range(12):
        result, _, _ = step(index, absolute=first_absolute if index < 4 else not first_absolute)
        assert result.dwa_acceptance is not None, (index, state.dwa_trace['fallback_reason'])
        assert result.values[0] > 0.
        assert state.active_scan.registered_history or index == 0


@pytest.mark.parametrize("field", [0, 1, 3, 4, 5, 6])
def test_absolute_frame_reset_cannot_relabel_relative_occupied_history(field):
    _, state, _, step = measured_case()
    assert step(0)[0].dwa_acceptance
    assert step(1, absolute=True)[0].dwa_acceptance
    changed = list(WORLD)
    changed[field] = str(changed[field]) + "-reset"
    result, _, _ = step(2, absolute=True, frame=tuple(changed))
    assert result.dwa_acceptance is None
    assert result.values == [0.] * 6
    assert state.dwa_trace['fallback_reason'] == 'geometry_mismatch'


@pytest.mark.parametrize("mount_fallback", [False, True])
@pytest.mark.parametrize("complete_twist", [False, True])
def test_relative_feedback_bridges_optional_absolute_pose_after_a_dropout(mount_fallback, complete_twist):
    config, state, sample, step = measured_case()
    assert step(0)[0].dwa_acceptance
    assert step(1, absolute=True)[0].dwa_acceptance
    assert step(2)[0].dwa_acceptance
    old_reference = state.active_scan.pose_registration
    new_world = ("restarted_odom", *WORLD[1:])
    depth, odom = sample(3, absolute=True, frame=new_world)
    if mount_fallback:
        depth["body_mount_required"] = True
        state.use_body_mount = False
    if not complete_twist:
        odom.update(wz=None, pose_feedback=(.1, 0., 0.))
    result = policy.step(target_observation=None, detections=None, depth=depth, odom=odom, config=config,
                         state=state, dt=.1, dwa_admission_ms=100)
    if not complete_twist:
        assert result.dwa_acceptance is None
        assert state.dwa_trace["fallback_reason"] == "geometry_mismatch"
        return
    assert result.dwa_acceptance is not None
    assert state.active_scan.pose_registration == old_reference
    assert result.dwa_acceptance.motion_guard.pose.frame == WORLD
    assert state.active_scan.registered_history


@pytest.mark.parametrize("offset_ms", [-1000, 1000])
def test_uncovered_absolute_time_cannot_register_old_relative_obstacles(offset_ms):
    _, state, _, step = measured_case()
    assert step(0)[0].dwa_acceptance
    result, _, _ = step(1, absolute=True, offset_ms=offset_ms)
    assert result.dwa_acceptance is None
    assert state.dwa_trace['fallback_reason'] == 'geometry_mismatch'


@pytest.mark.parametrize("timer", [False, True], ids=["direct", "timer"])
@pytest.mark.parametrize("blocked", [False, True])
def test_next_plan_registers_the_new_pose_and_obstacle(monkeypatch, timer, blocked):
    config, state, sample, _ = measured_case()
    initial_depth, initial_odom = sample(0)
    clock = [1.]
    snapshot = [None, initial_depth, initial_odom, 0]
    packets = []
    card = plugin.NaviPlugin({}, executor=None)
    card._config, card._state, card._running = config, state, True
    card._descriptor = {"rate": {"max_obs_age_ms": 800}}
    card._ttl_ms = 400
    card._command_timer = object() if timer else None
    card._publisher = SimpleNamespace(publish=lambda message: packets.append(json.loads(message.data)))
    monkeypatch.setattr(plugin.time, 'time', lambda: clock[0])
    monkeypatch.setattr(plugin.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(card, '_observation_snapshot', lambda **_: tuple(snapshot))
    message = card.next_command()
    assert message and message['values'][0] > 0. and state.dwa_selected
    original_deadline = card._dwa_for_message(message).acceptance.motion_guard.deadline_ms
    depth, odom = sample(1, absolute=True)
    if blocked:
        depth['map'] = np.full_like(depth['map'], .06)
    snapshot[:] = [None, depth, odom, 0]
    clock[0] = 1.1
    if timer:
        assert card._stage_command(message, card._output_epoch)
    else:
        card._publish_command(message)
    assert len(packets) == 1
    assert packets[0]['values'] == message['values']
    assert packets[0]['stamp_ms'] + packets[0]['ttl_ms'] <= original_deadline
    refreshed = card.next_command()
    if blocked:
        assert refreshed is None or refreshed['values'][0] == 0.
    else:
        assert refreshed is not None and refreshed['values'][0] > 0.


def test_registered_camera_front_offset_is_applied_once():
    relative = PlanarPose(1000, ('navi_relative', object()), 0., 0., 0.)
    absolute = PlanarPose(1000, WORLD, 10., 20., math.pi / 2)
    geometry = observation_case(body=False)[0].local_geometry
    origin = replace(relative, x=.20)
    current = replace(absolute, stamp_ms=1100, y=20.30)
    result = policy.dwa_registration(origin, current, 1000, 1100, geometry,
                                     ((.1, 0., 0.),), reference=(relative, absolute))
    assert result.points((1., .3)) == pytest.approx((.9, .3))
    assert result.shift_error == 0.
    assert result.turn_error == 0.


@pytest.mark.parametrize("interrupt", ["gap", "backwards", "missing", "history_missing"])
def test_relative_history_after_feedback_break_cannot_reuse_old_registration(interrupt):
    config, state, sample, step = measured_case()
    assert step(0)[0].dwa_acceptance
    assert step(1, absolute=True)[0].dwa_acceptance
    old_origin = state.active_scan.registered_history[0][5][1]
    before = state.active_scan.pose_registration
    depth, odom = sample(5 if interrupt == 'gap' else 2, absolute=True)
    if interrupt == 'backwards':
        odom['source_sample_id'] = 900
        odom['velocity_history'] = ((odom['received_ms'], 900, (.1, 0., 0.)),)
    elif interrupt == 'missing':
        odom['vx'] = None
        odom['pose_feedback'] = None
    elif interrupt == 'history_missing':
        odom['velocity_history'] = (*odom['velocity_history'][:-1],
                                    (1150, 1150, None), odom['velocity_history'][-1])
    result = policy.step(target_observation=None, detections=None, depth=depth, odom=odom, config=config,
                         state=state, dt=.1, dwa_admission_ms=100)
    assert result.dwa_acceptance is None
    assert state.active_scan.pose_registration is not before
    sources = policy.dwa_scene_sources(state.active_scan, depth['control_ms'])
    reference = policy.dwa_pose_reference(sources, odom)
    with pytest.raises(policy.DwaFrameMismatch):
        policy.dwa_registration(old_origin, odom['obstacle_pose'], 1000, depth['control_ms'],
                                config.local_geometry, ((.1, 0., 0.),), reference=reference)


@pytest.mark.parametrize("through_policy", [False, True], ids=["scan", "policy"])
def test_active_scan_cannot_keep_relative_registration_after_missing_current_feedback(through_policy):
    config, state, sample, step = measured_case()
    assert step(0)[0].dwa_acceptance
    assert step(1, absolute=True)[0].dwa_acceptance
    scan = state.active_scan
    assert scan.begin((1.,))
    old_origin = scan.registered_history[0][5][1]
    depth, odom = sample(2, absolute=True)
    odom['vx'] = odom['pose_feedback'] = None
    if through_policy:
        odom.pop('velocity_history')
        stopped = policy.step(target_observation=None, detections=None, depth=depth, odom=odom, config=config,
                              state=state, dt=.1, dwa_admission_ms=100)
    else:
        stopped = scan.update(depth, odom, config.local_geometry, receipt_only=True)
    assert stopped is not None
    assert scan.pose_registration is None
    assert not scan.poses
    with pytest.raises(policy.DwaFrameMismatch):
        policy.dwa_registration(old_origin, odom['obstacle_pose'], 1000, depth['control_ms'],
                                config.local_geometry, ((.1, 0., 0.),),
                                reference=policy.dwa_pose_reference(scan, odom))


@pytest.mark.parametrize("occupied", [False, True])
def test_registered_free_evidence_clears_only_a_fully_free_original_square(occupied):
    relative = PlanarPose(1000, ('navi_relative', object()), 0., 0., 0.)
    absolute = PlanarPose(1000, WORLD, 10., 20., math.pi / 2)
    before = replace(relative, x=.20)
    current = replace(absolute, stamp_ms=1100, y=20.20)
    squares = local_path.ObstacleSquares(np.array([[.5, 0.]]), 0.)
    clear = np.isclose(local_path.FORWARD, .5) & np.isclose(local_path.RIGHT, 0.)
    hits = clear if occupied else np.zeros_like(clear)
    result = policy._retire_confirmed((1000, before, squares), current, clear, hits, (relative, absolute))
    if occupied:
        assert result is not None and len(result[2].centers) == 1
    else:
        assert result is None


def test_one_stamped_body_pose_keeps_its_frame_after_the_capture_pair_window(monkeypatch):
    card = plugin.NaviPlugin({}, executor=None)
    now = 1240
    monkeypatch.setattr(plugin.time, "time", lambda: now / 1000)
    payload = dict(schema="motus.odom/1", frame="body", stamp_ms=1212, twist=[0.] * 6,
                   pose=dict(stamp_ms=1221, frame_id="odom", child_frame_id="base_link",
                             position=[1., 2., 0.], quaternion=[0., 0., 0., 1.]),
                   vendor=dict(motus_slam=dict(segment_id="seg", measurement=dict(
                       stamp_ns=1221000000, frame_id="odom", clock_epoch="epoch", source_generation="gen"))))
    card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))
    now = 1447
    measured = card.observation(with_capture_timing=True)[2]["obstacle_pose"]
    now = 1485
    odom = card.observation(with_capture_timing=True)[2]
    assert "obstacle_pose" not in odom
    assert odom["motion_pose"] == measured
    payload["stamp_ms"] = now
    card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))
    assert card.observation(with_capture_timing=True)[2]["motion_pose"] == measured
    # A producer may restart at the same measurement timestamp.
    payload["vendor"]["motus_slam"]["measurement"]["clock_epoch"] = "next"
    card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))
    changed = card.observation(with_capture_timing=True)[2]
    assert changed["motion_pose"].frame != measured.frame
    assert changed["pose_feedback"] is None


def test_short_velocity_gap_preserves_blind_hazard_and_expires_old_views_before_restart():
    config, state, depth, original = observation_case(body=False, attempted=False)
    policy.adopt_limits(config, {"limits": {"lower": [-.6, -.4, 0, 0, 0, -1.],
                                            "upper": [.6, .4, 0, 0, 0, 1.]}})
    scan = state.active_scan
    history = []

    def step(stamp, capture=None):
        history.append((stamp, stamp, (0., 0., 0.)))
        frame = dict(depth, frame_id=stamp, capture_ms=stamp if capture is None else capture,
                     control_ms=stamp, source_stamp_ns=stamp)
        odom = dict(original, vx=0., received_ms=stamp, source_sample_id=stamp, velocity_history=tuple(history))
        return policy.step(target_observation=None, detections=None, depth=frame, odom=odom, config=config,
                           state=state, dt=.1, dwa_admission_ms=100)

    assert step(1000).dwa_acceptance
    assert step(1100).dwa_acceptance
    old_frame = scan.motion_frame
    # Persistent side obstacle outside the front camera. The gap could translate
    # the body 0.2 m and rotate it 0.275 rad relative to this one-metre lever arm.
    memory = scan.near_obstacles = active_scan.ObservedObstacles(keep_blind_near=True)
    face = np.isclose(local_path.FORWARD, 0.) & np.isclose(local_path.RIGHT, -1.)
    unknown = np.zeros_like(face)
    for stamp in (900, 1000, 1100):
        pose = PlanarPose(stamp, ("navi_relative", old_frame), 0., 0., 0.)
        memory.remember_view(pose, unknown, face, remember_occupied=face,
                             physical_support=True, source_id=stamp)
    assert (0, 20) in memory.cell_sources
    assert step(1375).values == [0.] * 6
    assert scan.motion_frame is not old_frame
    assert scan.near_obstacles.frame == ("navi_relative", scan.motion_frame)
    assert {(0, 20), (4, 20), (-4, 20)} <= scan.near_obstacles.cells
    assert scan.near_obstacles.free_cells is None or not scan.near_obstacles.free_cells.any()
    for stamp in range(1475, 3576, 100):
        assert step(stamp).values == [0.] * 6
    assert scan.near_obstacles.last_source == 3575
    # Even after the old rolling views expire, a delayed pre-gap image
    # cannot clear the carried side face or reopen the previous command.
    assert step(3675, capture=1360).values == [0.] * 6
    assert step(3775).values == [0.] * 6
    restarted = step(3875)
    assert any(restarted.values)
    guard = restarted.dwa_acceptance.motion_guard
    assert guard.trace.stopped and guard.remembered
    assert {(0, 20), (4, 20), (-4, 20)} <= scan.near_obstacles.cells

    first_envelope = set(scan.near_obstacles.cells)
    assert step(4160).values == [0.] * 6
    assert first_envelope < scan.near_obstacles.cells


@pytest.mark.parametrize("fault", ["long", "clock_reset", "missing_twist", "missing_history_endpoint", "overspeed", "no_bounds"])
def test_unbounded_velocity_gap_keeps_the_original_blind_obstacle(fault):
    config, state, depth, odom = observation_case(body=False, attempted=False)
    if fault != "no_bounds":
        policy.adopt_limits(config, {"limits": {"lower": [-.6, -.4, 0, 0, 0, -1.],
                                                "upper": [.6, .4, 0, 0, 0, 1.]}})
    def step(frame, feedback):
        return policy.step(target_observation=None, detections=None, depth=frame, odom=feedback, config=config,
                           state=state, dt=.1, dwa_admission_ms=100)

    assert step(depth, odom).dwa_acceptance
    scan = state.active_scan
    old = ("navi_relative", scan.motion_frame)
    scan.near_obstacles.frame = old
    scan.near_obstacles.cells.add((0, 20))
    stamp = 1600 if fault == "long" else 1280
    twist = (.8 if fault == "overspeed" else .1, 0., 0.)
    source = 800 if fault == "clock_reset" else stamp
    history = (*odom["velocity_history"], (stamp, source, twist))
    if fault == "missing_twist":
        history += ((stamp + 20, source + 20, None), (stamp + 30, source + 30, twist))
        stamp, source = history[-1][:2]
    if fault == "missing_history_endpoint":
        history = odom["velocity_history"]
    feedback = dict(odom, vx=twist[0], received_ms=stamp, source_sample_id=source, velocity_history=history)
    frame = dict(depth, frame_id=stamp, capture_ms=stamp, control_ms=stamp, source_stamp_ns=stamp)
    assert step(frame, feedback).values == [0.] * 6
    assert scan.motion_frame is not old[1]
    assert scan.near_obstacles.frame == old
    assert (0, 20) in scan.near_obstacles.cells


def test_recovered_rolling_occupancy_keeps_its_window_without_old_free_votes():
    old = active_scan.ObservedObstacles(frame=("old",))
    pose = PlanarPose(1000, old.frame, 0., 0., 0.)
    window, origin = old._free_window(pose)
    window.fill(local_path.FREE)
    window[tuple(np.array((12, 6)) - origin)] = local_path.OCCUPIED
    old.hit_votes.fill(2)
    result = old.after_velocity_gap(("new",), (0., 0.), np.array((.08, .04)), .10)
    assert not result.cells
    assert result.free_cells[tuple(np.array((12, 6)) - origin)] == local_path.OCCUPIED
    assert not np.any(result.free_cells == local_path.FREE)
    assert not result.hit_votes.any()


@pytest.mark.parametrize("sent", [False, True], ids=["first_send", "repeat"])
def test_short_gap_cannot_publish_a_pre_gap_command(monkeypatch, sent):
    from test_navi_dwa_integration import card_for_case

    config, state, depth, odom = observation_case(body=False, attempted=False)
    card, packets = card_for_case(monkeypatch, config, state, depth, odom)
    clock = [1.]
    snapshot = [None, depth, odom, 1000]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    monkeypatch.setattr(plugin.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: tuple(snapshot))
    message = card.next_command()
    assert message["values"][0] > 0.
    if sent:
        card._stage_command(message, card._output_epoch)
        assert packets[-1]["values"][0] > 0.
    clock[0] = 1.280
    sample = (1280, 1280, (.1, 0., 0.))
    snapshot[1:3] = [dict(depth, control_ms=1280, frame_id=1280, capture_ms=1280, source_stamp_ns=1280),
                     dict(odom, received_ms=1280, source_sample_id=1280,
                          velocity_history=(*odom["velocity_history"], sample))]
    if sent:
        card._dispatch_command()
    else:
        card._stage_command(message, card._output_epoch)
    assert all(not any(p["values"]) for p in packets[int(sent):])
    assert all(p["stamp_ms"] + p["ttl_ms"] <= 1250 for p in packets if any(p["values"]))


def test_out_of_window_blind_memory_blocks_restart_even_without_a_visible_projection():
    config, state, depth, odom = observation_case(body=False, attempted=False)
    policy.adopt_limits(config, {"limits": {"lower": [-.6, -.4, 0, 0, 0, -1.],
                                            "upper": [.6, .4, 0, 0, 0, 1.]}})
    def step(stamp):
        return policy.step(target_observation=None, detections=None, depth=dict(depth, frame_id=stamp, control_ms=stamp,
                                                       capture_ms=stamp, source_stamp_ns=stamp),
                           odom=dict(odom, vx=0., received_ms=stamp, source_sample_id=stamp,
                                     velocity_history=((stamp, stamp, (0., 0., 0.)),)),
                           config=config, state=state, dt=.1, dwa_admission_ms=100)

    assert step(1000).dwa_acceptance
    scan = state.active_scan
    old = ("navi_relative", scan.motion_frame)
    scan.near_obstacles.frame = old
    scan.near_obstacles.cells.add((200, 0))
    assert scan.near_projection_pose is None
    for stamp in range(1280, 4081, 100):
        decision = step(stamp)
        assert not any(decision.values)
    assert scan.near_obstacles.frame == old and (200, 0) in scan.near_obstacles.cells


def test_visual_person_without_range_uses_the_same_gap_recovery(monkeypatch):
    config, state, sample, step = measured_case()
    policy.adopt_limits(config, {"limits": {"lower": [-.6, -.4, 0, 0, 0, -1.],
                                            "upper": [.6, .4, 0, 0, 0, 1.]}})
    assert step(0)[0].dwa_acceptance
    scan = state.active_scan
    scan.near_obstacles.frame = ("navi_relative", scan.motion_frame)
    scan.near_obstacles.cells.add((0, 20))
    state.reacquire_generation = 1
    track = SimpleNamespace(observed=True, front_required=True, front_fix=None, measured_range_m=None,
                            range_known=False)
    monkeypatch.setattr(state.tracker, "step", lambda **_: track)
    depth, odom = sample(3)
    result = paired_step(policy.step, detections={}, depth=depth, odom=odom, config=config, state=state, dt=.1,
                         dwa_admission_ms=100)
    assert not any(result.values)
    assert "反馈间隔过长" in result.reason
    assert scan.gap_recheck is not None
    assert scan.near_obstacles.frame == ("navi_relative", scan.motion_frame)


@pytest.fixture
def timed_feedback_card(monkeypatch):
    from test_navi_dwa_integration import card_for_case

    config, state, depth, odom = observation_case(body=False, attempted=False)
    card, packets = card_for_case(monkeypatch, config, state, depth, odom)
    clock = [1.]
    snapshot = [None, depth, odom, 1000]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    monkeypatch.setattr(plugin.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: tuple(snapshot))
    return card, packets, clock, snapshot


@pytest.mark.parametrize("gap_ms", [250, 300])
def test_new_feedback_after_285_ms_can_only_resume_with_the_larger_gap(timed_feedback_card, gap_ms):
    card, packets, clock, snapshot = timed_feedback_card
    card._config.max_feedback_gap_ms = gap_ms
    card._stage_command(card.next_command(), card._output_epoch)
    assert packets[-1]["values"][0] > 0.
    scan = card._state.active_scan
    old_frame = scan.motion_frame

    clock[0] = 1.285
    depth, odom = snapshot[1:3]
    snapshot[1] = dict(depth, frame_id=1285, control_ms=1285, capture_ms=1285, source_stamp_ns=1285)
    snapshot[2] = dict(odom, received_ms=1285, source_sample_id=1285,
                       velocity_history=(*odom["velocity_history"], (1285, 1285, (.10, 0., 0.))))
    card._stage_command(card.next_command(), card._output_epoch)

    assert (scan.motion_frame is old_frame) == (gap_ms == 300)
    assert (packets[-1]["values"][0] > 0.) == (gap_ms == 300)


@pytest.mark.parametrize("gap_ms", [250, 300])
def test_missing_feedback_caps_wire_ttl_even_with_fresh_depth(timed_feedback_card, gap_ms):
    card, packets, clock, snapshot = timed_feedback_card
    card._config.max_feedback_gap_ms = gap_ms
    card._stage_command(card.next_command(), card._output_epoch)
    assert packets[-1]["values"][0] > 0.
    deadline = 1000 + gap_ms
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] == deadline

    depth = snapshot[1]
    for stamp in range(1050, deadline + 1, 50):
        clock[0] = stamp / 1000
        snapshot[1] = dict(depth, frame_id=stamp, control_ms=stamp, capture_ms=stamp, source_stamp_ns=stamp)
        card._dispatch_command()
        assert all(p["stamp_ms"] + p["ttl_ms"] <= deadline for p in packets if any(p["values"]))
    assert not any(p["stamp_ms"] >= deadline and any(p["values"]) for p in packets)


def test_mapped_capture_preserves_geometry_and_receipt_without_a_pose(monkeypatch):
    from plugins.navi.depth import geometry_ms, observation_ms
    from test_navi_timing import card_and_clock, depth_input, scene
    card, clock = card_and_clock(monkeypatch)
    clock[0] = 1170
    depth_input(card, 1000000000, 3100)
    measured = scene(card)
    assert geometry_ms(measured) == 1000
    assert observation_ms(measured) == 1170 and measured.get("obstacle_capture_pose") is None


def _robot_velocity(card, receipt, source, vx, *, vendor=None, vy=0., wz=0.):
    import json
    from types import SimpleNamespace
    payload = dict(schema="motus.odom/1", frame="body", stamp_ms=source,
                   twist=[vx, vy, None, None, None, wz], vendor=vendor or {})
    card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))
    return card._observation_snapshot(with_capture_timing=True)[2]


@pytest.mark.parametrize("when", ["before_publish", "during_serialization"])
def test_historical_edit_preserves_the_original_plan_window(monkeypatch, when):
    import json
    from test_navi_dwa_publish import direct_tracking_card
    card, packets, clock = direct_tracking_card(monkeypatch, body=False)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    _robot_velocity(card, 1000, 850, 0.)
    _robot_velocity(card, 1000, 950, 0.)
    msg = card.next_command()
    assert msg["values"][0] > 0
    # Correct only the speed trajectory on the observation writer. The visual
    # snapshot fixture deliberately retains the exact admitted target and depth.
    revision = card._motion_revision
    if when == "before_publish":
        _robot_velocity(card, 1000, 900, .5)
    else:
        dumps = json.dumps
        def correct(payload, *args, **kwargs):
            if payload.get("schema") == "motus.control/1":
                _robot_velocity(card, 1000, 900, .5)
            return dumps(payload, *args, **kwargs)
        monkeypatch.setattr(json, "dumps", correct)
    card._stage_command(msg, card._output_epoch)
    assert card._motion_revision > revision
    assert packets[-1]["values"] == msg["values"]
    assert packets[-1]["obs_stamp_ms"] == msg["obs_stamp_ms"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= msg["stamp_ms"] + msg["ttl_ms"]


def test_historical_velocity_revises_goal_from_original_point_without_extra_progress(monkeypatch):
    from test_navi_timing import card_and_clock
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    odom = _robot_velocity(card, 1005, 1000, 0.)
    geometry = measured_case()[0].local_geometry
    anchor = policy.DetourGoal(2., 0., generation=7, reference_ms=1000)
    anchor.advance(odom, (0., 0., 0.), 0., geometry=geometry, now_ms=1000)
    clock[0] = 1200
    odom = _robot_velocity(card, 1200, 1200, 0.)
    anchor.advance(odom, (0., 0., 0.), .2, geometry=geometry, now_ms=1200)
    assert anchor.x == pytest.approx(2.)
    clock[0] = 1210
    odom = _robot_velocity(card, 1210, 1100, 1.)
    anchor.advance(odom, (0., 0., 0.), .01, geometry=geometry, now_ms=1210, approach_command=(1., 0.))
    assert anchor.x == pytest.approx(1.9)
    assert anchor.reference_ms == 1200 and anchor.generation == 7 and anchor.approach_travel_m == 0.


def test_component_time_dates_robot_speed_and_unknown_axis_breaks_coverage(monkeypatch):
    from test_navi_timing import card_and_clock
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    _robot_velocity(card, 1005, 1000, .2)
    clock[0] = 1200
    odom = _robot_velocity(card, 1200, 1200, .2, vendor={"sample_timestamps_ms": {"speed": 1000}})
    assert odom["received_ms"] == 1005 and odom["stamp_ms"] == 1000
    clock[0] = 1220
    odom = _robot_velocity(card, 1220, 1220, None, vy=.3)
    assert odom["vx"] is None and odom["vy"] == .3
    from plugins.navi.odom import planar_axes
    assert planar_axes(odom) == (None, .3, 0.)
    assert policy.target_body_pose(1220, odom, (1., 0., 0.)) is None


def test_late_speed_knot_revokes_historical_front_after_new_detector(monkeypatch):
    from test_navi_timing import card_and_clock, depth_input, detector_input, scene
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    _robot_velocity(card, 1005, 1000, 0.)
    clock[0] = 1200
    _robot_velocity(card, 1200, 1200, 0.)
    a = 1150 * 10**6 + 500_000
    depth_input(card, a, 1200)
    detector_input(card, a)
    old = scene(card)["target_observation"]
    assert old.depth["obstacle_capture_pose"].x == 0.
    detector_input(card, 1200 * 10**6)
    clock[0] = 1210
    _robot_velocity(card, 1210, 1100, 1.)
    after = scene(card)
    assert old.revision in after["superseded_target_revisions"]
    corrected = after["target_observation"]
    assert corrected.revision is not old.revision and corrected.revision not in after["superseded_target_revisions"]
    assert corrected.depth["source_stamp_ns"] == a and corrected.observation_ms == old.observation_ms
    assert corrected.depth["obstacle_capture_pose"].x == pytest.approx(.08774875)
    assert old.capture_ms == 1150 and old.depth["frame_id"] == 1200
    assert after["obstacle_capture_pose"].x == pytest.approx(.08774875)


def test_changed_speed_epoch_at_same_stamp_rejects_an_old_epoch(monkeypatch):
    from test_navi_timing import card_and_clock
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    for clock[0], stamp, epoch, speed in ((1005, 1000, 1, .1), (1100, 1100, 1, .1),
                                            (1105, 1100, 2, .5), (1110, 1110, 1, 8.)):
        odom = _robot_velocity(card, clock[0], stamp, speed, vendor={"clock_epoch": epoch})
    assert odom["stamp_ms"] == 1100 and odom["vx"] == .5
    assert odom["velocity_timeline"].at(1000) is None
    assert odom["velocity_timeline"].at(1100).x == 0.


def test_late_speed_does_not_release_a_blind_hazard_through_direct_policy(monkeypatch):
    from test_navi_timing import card_and_clock
    from plugins.navi.active_scan import ActiveScan, MAP_AGE_MS
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    config, state, _, _ = measured_case()
    _robot_velocity(card, 1005, 1000, 0.)
    clock[0] = 1200
    odom = _robot_velocity(card, 1200, 1200, 0.)
    look = state.active_scan = ActiveScan(receipt_only=True, keep_physical_views=True)
    look._sync_source_motion(odom["velocity_timeline"])
    # A near face observed at 1170 is now outside the newest camera view.
    occupied = np.zeros(local_path.SHAPE, dtype=bool)
    occupied[local_path.START[0]+3, local_path.START[1]-1] = True
    look.near_obstacles.remember(odom["velocity_timeline"].at(1170), occupied)
    clock[0] = 1210
    odom = _robot_velocity(card, 1210, 1100, 1.)
    for time_ms in (1210, 1220):
        depth = {"control_ms": time_ms, "frame_id": time_ms, "map": np.full((24,32), 4.)}
        result = policy.step(detections=None, target_observation=None, depth=depth, odom=odom, config=config,
                             state=state, dt=.01)
        assert not any(result.values or ()) and look.correction_hold_until >= 1170 + MAP_AGE_MS


def test_delayed_speed_retains_source_geometry_and_dates_the_packet_from_receipt(monkeypatch):
    from test_navi_dwa_publish import direct_tracking_card
    card, packets, clock = direct_tracking_card(monkeypatch, body=False)
    before = card._observation_snapshot(with_capture_timing=True)
    objects, depth, odom, receipt = before
    gap = min(card._odom_max_age_ms, card._config.max_feedback_gap_ms)
    source = clock[0] - gap + 45
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    _robot_velocity(card, clock[0], source, .1)
    raw = plugin.NaviPlugin._observation_snapshot(card, with_capture_timing=True)[2]
    assert raw is not None and raw["received_ms"] == clock[0]
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: (objects, depth, raw, receipt))
    msg = card.next_command()
    assert msg["values"][0] > 0
    card._stage_command(msg, card._output_epoch)
    assert len(packets) == 1 and packets[0]["values"][0] > 0
    assert raw["speed_observation_ms"] == source
    assert packets[0]["obs_stamp_ms"] == raw["received_ms"]
    assert packets[0]["stamp_ms"] + packets[0]["ttl_ms"] <= raw["received_ms"] + gap


def test_repeated_driver_speed_cannot_retime_the_receipt_approximation(monkeypatch):
    from test_navi_timing import card_and_clock
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "received"}))
    vendor = {"sample_timestamps_ms": {"speed": 995}}
    a = _robot_velocity(card, 1005, 1000, .2, vendor=vendor)
    clock[0] = 1150
    b = _robot_velocity(card, 1150, 1150, .2, vendor=vendor)
    assert b["received_ms"] == a["received_ms"] == 1005
    assert b["velocity_history"] == a["velocity_history"]
    assert b["component_speed_ms"] == 995 and "stamp_ms" not in b


def test_newer_capture_pose_wins_a_racing_obstacle_reclassification(monkeypatch):
    from test_navi_timing import card_and_clock
    from plugins.navi import depth as depth_mod
    card, clock = card_and_clock(monkeypatch)
    config, _, _, _ = measured_case(body=True)
    card._config = config
    config.depth_intrinsics = config.scan_geometry.horizontal
    card._depth_vertical = config.scan_geometry.vertical
    card._depth_vendor["timestamp_semantics"] = "source_capture_mapped"
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    _robot_velocity(card, 1005, 1000, 0.)
    clock[0] = 1200
    _robot_velocity(card, 1200, 1200, 0.)
    original = depth_mod.classify_surface
    observed = []
    def late_knot(*args, **kwargs):
        result = original(*args, **kwargs)
        if not observed:
            observed.append(kwargs["pose"])
            _robot_velocity(card, 1200, 1100, 1.)
        return result
    monkeypatch.setattr(depth_mod, "classify_surface", late_knot)
    installed = []
    refresh = card._refresh_paired_surface
    def read_before_enrichment():
        view = card._observation_snapshot(with_capture_timing=True)[1]
        if view and view.get("surface_evidence"):
            installed.append(view["surface_evidence"].capture_transform)
        refresh()
    monkeypatch.setattr(card, "_refresh_paired_surface", read_before_enrichment)
    card._set_depth_map(np.ones((480,640)), source_stamp_ns=1150*10**6, received_ms=1200)
    depth = card._observation_snapshot(with_capture_timing=True)[1]
    # The raw source and receipt stay fixed even when classification must restart.
    assert depth["capture_ms"] == 1150 and depth["frame_id"] == 1200
    assert observed[0].x == 0. and depth["obstacle_capture_pose"].x == pytest.approx(.0875)
    expected = depth_mod.capture_transform_for(config.scan_geometry, depth["obstacle_capture_pose"], 1150*10**6)
    assert installed and np.allclose(installed[0], expected)
    assert np.allclose(depth["surface_evidence"].capture_transform, expected)


def test_undated_blind_cell_survives_a_revision_alongside_dated_rolling_view():
    from plugins.navi.active_scan import ActiveScan
    look = ActiveScan(keep_physical_views=True)
    memory = look.near_obstacles
    memory.frame = ("navi_relative", look.motion_frame)
    memory.cells.add((0, 20))
    grid = np.zeros(local_path.SHAPE, dtype=bool)
    look.views.append((1200, (0.,0.,0.), grid, grid))
    look.invalidate_registration()
    assert math.isinf(look.correction_hold_until)
    assert memory.cells == {(0, 20)}


def test_unmapped_speed_identity_replay_preserves_first_receipt(monkeypatch):
    from test_navi_timing import card_and_clock
    card, clock = card_and_clock(monkeypatch)
    _robot_velocity(card, 1005, 809000, .2)
    clock[0] = 1050
    latest = _robot_velocity(card, 1050, 809050, .1)
    clock[0] = 1100
    replay = _robot_velocity(card, 1100, 809000, .2)
    assert replay["received_ms"] == latest["received_ms"] == 1050
    assert replay["vx"] == .1 and "stamp_ms" not in replay and "velocity_timeline" not in replay


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_direct_wire_checks_final_receipt_deadline_after_serialization(monkeypatch, offset):
    from test_navi_dwa_publish import direct_tracking_card
    card, packets, clock = direct_tracking_card(monkeypatch, body=False)
    objects, depth, _, receipt = card._observation_snapshot(with_capture_timing=True)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    gap = min(card._odom_max_age_ms, card._config.max_feedback_gap_ms)
    _robot_velocity(card, 1000, 1045 - gap, .1)
    speed = plugin.NaviPlugin._observation_snapshot(card, with_capture_timing=True)[2]
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: (objects, depth, speed, receipt))
    msg = card.next_command()
    assert msg["values"][0] > 0
    end = msg["stamp_ms"] + msg["ttl_ms"]
    dumps = json.dumps

    def advance_clock(payload, **kwargs):
        encoded = dumps(payload, **kwargs)
        if payload.get("schema") == "motus.control/1" and any(payload["values"]):
            assert payload["stamp_ms"] + payload["ttl_ms"] == end
            clock[0] = end + offset
        return encoded

    monkeypatch.setattr(json, "dumps", advance_clock)
    card._stage_command(msg, card._output_epoch)
    assert any(any(p["values"]) for p in packets) == (offset < 0)


def test_reader_cannot_use_previous_floor_during_historical_reclassification(monkeypatch):
    from test_navi_timing import card_and_clock, depth_input, scene
    from plugins.navi import depth as depth_mod
    card, clock = card_and_clock(monkeypatch)
    config = measured_case(body=True)[0]
    card._config = config
    config.depth_intrinsics = config.scan_geometry.horizontal
    card._depth_vertical = config.scan_geometry.vertical
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    _robot_velocity(card, 1005, 1000, 0.)
    clock[0] = 1200
    _robot_velocity(card, 1200, 1200, 0.)
    depth_input(card, 1150 * 10**6, 1200)
    before = scene(card)
    classify = depth_mod.classify_surface
    during = []

    def read_while_classifying(*args, **kwargs):
        during.append(scene(card))
        return classify(*args, **kwargs)

    monkeypatch.setattr(depth_mod, "classify_surface", read_while_classifying)
    _robot_velocity(card, 1200, 1100, 1.)
    assert during and all(view is None or (view.get("capture_invalid") and not any(
        key in view for key in ("surface_evidence", "grid_projection", "ground"))) for view in during)
    after = scene(card)
    assert after["surface_evidence"] is not before["surface_evidence"]
    assert after["obstacle_capture_pose"].x == pytest.approx(.0875)
    assert after["frame_id"] == 1200


def test_appended_absolute_fix_revises_consumed_registration(monkeypatch):
    from test_navi_timing import card_and_clock, depth_input, scene
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))

    def fix(stamp, x):
        payload = dict(schema="motus.odom/1", frame="body", stamp_ms=stamp,
                       twist=[0., 0., None, None, None, 0.],
                       pose=dict(stamp_ms=stamp, frame_id="odom", child_frame_id="base_link",
                                 position=[x, 0., 0.], quaternion=[0., 0., 0., 1.]),
                       vendor=dict(motus_slam=dict(status="tracking", segment_id="run")))
        card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))

    fix(1000, 0.)
    clock[0] = 1200
    _robot_velocity(card, 1200, 1200, 0.)
    depth_input(card, 1150 * 10**6, 1200)
    before = scene(card)
    assert before["obstacle_capture_pose"].x == 0.
    fix(1200, .2)
    after = scene(card)
    assert after["obstacle_capture_pose"].x == pytest.approx(.15)
    assert after.get("motion_revision", 0) > before.get("motion_revision", 0)
    assert after["frame_id"] == before["frame_id"] == 1200
    fix(1200, .2)
    assert scene(card)["motion_revision"] == after["motion_revision"]


@pytest.mark.parametrize("ns", [1150 * 10**6, 987654321000000])
def test_matched_mount_cannot_time_an_unmapped_surface(monkeypatch, ns):
    from test_navi_timing import card_and_clock, depth_input, scene
    card, clock = card_and_clock(monkeypatch, mapped=False)
    config = measured_case(body=True)[0]
    card._config = config
    geometry = config.scan_geometry
    config.depth_intrinsics, card._depth_vertical = geometry.horizontal, geometry.vertical
    card._binding["body_mount"] = "/mount"
    mount = geometry.base_from_optical.copy()
    mount[0, 3] += .125
    card._mounts[ns] = mount, True
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    _robot_velocity(card, 1005, 1000, 1.)
    clock[0] = 1200
    _robot_velocity(card, 1200, 1200, 1.)
    depth_input(card, ns, 3100)
    measured = scene(card)
    assert measured["mount_accuracy_validated"] and measured["receipt_timed"]
    assert np.array_equal(measured["body_from_optical"], mount)
    assert measured["surface_evidence"].calibration[-1][0] == mount.tobytes()
    assert measured["surface_evidence"].capture_transform is None


@pytest.mark.parametrize("separate_speed", [False, True], ids=["mixed-packet", "delayed-speed"])
def test_velocity_covering_first_absolute_fix_revokes_earlier_registration(monkeypatch, separate_speed):
    from test_navi_timing import card_and_clock, depth_input, detector_input
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    _robot_velocity(card, 1005, 1000, 0.)
    clock[0] = 1100
    _robot_velocity(card, 1100, 1100, 0.)
    ns = 1050 * 10**6
    depth_input(card, ns, 2100)
    detector_input(card, ns)
    before = card._observation_snapshot(with_capture_timing=True)
    pose = before[1]["obstacle_capture_pose"]
    assert pose.frame[0] == "navi_relative" and pose.x == 0.
    old_pair = before[1]["target_observation"]
    checked_motion = plugin._motion_inputs(*before[:3])[0][-1]
    clock[0] = 1200
    vendor = dict(motus_slam=dict(status="tracking", segment_id="run"))
    if separate_speed:
        vendor["sample_timestamps_ms"] = {"speed": 1100}
    packet = dict(schema="motus.odom/1", frame="body", stamp_ms=1200,
                  twist=[0., 0., None, None, None, 0.], vendor=vendor,
                  pose=dict(stamp_ms=1200, frame_id="odom", child_frame_id="base_link",
                            position=[.2, 0., 0.], quaternion=[0., 0., 0., 1.]))
    card._on_string("odom", SimpleNamespace(data=json.dumps(packet)))
    if separate_speed:
        assert card._observation_snapshot(with_capture_timing=True)[1]["obstacle_capture_pose"] == pose
        _robot_velocity(card, 1200, 1200, 0.)
    after = card._observation_snapshot(with_capture_timing=True)
    depth = after[1]
    assert depth["obstacle_capture_pose"].frame[0] == "odom"
    assert depth["obstacle_capture_pose"].x == pytest.approx(.2)
    assert (depth["source_stamp_ns"], depth["capture_ms"], depth["frame_id"]) == (ns, 1050, 1100)
    assert after[3] == before[3] == 1100
    assert old_pair.revision in depth["superseded_target_revisions"]
    assert plugin._motion_inputs(*after[:3])[0][-1] > checked_motion
    assert depth["target_observation"].capture_ms == old_pair.capture_ms == 1050
    revision = card._motion_revision
    _robot_velocity(card, 1200, 1200, 0.)
    assert card._motion_revision == revision


@pytest.mark.parametrize("hz", [10, 20, 50, 100])
@pytest.mark.parametrize("absolute", [False, True])
def test_chronological_speed_preserves_registered_capture_through_history_rollover(monkeypatch, hz, absolute):
    from test_navi_timing import card_and_clock, depth_input, detector_input, scene

    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=hz, timing={"stamp_source": "robot"}))
    packet = dict(schema="motus.odom/1", frame="body", twist=[.1, 0., None, None, None, 0.])
    for stamp in range(1000, 4301, 1000 // hz):
        clock[0] = stamp
        payload = dict(packet, stamp_ms=stamp)
        if absolute and stamp == 1000:
            payload["pose"] = dict(stamp_ms=stamp, frame_id="map", child_frame_id="base_link",
                                   position=[.5, 0., 0.], quaternion=[0., 0., 0., 1.])
        card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))
        if stamp == 1000:
            depth_input(card, stamp * 10**6, 2100)
            detector_input(card, stamp * 10**6)
            first = scene(card)["target_observation"]
        if stamp <= 1500:
            assert card._capture_pose_at(1000 * 10**6) == first.depth["obstacle_capture_pose"]
        assert card._motion_revision == 0
    pose = card._capture_pose_at(4300 * 10**6)
    assert pose.frame == first.depth["obstacle_capture_pose"].frame
    assert pose.x == pytest.approx((.5 if absolute else 0.) + .33)


def test_registration_history_accepts_fractional_observation_age():
    card = plugin.NaviPlugin({"max_obs_age_ms": 500.5}, executor=None)
    assert card._config.depth_age_limit_ms == 500.5
    assert card._obstacle_poses.maxlen >= plugin.MAP_AGE_MS + 502


def test_late_conflicting_rate_retires_a_live_capture_after_32_newer_knots(monkeypatch):
    from test_navi_timing import card_and_clock, depth_input, detector_input, scene

    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=100, timing={"stamp_source": "robot"}))
    for stamp in range(1000, 1451, 10):
        clock[0] = stamp
        _robot_velocity(card, stamp, stamp, .1)
        if stamp == 1050:
            depth_input(card, stamp * 10**6, 2100)
            detector_input(card, stamp * 10**6)
            original = scene(card)["target_observation"]
    assert card._motion_revision == 0
    _robot_velocity(card, 1450, 1050, .5)
    assert card._motion_revision > 0
    assert original.revision in card._superseded_pair_revisions
    assert card._capture_pose_at(1050 * 10**6) is None


def test_completing_the_current_exposure_preserves_earlier_absolute_registrations(monkeypatch):
    from test_navi_timing import card_and_clock, depth_input, scene

    card, clock = card_and_clock(monkeypatch)
    def pose(stamp, x):
        clock[0] = stamp + 5
        payload = dict(schema="motus.odom/1", frame="body", stamp_ms=stamp,
                       twist=[.1, 0., None, None, None, 0.], pose=dict(
                           stamp_ms=stamp, frame_id="odom", child_frame_id="base_link",
                           position=[x, 0., 0.], quaternion=[0., 0., 0., 1.]))
        card._on_string("odom", SimpleNamespace(data=json.dumps(payload)))

    pose(1000, 0.)
    depth_input(card, 1000 * 10**6, 2200)
    previous = scene(card)["obstacle_capture_pose"]
    pose(1100, .01)
    ns = 1100 * 10**6 + 128
    depth_input(card, ns, 2100)
    before = scene(card)
    assert before.get("obstacle_capture_pose") is None
    revision = card._motion_revision
    pose(1150, .015)
    after = scene(card)
    assert after["obstacle_capture_pose"].stamp_ns == ns
    assert card._capture_pose_at(1000 * 10**6) == previous
    assert plugin._motion_inputs(None, before, None) != plugin._motion_inputs(None, after, None)
    assert card._motion_revision == revision
