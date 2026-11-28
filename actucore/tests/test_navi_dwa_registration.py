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
def test_first_send_registers_new_pose_and_rechecks_current_obstacle(monkeypatch, timer, blocked):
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
    if blocked:
        assert packets[0]['values'] == [0.] * 6
    else:
        assert packets[0]['values'] == message['values']
        assert packets[0]['stamp_ms'] + packets[0]['ttl_ms'] <= original_deadline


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
    scan.near_obstacles.frame = ("navi_relative", old_frame)
    scan.near_obstacles.cells.add((0, 20))
    assert step(1375).values == [0.] * 6
    assert scan.motion_frame is not old_frame
    assert scan.near_obstacles.frame == ("navi_relative", scan.motion_frame)
    assert {(0, 20), (4, 20), (-4, 20)} <= scan.near_obstacles.cells
    assert scan.near_obstacles.free_cells is None
    for stamp in range(1475, 3576, 100):
        assert step(stamp).values == [0.] * 6
    assert scan.near_obstacles.last_source == 3575
    # Even after the old rolling views expire, a delayed pre-gap image
    # cannot clear the carried side face or reopen the previous command.
    assert step(3675, capture=1360).values == [0.] * 6
    assert step(3775).values == [0.] * 6
    assert step(3875).dwa_acceptance
    assert (0, 20) in scan.near_obstacles.cells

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
