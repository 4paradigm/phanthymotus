from collections import deque

import pytest

from plugins.navi import depth, odom, timing


def wire(*dependencies, now=1850, tick=550, ends=()):
    return timing.legacy_wire_window(dependencies, now_ms=now, now_tick_ms=tick,
                                     driver_age_ms=500, admission_end_ms=3000,
                                     admission_end_tick_ms=1700, ttl_cap_ms=150, fixed_ends=ends)


def test_wire_uses_original_receipt_and_old_driver_limits():
    dep = timing.ReceiptDependency(("depth", 1000), 1800, 500, 600)
    window = wire(dep)
    assert window == timing.WireWindow(1800, 1850, 150, 2000, 700)
    assert wire(dep, now=2290, tick=990).ttl_ms == 10
    assert wire(dep, now=2300, tick=1000) is None


def test_wire_intersects_both_clocks_and_every_input_without_refreshing_duplicates():
    depth_receipt = timing.ReceiptDependency("depth", 1800, 500, 600)
    target = timing.ReceiptDependency("target", 1750, 440, 300)
    duplicate = timing.ReceiptDependency("depth", 1840, 540, 600)
    assert wire(depth_receipt, duplicate).obs_stamp_ms == 1800
    assert wire(depth_receipt, target, ends=[(1990, 565)]).ttl_ms == 15
    assert wire(depth_receipt, target, now=1790) is None
    assert wire(depth_receipt, target, tick=490) is None
    assert wire(depth_receipt, now=1870, tick=992).ttl_ms == 8
    assert wire() is None


def test_source_receipt_and_reference_have_separate_clocks():
    frame = dict(capture_ms=1000, frame_id=1800)
    assert depth.observation_ms(frame, 1900) == 1800
    assert depth.geometry_ms(frame) == depth.state_ms(frame) == 1000
    assert depth.state_deadline_ms(frame, 500) == 2300
    estimate = timing.CompensatedObservation(1000, 1810, 2200, (), 1, None, None)
    assert depth.state_ms(dict(frame, compensation=estimate)) == 1810
    assert depth.observation_ms(dict(frame, compensation=estimate)) == 1800


def test_historical_turns_and_unknown_intervals_contribute_to_bounds():
    history = timing.PublishedCommandHistory()
    history.record(1000, (.2, 0., 1.), 1600)
    history.record(1500, (0., 0., 0.), 1700)
    capture = history.snapshot()
    history.record(1750, (0., 0., .2), 1900)
    displacement = capture.bounds(1000, 1800, max_linear=.5, max_angular=2)
    assert displacement.distance_m == pytest.approx(.17)
    assert displacement.turn_rad == pytest.approx(.8)
    assert displacement.unknown_ms == 100


@pytest.mark.parametrize("hz", [60, 100])
def test_high_rate_rows_cover_delayed_capture(hz):
    rows = deque((round(i * 1000 / hz), None, (.2, 0., 0.)) for i in range(3 * hz))
    end = rows[-1][0]
    odom.trim_velocity_history(rows, end - 2500)
    assert rows[0][0] <= end - 2500 < rows[1][0]
    assert any(0 <= end - 800 - row[0] <= 1000 / hz for row in rows)


def test_geometry_registers_800ms_of_measured_travel_instead_of_receipt():
    from types import SimpleNamespace
    from plugins.navi import policy

    capture = odom.PlanarPose(1000, ("map",), 0., 0., 0.)
    current = odom.PlanarPose(1800, ("map",), .16, 0., 0.)
    frame = dict(frame_id=1800, capture_ms=1000, obstacle_capture_pose=capture)
    source, pose = policy.dwa_depth_origin(frame, depth.observation_ms(frame))
    view = policy.dwa_registration(pose, current, source, 1800, SimpleNamespace(camera_approx=False),
                                   ((.2, 0., 0.),))
    assert view.points((1., 0.)) == pytest.approx((.84, 0.))
    assert view.shift_error == 0.


def test_command_only_scene_uses_receipt_unless_an_earlier_origin_is_retained():
    from types import SimpleNamespace
    from plugins.navi import policy

    history = timing.PublishedCommandHistory()
    history.record(1000, (.2, 0., .8), 1400)
    history.record(1400, (0., 0., 0.), 1850)
    frame = dict(frame_id=1800, capture_ms=1000, published_commands=history.snapshot())
    view = policy.command_history_view(frame, policy.Config(), SimpleNamespace(camera_approx=False), 1800)
    assert (view.forward, view.right, view.yaw) == (0., 0., 0.)
    # A capture stamp by itself does not register the earlier robot pose.
    assert view.shift_error == view.turn_error == 0.
    view = policy.command_history_view(frame, policy.Config(), SimpleNamespace(camera_approx=False),
                                       1800, source_ms=1000)
    assert view.shift_error >= .08
    assert view.turn_error >= .32


@pytest.mark.parametrize("wide", [True, False], ids=["wide-camera", "normal-camera"])
@pytest.mark.parametrize("blocked", [False, True], ids=["clear", "near-obstacle"])
def test_fresh_receipt_keeps_direct_motion_and_checks_actual_obstacles(monkeypatch, wide, blocked):
    from plugins.navi import policy
    from test_navi_compensated_motion import delayed_card, tick

    card, _, clock, floor = delayed_card(monkeypatch, wide=wide)
    for stamp in range(900, 1800, 100):
        tick(card, clock, floor, stamp)
    tick(card, clock, floor, 1800, 1000, plan=False, blocker=.25 if blocked else None)
    objects, scene, feedback, received = card._observation_snapshot(with_capture_timing=True)
    decision = policy.step(detections=objects, depth=scene, target_observation=scene["target_observation"],
                           odom=feedback, config=card._config, state=card._state, dt=.1,
                           dwa_admission_ms=150, objects_ms=received)
    values = [.2, 0., 0., 0., 0., 0.]
    selected = policy.select_direct_command(scene, feedback, card._config, card._state, decision, values,
                                            (0., 0., 0.), admission_ms=150, shape=lambda v: v)
    assert bool(selected) is not blocked
    if not blocked:
        assert 0 < selected[0] <= values[0]


def test_duplicate_acquisition_cannot_apply_a_shorter_budget_to_a_later_receipt():
    earlier = timing.ReceiptDependency(("depth", 1000), 1750, 450, 500)
    replay = timing.ReceiptDependency(("depth", 1000), 1830, 530, 120)
    assert wire(earlier, replay).ttl_ms == 20


def test_command_history_eviction_cannot_erase_an_overlapping_braking_turn():
    history = timing.PublishedCommandHistory(max_commands=1)
    history.record(1000, (0., 0., 1.), 1050)
    history.record(1100, (0., 0., 0.), 2000)
    envelope = history.snapshot().bounds(1200, 1300, max_linear=.3, max_angular=1.5, braking=(.5, 1.))
    assert envelope.unknown_ms == 100
    assert envelope.turn_rad == pytest.approx(.15)


@pytest.mark.parametrize("wide", [True, False], ids=["wide-camera", "normal-camera"])
@pytest.mark.parametrize("blocked", [False, True], ids=["clear", "near-obstacle"])
def test_no_odom_keeps_receipt_motion_without_bypassing_actual_obstacles(monkeypatch, wide, blocked):
    from dataclasses import replace
    from plugins.navi import policy
    from test_navi_compensated_motion import delayed_card, tick

    card, _, clock, floor = delayed_card(monkeypatch, wide=wide, center_mount=True)
    for stamp in range(900, 1800, 100):
        tick(card, clock, floor, stamp)
    tick(card, clock, floor, 1800, 1000, plan=False, blocker=.25 if blocked else None)
    _, scene, _, _ = card._observation_snapshot(with_capture_timing=True)
    scene = {k: v for k, v in scene.items() if k not in ("compensation", "obstacle_capture_pose", "target_observation")}
    history = timing.PublishedCommandHistory()
    history.record(1000, (0., 0., 0.), 1850)
    scene["published_commands"] = history.snapshot()
    geometry = replace(card._config.local_geometry, front=.45, rear=.02)
    config = replace(card._config, scan_geometry=geometry, local_geometry=geometry, odom_expected=False)
    state = policy.State(target="chair", motion_source="command")
    values = [.15, 0., 0., 0., 0., 0.]
    decision = policy.Decision(values, policy.APPROACHING, "direct", distance_m=7., bearing=0.)
    selected = policy.select_direct_command(scene, None, config, state, decision, values, (0., 0., 0.),
                                            admission_ms=150, shape=lambda v: v)
    assert bool(selected) is not blocked


def test_delayed_direct_plan_selects_slower_command_that_can_stop_before_blocker(monkeypatch):
    from dataclasses import replace
    from plugins.navi import policy
    from test_navi_compensated_motion import delayed_card, tick

    card, _, clock, floor = delayed_card(monkeypatch, center_mount=True)
    for stamp in range(900, 1800, 100):
        tick(card, clock, floor, stamp, speed=0.)
    tick(card, clock, floor, 1800, 1000, speed=0., plan=False, blocker=.55)
    _, scene, feedback, _ = card._observation_snapshot(with_capture_timing=True)
    scene.pop("target_observation", None)
    geometry = replace(card._config.local_geometry, front=.4, rear=.02)
    config = replace(card._config, scan_geometry=geometry, local_geometry=geometry)
    state = policy.State(target="chair", motion_source="measured")
    values = [.5, 0., 0., 0., 0., 0.]
    decision = policy.Decision(values, policy.APPROACHING, "direct", distance_m=6.)
    selected = policy.select_direct_command(scene, feedback, config, state, decision, values, (0., 0., 0.),
                                            admission_ms=150, shape=lambda v: v)
    assert selected is not None and 0 < selected[0] < values[0]


def test_earlier_detector_receipt_does_not_replace_the_pixel_receipt_origin():
    from types import SimpleNamespace
    from plugins.navi import policy

    key = (1, "jpeg", "/front")
    pair = SimpleNamespace(depth={"source_stamp_ns": 4321}, source_key=key,
                           detections={"source_stamp_ns": 4321}, detector_receipt_ms=1100)
    scene = dict(frame_id=1800, source_stamp_ns=4321, source_key=key, target_observation=pair)
    assert depth.geometry_ms(scene) == depth.observation_ms(scene) == 1800
    assert depth.image_time_bound_ms(scene) == 1100
    view = policy.command_history_view(scene, policy.Config(), SimpleNamespace(camera_approx=False), 1800)
    assert view.forward == view.yaw == 0.
    assert view.shift_error == view.turn_error == 0.
    # The source identity can retain an earlier bound explicitly; it does not
    # make optional detector timestamps a prerequisite for legacy motion.
    view = policy.command_history_view(scene, policy.Config(), SimpleNamespace(camera_approx=False),
                                       1800, source_ms=depth.image_time_bound_ms(scene))
    assert view.shift_error > 0. and view.turn_error > 0.
    assert depth.image_time_bound_ms(dict(scene, source_stamp_ns=4322)) == 1800
    assert depth.image_time_bound_ms(dict(scene, source_key=(2, "jpeg", "/front"))) == 1800


def test_range_standoff_registers_driver_entrance_without_relabeling_it_as_capture():
    from types import SimpleNamespace
    from plugins.navi import policy
    from plugins.navi.track import MeasuredPoint
    from test_navi_motion import GEOMETRY

    entrance = odom.PlanarPose(1000, ("body",), 0., 0., 0.)
    current = odom.PlanarPose(1800, ("body",), .16, 0., 0.)
    point = MeasuredPoint((3., 0.), None, None, None, received_ms=1800,
                          driver_entrance_ms=1000, driver_entrance_pose=entrance)
    track = SimpleNamespace(measured_point=point, front_required=False)
    def register(stamp, pose, *, receipt_only=False):
        assert stamp == 1000 and pose is entrance and not receipt_only
        return policy.dwa_registration(pose, current, stamp, 1800, GEOMETRY, ((.2, 0., 0.),))
    target, uncertainty = policy.dwa_measured_target(track, GEOMETRY, 1800, 500, register, track_ms=1800)
    unshifted = policy.local_path.horizontal_target_in_grid(GEOMETRY, 3., 0.)
    assert target[0] == pytest.approx(unshifted[0] - .16)
    assert uncertainty == 0. and point.capture_ms is None and point.observation_ms == 1800


@pytest.mark.parametrize("admission_ms", [150, 600], ids=["within-receipt-window", "beyond-receipt-window"])
def test_unrelated_pair_does_not_redate_an_active_direct_target(monkeypatch, admission_ms):
    from dataclasses import replace
    from plugins.navi import policy
    from test_navi_compensated_motion import delayed_card, tick

    card, _, clock, floor = delayed_card(monkeypatch, center_mount=True)
    for stamp in range(900, 2100, 100):
        tick(card, clock, floor, stamp, stamp - 800 if stamp >= 1800 else None)
    objects, scene, feedback, receipt = card._observation_snapshot(with_capture_timing=True)
    old_pair = scene["target_observation"]
    track = card._state.tracker.track
    assert track.measured_point.revision is old_pair.revision
    assert track.measured_point.geometry_ms == 1200
    fix = track.measured_point
    assert fix.observation_ms == 2000
    unrelated = replace(old_pair, depth=dict(old_pair.depth, capture_ms=2000))
    scene = dict(scene, target_observation=unrelated)
    ages = []
    check = policy.dwa_moving_target_clear
    def record(trace, point, age, config):
        ages.append(age)
        return check(trace, point, age, config)
    monkeypatch.setattr(policy, "dwa_moving_target_clear", record)
    selected = policy.select_direct_command(
        scene, feedback, card._config, card._state, card._last_decision, [.15, 0., 0., 0., 0., 0.],
        (0., 0., 0.), admission_ms=admission_ms, shape=lambda v: v)
    assert selected
    assert ages == ([pytest.approx(.8)] if admission_ms == 600 else [])
    assert track.measured_point is fix and fix.geometry_ms == 1200 and fix.observation_ms == 2000



@pytest.mark.parametrize("case", ["measured", "gap", "conflicting", "replayed"])
def test_receipt_geometry_bounds_only_continuous_measured_segments(case):
    from types import SimpleNamespace
    from plugins.navi import policy

    config = policy.Config(gap_speed_bounds=(1., 0., 1.))
    rows = [(stamp, stamp, (.1, 0., 0.)) for stamp in range(1000, 1401, 50)]
    if case == "gap":
        rows = [rows[0], rows[-1]]
    elif case == "conflicting":
        rows[4] = 1200, 1200, None
    elif case == "replayed":
        rows = [(receipt, 1000, twist) for receipt, _, twist in rows]
    bound = policy.receipt_motion_view(1000, 1400, {"velocity_history": rows}, config,
                                       SimpleNamespace(camera_approx=False))
    assert bound.forward == bound.right == bound.yaw == 0.
    if case == "measured":
        assert .04 <= bound.shift_error < .10 and 0. < bound.turn_error < .1
    elif case == "conflicting":
        assert bound.shift_error >= .13 and bound.turn_error >= .1
    else:
        assert bound.shift_error == bound.turn_error == pytest.approx(.4)


@pytest.mark.parametrize("with_gap", [False, True])
def test_driver_receipt_before_first_pose_uses_measured_motion_interval(with_gap):
    from types import SimpleNamespace
    from plugins.navi import policy

    config = policy.Config(gap_speed_bounds=(1., 0., 1.))
    rows = [(stamp, stamp, (.1, 0., 0.)) for stamp in range(1000, 1501, 50)]
    if with_gap:
        rows = [rows[0], *rows[-2:]]
    current = odom.PlanarPose(1500, ("navi_relative", 1), 0., 0., 0.)
    bound = policy.motion_registration(current, current, 1000, 1500, SimpleNamespace(camera_approx=False),
        ((.1, 0., 0.), (0., 0., 0.), config.gap_speed_bounds), {"velocity_history": rows}, config,
        {"obstacle_driver_ms": 1000, "frame_id": 1400})
    assert bound.forward == bound.right == bound.yaw == 0.
    if with_gap:
        assert bound.shift_error >= .45 and bound.turn_error >= .45
    else:
        assert .05 <= bound.shift_error < .1 and 0. < bound.turn_error < .1


@pytest.mark.parametrize("now,remaining", [(1250, 50), (1300, None)])
def test_received_speed_transport_delay_consumes_its_motion_lease(monkeypatch, now, remaining):
    from plugins.navi import plugin

    card = plugin.NaviPlugin({}, executor=None)
    card._descriptor = {"rate": {"max_obs_age_ms": 500}}
    card._ttl_ms = 400
    monkeypatch.setattr(plugin.time, "time", lambda: now / 1000)
    monkeypatch.setattr(plugin.time, "monotonic", lambda: (now + 1000) / 1000)
    message = card._command_message([.1, 0., 0., 0., 0., 0.], now / 1000, 1006)
    feedback = dict(received_speed_ms=1000, received_ms=1006, received_tick_ms=2006, source_sample_id=1000)
    window = card._plan_window(message, (None, None, feedback, 0))
    assert (window.ttl_ms if window else None) == remaining
    if window:
        assert window.obs_stamp_ms == 1006


def test_command_only_blind_cell_survives_turn_and_brake_until_observed_clear():
    import numpy as np
    from plugins.navi import local_path, policy

    empty = np.zeros(local_path.SHAPE, dtype=bool)
    hits = empty.copy()
    r, c = local_path.START
    hits[r+12, c-6] = True  # 0.60 m forward, 0.30 m left.
    hits[r+35, c+6] = True
    geometry = local_path.Geometry(None, None, np.eye(4), .3, .3, None)
    config = policy.Config(local_geometry=geometry, half_width_m=.3, odom_expected=False)
    history = timing.PublishedCommandHistory()
    history.record(1000, (.20, 0., .65), 1800)
    logged = history.snapshot()
    grid = local_path.DepthGrid(empty, hits, empty, hits)
    cells = policy.command_near_cells((None, None), grid, geometry, config, 1000, logged)
    assert cells[0] == pytest.approx((1000, .6, -.3)) and cells[1] is None
    unknown = local_path.DepthGrid(empty, empty, empty)
    assert policy.command_near_cells(cells, unknown, geometry, config, 1600, logged) == cells
    layers = policy.dwa_front_flank_guard(dict(command_near_cells=cells, published_commands=logged), config, geometry, 1600)
    assert layers[0].centers[0] == pytest.approx((.6, -.3))
    assert layers[0].alignment_error > .12
    for evidence, accepted in (((), True), (layers, False)):
        trace, _, check = policy.direct_stopping_sweep(config, geometry, (.12, 0., .3), (.12, 0., .3),
                                                        (.12, 0., .3), .05, occupied=evidence, remembered=())
        assert trace.stopped and check.accepted is accepted
    clear = np.ones_like(empty)
    clear[r+12, c-6] = False  # A single unobserved part of the old cell keeps it.
    assert policy.command_near_cells(cells, local_path.DepthGrid(clear, empty, clear), geometry,
                                     config, 1600, logged) == cells
    clear[:] = True
    assert policy.command_near_cells(cells, local_path.DepthGrid(clear, empty, clear), geometry,
                                     config, 1600, logged) == (None, None)


@pytest.mark.parametrize("limiting_input", ["detector", "depth", "speed", "unregistered"])
def test_visual_probe_uses_current_evidence_after_its_old_metric_fix_expires(monkeypatch, limiting_input):
    from navi_acquisition import acquired_scene, paired_step
    from test_navi_dwa_publish import observation_card

    registered = limiting_input != "unregistered"
    card, packets, clock, snapshot = observation_card(monkeypatch, body=registered)
    state, config = card._state, card._config
    _, scene, feedback, _ = snapshot[0]
    state.goal_anchor = None
    config.depth_intrinsics = config.local_geometry.horizontal
    config.max_depth_age_ms = config.max_obs_age_ms = 180
    person = dict(name="person", confidence=.95, position=[0., -.6], bbox_norm=[.45, .10, .55, .30])
    crop = scene["map"][48:145, 287:354]
    crop[:] = 3.
    for stamp in (600, 700, 800):
        paired_step(state.tracker.step, detections=dict(timestamp=stamp / 1000, objects=[person]),
                    depth=dict(scene, frame_id=stamp, capture_ms=stamp, control_ms=stamp, source_stamp_ns=stamp),
                    target=state.target, config=config, ego=(0., 0., 0.), ego_measured=True, dt=.1)
    fix = state.tracker.track.measured_point
    assert fix.state_deadline_ms == 980 < clock[0]

    # The detector still sees the same box. Its current crop has no range.
    crop[:] = 0.
    if registered:
        scene = dict(scene, body_mount_required=True, body_from_optical=config.scan_geometry.base_from_optical)
    stamp = 900 if limiting_input == "detector" else 1000
    depth_stamp = 900 if limiting_input == "depth" else 1000
    scene = dict(scene, frame_id=depth_stamp, capture_ms=depth_stamp, source_stamp_ns=depth_stamp)
    if limiting_input == "speed":
        feedback = dict(feedback, received_speed_ms=830)
    snapshot[0] = acquired_scene(dict(timestamp=stamp / 1000, objects=[person]), scene, feedback, stamp)
    message = card.next_command()
    assert bool(state.use_body_mount) is registered
    if not registered:
        assert message is None and not packets
        assert state.dwa_trace["veto_reason"] == "publish_expired"
        return
    assert message is not None and message["values"][0] > 0., card._last_decision.reason
    guard = card._last_decision.dwa_acceptance.motion_guard
    assert guard.probe_region and guard.measured_target is None and guard.trace.stopped
    assert state.tracker.track.measured_point is fix
    card._publish_command(message)
    assert packets and packets[-1]["values"][0] > 0.
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] == 1080
