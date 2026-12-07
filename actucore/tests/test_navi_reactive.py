"""Behavioral safety and regression tests for the unified reactive controller
(ego-frame blind-zone memory + instantaneous swept-footprint gap scoring).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from plugins.navi import depth as depth_mod, policy, reactive


def _cmd(obstacles, target_yaw, target_room, state, **overrides):
    params = dict(
        front=0.,
        rear=.46,
        half_width=.25,
        margin=.025,
        speed=.30,
        yaw_limit=.80,
        braking=.45,
        hold=.35,
        forward_floor=.05,
        yaw_floor=.15,
        standstill_floor=.25,
        yaw_gain=1.2,
        measured=(0., 0., 0.),
        forward_stop=.60,
        target_observed=True,
    )
    params.update(overrides)
    return reactive.command(obstacles, target_yaw, target_room, state, **params)


def test_blind_zone_memory_retains_close_obstacles_and_ray_clears_when_open():
    state = reactive.Avoidance()
    obs_near = np.array([[0.55, 0.0], [0.55, 0.05], [0.55, -0.05]])
    reactive.update_blind_zone(
        obs_near, state, rear=.46, half_width=.25, stop_line=.60,
        half_fov_rad=.58,
    )
    assert len(state.near_points) >= 1
    assert state.near_front is not None and state.near_front[0] <= .60

    # When live depth opens up to 3.0 m along the same camera rays, memory clears immediately
    xs = np.linspace(-1.5, 1.5, 31)
    obs_far = np.column_stack((np.full_like(xs, 3.0), xs))
    reactive.update_blind_zone(
        obs_far, state, rear=.46, half_width=.25, stop_line=.60,
        half_fov_rad=.58,
    )
    assert len(state.near_points) == 0
    assert state.near_front is None


def test_blind_zone_purges_confirmed_goal_person_points():
    state = reactive.Avoidance()
    obs = np.array([[0.70, 0.0], [0.70, 0.05]])
    reactive.update_blind_zone(obs, state, rear=.46, half_width=.25, stop_line=.60, half_fov_rad=.58)
    assert len(state.near_points) >= 1

    # Confirming those points belong to the target person purges them immediately
    reactive.update_blind_zone(
        np.empty((0, 2)), state, rear=.46, half_width=.25, stop_line=.60,
        half_fov_rad=.58, goal_points=obs,
    )
    assert len(state.near_points) == 0


def test_gap_scorer_refuses_to_turn_into_outer_wall_when_bypassing_box():
    state = reactive.Avoidance()
    box = np.column_stack((np.full(9, 0.70), np.linspace(-0.15, 0.25, 9)))
    left_wall = np.column_stack((np.linspace(0.0, 2.0, 21), np.full(21, -0.35)))
    obs = np.vstack((box, left_wall))
    reactive.update_blind_zone(obs, state, rear=.46, half_width=.25, stop_line=.60, half_fov_rad=.58)

    _, wz = _cmd(obs, 0.0, 3.0, state, side_coverage=(0.05, 1.0))
    assert wz < 0.0


def test_gap_scorer_centers_in_corridor():
    state = reactive.Avoidance()
    left_wall = np.column_stack((np.linspace(0.4, 2.0, 17), np.full(17, -0.32)))
    right_wall = np.column_stack((np.linspace(0.4, 2.0, 17), np.full(17, 0.65)))
    obs = np.vstack((left_wall, right_wall))

    vx, wz = _cmd(obs, 0.0, 3.0, state)
    assert vx > 0.0
    assert wz < 0.0


@pytest.mark.parametrize(("door_width", "should_advance"), [(0.85, True), (0.50, False)])
def test_doorway_passage_advances_when_wide_and_stops_when_too_narrow(door_width, should_advance):
    state = reactive.Avoidance()
    half_gap = door_width / 2.0
    left_jamb = np.column_stack((np.full(10, 0.80), np.linspace(-1.5, -half_gap, 10)))
    right_jamb = np.column_stack((np.full(10, 0.80), np.linspace(half_gap, 1.5, 10)))
    obs = np.vstack((left_jamb, right_jamb))

    vx, _ = _cmd(obs, 0.0, 3.0, state, half_width=.25, margin=.025, forward_stop=.60)
    if should_advance:
        assert vx > 0.0
    else:
        assert vx == 0.0


def test_turning_clear_respects_remembered_blind_zone_flank():
    state = reactive.Avoidance()
    flank = np.array([[0.05, 0.30], [-0.10, 0.30]])
    reactive.update_blind_zone(flank, state, rear=.46, half_width=.25, stop_line=.60, half_fov_rad=.58)

    far = np.column_stack((np.full(21, 3.0), np.linspace(-1.5, 1.5, 21)))
    _cmd(far, 0.0, 3.0, state, turn_obstacles=far)
    assert state.turn_clear is False


def test_does_not_turn_back_early_while_bypassed_box_flank_beside_body():
    state = reactive.Avoidance()
    flank = np.column_stack((np.linspace(-0.35, 0.10, 10), np.full(10, 0.35)))
    reactive.update_blind_zone(flank, state, rear=.46, half_width=.25, stop_line=.60, half_fov_rad=.58)

    far = np.column_stack((np.full(21, 3.0), np.linspace(-1.5, 1.5, 21)))
    vx, wz = _cmd(far, -0.55, 3.0, state, turn_obstacles=far)
    assert vx > 0.0
    assert wz >= 0.0

    # Advance forward until the flank clears behind the tail (-rear - 0.22 = -0.68 m)
    for _ in range(4):
        reactive.advance_detour(state, (0.25, 0.0, 0.0), 1.0, .46)
    reactive.update_blind_zone(far, state, rear=.46, half_width=.25, stop_line=.60, half_fov_rad=.58)
    assert len(state.near_points) == 0

    _, wz2 = _cmd(far, -0.55, 3.0, state, turn_obstacles=far)
    assert wz2 < 0.0


def test_pivot_safety_floor_scales_with_stop_line_for_camera_and_body_frames():
    # Camera-origin robot (forward_stop=0.60 -> pivot_floor=0.45 m):
    # 0.40 m (< 0.45 m) holds zero; 0.52 m ([0.45, 0.60]) pivots toward open left side.
    wall_close = np.column_stack((np.full(15, 0.40), np.linspace(-0.10, 0.50, 15)))
    vx_c, wz_c = _cmd(wall_close, 0.0, 3.0, reactive.Avoidance(), forward_stop=.60, front_clearance=.40)
    assert vx_c == 0.0 and wz_c == 0.0

    corner_mid = np.column_stack((np.full(10, 0.52), np.linspace(0.05, 0.60, 10)))
    vx_m, wz_m = _cmd(corner_mid, 0.0, 3.0, reactive.Avoidance(), forward_stop=.60, front_clearance=.52)
    assert vx_m == 0.0 and wz_m > 0.0

    # Body-nose-origin robot (Tianyi: forward_stop=0.37 -> pivot_floor=0.22 m):
    # 0.30 m (>= 0.22 m) pivots toward open left side instead of deadlocking.
    corner_body = np.column_stack((np.full(10, 0.30), np.linspace(0.10, 0.60, 10)))
    vx_b, wz_b = _cmd(
        corner_body, 0.0, 3.0, reactive.Avoidance(),
        rear=.60, half_width=.30, margin=.03, forward_stop=.37, front_clearance=.30,
        turn_obstacles=np.column_stack((np.full(10, 0.55), np.linspace(0.10, 0.60, 10))),
    )
    assert vx_b == 0.0 and wz_b > 0.0


def test_standoff_alignment_pivots_toward_offset_target_without_translating():
    state = reactive.Avoidance()
    far = np.column_stack((np.full(21, 3.0), np.linspace(-1.5, 1.5, 21)))
    vx, wz = _cmd(far, -0.45, 0.0, state, turn_obstacles=far)
    assert vx == 0.0 and wz < 0.0


def test_post_bypass_turn_back_pivots_toward_remembered_target_heading():
    state = reactive.Avoidance(target_heading=0.65, remaining=0.0)
    far = np.column_stack((np.full(21, 3.0), np.linspace(-1.5, 1.5, 21)))
    vx, wz = _cmd(far, 0.0, 2.0, state, target_observed=False, turn_obstacles=far)
    assert vx == 0.0 and wz > 0.0


def test_lens_glare_speckle_below_17cm_filtered_by_depth_samples():
    dm = np.full((60, 80), 2.5, dtype=np.float32)
    dm[20:40, 35:45] = 0.12  # glare below 17 cm min range
    obs, _ = depth_mod.obstacle_samples(dm, 0.58, (80, 62., 40.))
    assert float(obs[:, 0].min()) > 2.0


def test_person_goal_mask_allows_approach_without_self_blocking():
    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.80, obstacle_stop_m=0.60, reactive_intrinsics=(80, 62., 40.),
    )
    state = policy.State(target="person")
    dm = np.full((60, 80), 3.0, dtype=np.float32)
    dm[10:55, 32:48] = 1.60  # person torso at 1.6 m
    person = [{"name": "person", "confidence": 0.95, "position": [0.0, 0.0],
               "bbox_norm": [0.40, 0.16, 0.60, 0.92], "color": "dim muted green"}]
    decision = None
    for i in range(cfg.confirm_hits + 2):
        t = 1.0 + i * 0.1
        decision = policy.step(
            detections={"timestamp": t, "objects": person},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1,
        )
    assert decision is not None and decision.values is not None
    assert decision.values[0] > 0.0


def test_reactive_accepts_mainline_depth_bands_without_depth_map():
    """Reactive controller handles summary-only (bands) inputs without camera_info or depth map."""
    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.80, obstacle_stop_m=0.60, reactive_intrinsics=None,
    )
    state = policy.State(target="person")
    person = [{"name": "person", "confidence": 0.95, "position": [0.0, 0.0]}]
    clear_bands = {"map": None, "bands": {"left": 3.0, "center": 2.0, "right": 3.0}}
    d = None
    for i in range(cfg.confirm_hits + 1):
        d = policy.step(detections={"timestamp": 1.0 + i * 0.1, "objects": person},
                        depth=clear_bands, odom=None, config=cfg, state=state, dt=0.1)
    assert d is not None and d.values is not None and d.values[0] > 0.0

    # Front blocked in center band with left band open: stops forward and steers left
    blocked_bands = {"map": None, "bands": {"left": 3.0, "center": 0.55, "right": 0.60}}
    d2 = policy.step(detections={"timestamp": 2.0, "objects": person},
                     depth=blocked_bands, odom=None, config=cfg, state=state, dt=0.1)
    assert d2 is not None and d2.values is not None
    assert d2.values[0] == 0.0 and d2.values[5] > 0.0


def test_reactive_supports_holonomic_vy_sidestep_when_chassis_declares_vy():
    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.80, obstacle_stop_m=0.60, vy_max=0.25, floor_vy=0.05,
        reactive_intrinsics=(80, 62., 40.),
    )
    state = policy.State(target="person")
    clear = np.full((60, 80), 2.5, dtype=np.float32)
    person = [{"name": "person", "confidence": 0.95, "position": [0.0, 0.0],
               "bbox_norm": [0.42, 0.10, 0.58, 0.85]}]
    for i in range(cfg.confirm_hits):
        t = 1.0 + i * 0.1
        policy.step(detections={"timestamp": t, "objects": person},
                    depth={"map": clear, "source_ms": int(t * 1000)},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)
    # Obstacle at 0.55 m on center+right, plus a rear-right post blocking in-place pivot,
    # while the left side is wide open -> holonomic chassis sidesteps left (vy > 0).
    wall = np.full((60, 80), 0.55, dtype=np.float32)
    wall[:, :25] = 2.5
    state.reactive.near_points = np.array([[-0.20, 0.25, float("nan"), 0.0]])
    d = policy.step(detections={"timestamp": 2.0, "objects": person},
                    depth={"map": wall, "source_ms": 2000},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)
    assert d is not None and d.values is not None
    assert d.values[0] == 0.0 and d.values[1] > 0.0


def test_blind_drive_bypass_is_capped_when_target_is_lost():
    """With target_observed=False, a non-passage detour must not keep resetting
    state.remaining=1.0 forever: a 1-tick flicker out of bypassing does NOT
    reset blind_detour_m/s, and once blind_detour_m >= 1.5 or blind_detour_s >= 4.5,
    state.remaining clamps to 0.0. Meanwhile in_passage=True (between doorway jambs)
    is NOT aborted mid-doorway.
    """
    state = reactive.Avoidance(side=1, target_heading=-0.9)
    # Flank obstacles on right keep best_heading straight (~0.0) while target_heading=-0.9
    obs = np.array([[0.90, 0.30], [1.10, 0.30], [1.30, 0.30]], dtype=float)
    for tick in range(60):
        if tick == 10:
            # 1-tick flicker out of bypassing while target is still lost must not reset budget
            prev_m, prev_s = state.blind_detour_m, state.blind_detour_s
            reactive.command(
                np.empty((0, 2)), -0.9, 0.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
                speed=0.35, yaw_limit=0.80, braking=0.45, hold=0.8, forward_floor=0.,
                yaw_floor=0.05, standstill_floor=0.25, yaw_gain=1., measured=(0.30, 0., 0.),
                dt=0.1, forward_stop=0.60, target_observed=False,
            )
            assert state.blind_detour_m >= prev_m and state.blind_detour_s >= prev_s
            state.side = 1
            continue
        vx, wz = reactive.command(
            obs, -0.9, 0.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
            speed=0.35, yaw_limit=0.80, braking=0.45, hold=0.8, forward_floor=0.,
            yaw_floor=0.05, standstill_floor=0.25, yaw_gain=1., measured=(0.30, 0., 0.),
            dt=0.1, forward_stop=0.60, target_observed=False,
        )
        if state.remaining == 0.0:
            break
    assert state.remaining == 0.0
    assert vx == 0.0

    # In a narrow doorway passage (between_walls=True), blind_detour gets a
    # wider 2.0 m / 5.0 s budget so normal doorways complete, but an empty
    # corridor still terminates once the 2.0 m / 5.0 s budget is exhausted.
    passage_state = reactive.Avoidance(side=0, target_heading=-0.8, blind_detour_m=1.6, blind_detour_s=4.6)
    jambs = np.array([[0.20, -0.35], [0.20, 0.35], [3.0, 0.0]], dtype=float)
    vx_p, _ = reactive.command(
        jambs, -0.8, 0.5, passage_state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.35, yaw_limit=0.80, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=1., measured=(0.25, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=False,
    )
    assert passage_state.remaining > 0.0
    assert vx_p > 0.0

    exhausted_passage = reactive.Avoidance(side=0, target_heading=-0.8, blind_detour_m=2.0, blind_detour_s=5.0)
    vx_e, _ = reactive.command(
        jambs, -0.8, 0.5, exhausted_passage, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.35, yaw_limit=0.80, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=1., measured=(0.25, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=False,
    )
    assert exhausted_passage.remaining == 0.0
    assert vx_e == 0.0


def test_lost_off_axis_target_pivots_in_place_when_turn_clear():
    """When target_observed=False, desired_yaw is far off-axis (> 0.55 rad),
    not in_passage, and turn_clear is True, reactive.command must stop and
    pivot toward desired_yaw instead of blindly driving forward into an open pocket.
    """
    state = reactive.Avoidance(side=0, target_heading=-0.75)
    # Right cabinet blocks turning right while straight ahead is open, but turn_clear=True
    obs = np.array([[1.20, 0.45], [1.40, 0.45], [3.0, 0.0]], dtype=float)
    vx, wz = reactive.command(
        obs, -0.75, 0.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.35, yaw_limit=0.80, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=1., measured=(0.05, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=False,
    )
    assert state.turn_clear
    assert state.remaining == 0.0
    assert vx == 0.0 and wz < 0.0


def test_high_forward_floor_completes_terminal_step_when_obstacles_are_clear():
    """High-deadband legged chassis (e.g. Bumi min_vx=0.25 m/s) must not stall
    short of the arrival band when obstacles are clear and only target_room
    dipped braking_speed below forward_floor; when an obstacle is close, it
    must still brake to 0.
    """
    state = reactive.Avoidance()
    clear_obs = np.array([[3.0, 0.0]], dtype=float)
    vx, _ = reactive.command(
        clear_obs, 0.0, 0.25, state, front=0., rear=0.40, half_width=0.20, margin=0.02,
        speed=0.55, yaw_limit=0.83, braking=0.45, hold=0.8, forward_floor=0.25,
        yaw_floor=0.25, standstill_floor=0.33, yaw_gain=0.6, measured=(0.0, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True,
    )
    assert vx == pytest.approx(0.25)

    # Same target_room=0.25 but a close obstacle at 0.85 m (room=0.25 -> obstacle_cap < 0.25)
    near_obs = np.array([[0.85, 0.0]], dtype=float)
    vx_blocked, _ = reactive.command(
        near_obs, 0.0, 0.25, reactive.Avoidance(), front=0., rear=0.40, half_width=0.20, margin=0.02,
        speed=0.55, yaw_limit=0.83, braking=0.45, hold=0.8, forward_floor=0.25,
        yaw_floor=0.25, standstill_floor=0.33, yaw_gain=0.6, measured=(0.0, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True,
    )
    assert vx_blocked == 0.0


def test_arrive_patience_accepts_arrival_after_in_range_alignment_timeout():
    """Once inside the arrival distance band, high-min_wz chassis that cannot
    settle inside arrive_align_tol must still arrive after arrive_patience_s.
    """
    config = policy.Config(half_width_m=0.20, stop_distance_m=0.60, stop_tolerance_m=0.05,
                           arrive_align_tol=0.30, arrive_patience_s=0.4, half_fov_rad=0.576)
    state = policy.State(target="person")
    # Person at 0.62 m (in arrival band [0.55, 0.65]), off-centre bearing=+0.50 (> 0.30)
    dm = np.full((60, 80), 3.0, dtype=np.float32)
    dm[15:50, 50:70] = 0.62
    person = [{"name": "person", "confidence": 0.9, "position": [0.75, 0.50],
               "bbox_norm": [0.62, 0.25, 0.88, 0.85]}]
    arrived = None
    for i in range(12):
        d = policy.step(detections={"timestamp": 1.0 + i * 0.1, "objects": person},
                        depth={"source_ms": 1000 + i * 100, "map": dm},
                        odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=0.1)
        if d.status == policy.ARRIVED:
            arrived = d
            break
    assert arrived is not None and state.arrived


def test_camera_mount_topic_accepts_static_mode():
    from plugins.navi import camera as camera_mod

    vendor = {
        "frame_id": "bumi_rgb_optical",
        "clock_id": "realsense_capture/1",
        "timestamp_semantics": "source_capture_mapped",
        "clock_reference": {
            "domain_id": "host",
            "clock_id": "host_realtime",
            "timestamp_basis": "host_realtime",
        },
        "body_mount": {
            "schema": "motus.camera_mount/1",
            "topic": "/bumi/camera/rgbd/body_mount",
            "mode": "static",
            "length_unit": "m",
            "parent_frame": "base_link",
            "child_frame": "bumi_rgb_optical",
            "transform_direction": "body_from_camera",
            "epoch": "e1",
            "version": "configured_mount_v1",
        },
    }
    assert camera_mod.mount_topic(vendor) == "/bumi/camera/rgbd/body_mount"


def test_standstill_pivot_does_not_stutter_on_measured_forward_speed():
    """When front_clearance >= pivot_floor, standstill pivot must not stutter to
    (0, 0) just because measured[0] > 0.12 m/s; when front_clearance < pivot_floor,
    it still holds (0, 0) for safety.
    """
    state = reactive.Avoidance()
    obs_safe = np.array([[0.55, 0.0], [0.55, 0.15], [0.55, 0.30]], dtype=float)
    vx, wz = reactive.command(
        obs_safe, 0.0, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.35, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=1., measured=(0.30, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True,
    )
    assert vx == 0.0 and wz > 0.0

    obs_too_close = np.array([[0.35, 0.0], [0.35, 0.15], [0.35, 0.30]], dtype=float)
    vx_close, wz_close = reactive.command(
        obs_too_close, 0.0, 2.0, reactive.Avoidance(), front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.35, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=1., measured=(0.0, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True,
    )
    assert vx_close == 0.0 and wz_close == 0.0


def test_plugin_depth_age_uses_receipt_age_not_source_lag(monkeypatch):
    from plugins.navi import plugin

    now_s = 1796400000.0
    now_ms = int(now_s * 1000)
    monkeypatch.setattr(plugin.time, "time", lambda: now_s)
    card = plugin.NaviPlugin({}, None)
    dm = np.full((60, 80), 2.0, dtype=np.float32)

    card._set_depth_map(dm, source_ms=now_ms - 600, source_ns=(now_ms - 600) * 10**6, received_ms=now_ms - 50)
    _, depth, _ = card.observation()
    assert depth is not None and depth["age_ms"] == 50


