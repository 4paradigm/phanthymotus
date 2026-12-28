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
        reactive_rear_m=0.46, half_width_m=0.20,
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
        reactive_rear_m=0.46, half_width_m=0.20,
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
        reactive_rear_m=0.46, half_width_m=0.20,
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
    # Obstacle at 0.55 m on center+right (r >= 0), plus a rear-right post blocking
    # in-place pivot, while the left side is genuinely open -> holonomic chassis
    # sidesteps left (vy > 0).
    wall = np.full((60, 80), 0.55, dtype=np.float32)
    wall[:, :41] = 2.5
    state.reactive.near_points = np.array([[-0.20, 0.25, float("nan"), 0.0]])
    d = policy.step(detections={"timestamp": 2.0, "objects": person},
                    depth={"map": wall, "source_ms": 2000},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)
    assert d is not None and d.values is not None
    assert d.values[0] == 0.0 and d.values[1] > 0.0

    # If a blind-zone obstacle sits inside keepout on the left, or use_lateral=False,
    # holonomic sidestep must be refused (vy == 0.0).
    state.reactive.near_points = np.array([[-0.20, 0.25, float("nan"), 0.0],
                                           [0.10, -0.18, float("nan"), 0.0]])
    d_blocked = policy.step(detections={"timestamp": 2.1, "objects": person},
                            depth={"map": wall, "source_ms": 2100},
                            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)
    assert d_blocked.values[0] == 0.0 and d_blocked.values[1] == 0.0

    cfg_no_lat = policy.Config(
        reactive_rear_m=0.46, half_width_m=0.20, stop_distance_m=0.80,
        obstacle_stop_m=0.60, vy_max=0.25, floor_vy=0.05, use_lateral=False,
        reactive_intrinsics=(80, 62., 40.),
    )
    state.reactive.near_points = np.array([[-0.20, 0.25, float("nan"), 0.0]])
    d_no_lat = policy.step(detections={"timestamp": 2.2, "objects": person},
                           depth={"map": wall, "source_ms": 2200},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg_no_lat, state=state, dt=0.1)
    assert d_no_lat.values is None or (d_no_lat.values[0] == 0.0 and d_no_lat.values[1] == 0.0)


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

    # Single-sided corner wall right beside the body (near_wall=True): must finish
    # clearing the corner instead of chattering into an immediate in-place stop.
    corner_state = reactive.Avoidance(side=1, target_heading=-0.75)
    corner_obs = np.array([[0.30, 0.48], [0.55, 0.48], [0.80, 0.48]], dtype=float)
    vx_c, _ = reactive.command(
        corner_obs, -0.75, 0.5, corner_state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.35, yaw_limit=0.80, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=1., measured=(0.25, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=False,
    )
    assert corner_state.remaining > 0.0
    assert vx_c > 0.0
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
            "parent_frame": "base_footprint",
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


def test_front_hold_escape_respects_blind_zone_near_points():
    """_try_front_hold_escape must merge blind-zone near_points before checking
    turning_clear so it never pivots into a remembered rear/side obstacle."""
    cfg = policy.Config(reactive_rear_m=0.46, half_width_m=0.20, obstacle_stop_m=0.60,
                        front_hold_escape_s=2.5, floor_wz=0.25)
    state = policy.State(target="person")
    live_pts = np.array([[0.50, 0.0], [2.5, -0.8]], dtype=float)
    assert policy._try_front_hold_escape(cfg, state, live_pts, 0.46, 0.60, 0.50, 3.0) is not None

    # A remembered blind-zone post at (-0.15, 0.25) is inside the static turn circle.
    state.front_hold_escape_side = 0
    state.reactive.near_points = np.array([[-0.15, 0.25, float("nan"), 0.2]], dtype=float)
    assert policy._try_front_hold_escape(cfg, state, live_pts, 0.46, 0.60, 0.50, 3.0) is None


def test_arrival_fast_path_respects_detour_and_main_path_allows_overshoot():
    """Fast-path arrival must not bypass an active detour or unpaired target stop,
    and main-path arrival must accept slight overshoot (distance < inner)."""
    cfg = policy.Config(reactive_rear_m=0.46, half_width_m=0.20, stop_distance_m=0.80,
                        stop_tolerance_m=0.05, obstacle_stop_m=0.40,
                        reactive_intrinsics=(80, 62., 40.))
    person = [{"name": "person", "confidence": 0.95, "position": [0.0, 0.0],
               "bbox_norm": [0.40, 0.10, 0.60, 0.85]}]
    # Distance 0.65 m < inner (0.75 m) -> slight overshoot should still arrive when not detouring.
    dm = np.full((60, 80), 2.5, dtype=np.float32)
    dm[6:52, 32:48] = 0.65
    state = policy.State(target="person")
    for i in range(cfg.confirm_hits):
        t = 1.0 + i * 0.1
        d = policy.step(detections={"timestamp": t, "objects": person},
                        depth={"map": dm, "source_ms": int(t * 1000)},
                        odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)
    assert d.status == policy.ARRIVED

    # While detouring (avoid.target_heading is set), fast path must NOT declare ARRIVED.
    state_detour = policy.State(target="person")
    for i in range(cfg.confirm_hits):
        t = 1.0 + i * 0.1
        policy.step(detections={"timestamp": t, "objects": person},
                    depth={"map": np.full((60, 80), 2.5, dtype=np.float32), "source_ms": int(t * 1000)},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state_detour, dt=0.1)
    state_detour.reactive.target_heading = 0.4
    d_detour = policy.step(detections={"timestamp": 2.0, "objects": person},
                           depth={"map": dm, "source_ms": 2000},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state_detour, dt=0.1)
    assert d_detour.status != policy.ARRIVED


def test_static_body_mount_is_accepted_cached_and_reported_as_static(monkeypatch):
    import json
    from types import SimpleNamespace
    from plugins.navi import camera as camera_mod, plugin

    now_s = 1796400000.0
    now_ms = int(now_s * 1000)
    monkeypatch.setattr(plugin.time, "time", lambda: now_s)
    static_mat = [
        [0.0, 0.0, 1.0, 0.10],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.50],
        [0.0, 0.0, 0.0, 1.0],
    ]
    mount_decl = {
        "schema": "motus.camera_mount/1",
        "topic": "/rig/camera/body_mount",
        "parent_frame": "base_footprint",
        "child_frame": "optical",
        "mode": "static",
        "length_unit": "m",
        "transform_direction": "body_from_camera",
        "epoch": "e1",
        "version": "configured_mount_v1",
        "accuracy_validated": False,
    }
    vendor = {
        "frame_id": "optical",
        "clock_id": "host_realtime",
        "timestamp_semantics": "source_capture_mapped",
        "clock_reference": {
            "domain_id": "rig",
            "clock_id": "host_realtime",
            "timestamp_basis": "host_realtime",
        },
        "body_mount": mount_decl,
    }
    # capture_mount accepts static sample without stamp_source=="measurement" or positive stamp_ns
    sample = dict(mount_decl, status="available", matrix=static_mat)
    parsed = camera_mod.capture_mount(vendor, sample)
    assert parsed is not None
    assert parsed[0] == 0 and np.allclose(parsed[1], static_mat) and parsed[2] is False

    # Plugin caches static mount and pairs it with depth frames of any timestamp
    card = plugin.NaviPlugin({}, None)
    card._running = True
    card._depth_vendor = vendor
    card._depth_mount_required = True
    card._on_string("body_mount", SimpleNamespace(data=json.dumps(sample)))
    dm = np.full((60, 80), 2.0, dtype=np.float32)
    card._set_depth_map(dm, source_ms=now_ms - 50, source_ns=(now_ms - 50) * 10**6, received_ms=now_ms - 50)
    _, depth, _ = card.observation()
    assert depth is not None and depth["body_from_optical"] is not None
    assert np.allclose(depth["body_from_optical"], static_mat)
    degraded = " ".join(card._degradations())
    assert "静态外参" in degraded and "动态外参" not in degraded


def test_odom_axis_of_rejects_nan_and_inf():
    from plugins.navi import odom as odom_mod

    for bad in (float("nan"), float("inf"), float("-inf")):
        sample = {"schema": odom_mod.SCHEMA, "frame": odom_mod.BODY_FRAME,
                  "twist": [bad, 0.0, 0.0, 0.0, 0.0, 0.2]}
        assert odom_mod.axis_of(sample, "vx") is None
        assert odom_mod.axis_of(sample, "wz") == pytest.approx(0.2)


def test_plugin_degradations_surfaces_s10_calibration_warning():
    from plugins.navi import plugin

    card = plugin.NaviPlugin({}, None)
    card._running = True
    card._binding = {"depth_map": "/s10/depth", "odom": "/s10/odom"}
    card._depth_vendor = {"reprojection_verified": False}
    assert any("reprojection_verified=false" in note for note in card._degradations())

    card._depth_vendor = {"reprojection_verified": False,
                          "calibration_warning": "S10 LiDAR-camera extrinsics unverified"}
    assert "S10 LiDAR-camera extrinsics unverified" in card._degradations()


def test_out_of_fov_void_does_not_pull_clear_direct_path_off_target():
    """On a narrow-FOV camera (e.g. Bumi half_fov_rad=0.487) seeing uniform floor
    at 1.50 m (> stop_line + 0.55), unmeasured void just past +-half_fov_rad
    must NOT outscore walking straight toward the target. When a real obstacle
    blocks the direct path (< stop_line + 0.55), out-of-FOV bypass headings
    remain available.
    """
    half_fov = 0.487
    # Uniform floor arc at 1.50 m across the entire +-0.487 rad camera FOV
    angles = np.linspace(-half_fov, half_fov, 60)
    floor_pts = np.column_stack((1.50 * np.cos(angles), 1.50 * np.sin(angles)))
    state = reactive.Avoidance()
    vx, wz = reactive.command(
        floor_pts, 0.11, 5.0, state, front=0., rear=0.40, half_width=0.20, margin=0.02,
        speed=0.55, yaw_limit=0.83, braking=0.45, hold=0.8, forward_floor=0.25,
        yaw_floor=0.25, standstill_floor=0.33, yaw_gain=1.2, measured=(0.0, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True, half_fov_rad=half_fov,
    )
    assert vx > 0.25
    assert abs(state.last_heading - 0.11) <= 0.12
    assert state.side == 0

    # Real obstacle directly ahead at 0.80 m (< stop_line + 0.55 = 1.15 m):
    # robot must still be free to steer past +-half_fov to bypass it.
    wall_pts = np.column_stack((0.80 * np.cos(angles), 0.80 * np.sin(angles)))
    state_blocked = reactive.Avoidance()
    reactive.command(
        wall_pts, 0.0, 5.0, state_blocked, front=0., rear=0.40, half_width=0.20, margin=0.02,
        speed=0.55, yaw_limit=0.83, braking=0.45, hold=0.8, forward_floor=0.25,
        yaw_floor=0.25, standstill_floor=0.33, yaw_gain=1.2, measured=(0.0, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True, half_fov_rad=half_fov,
    )
    assert abs(state_blocked.last_heading) > half_fov


def test_high_deadband_terminal_step_fires_when_proportional_speed_below_floor():
    """On a high-deadband chassis (vx_max=0.55, floor_vx=0.25), when target is
    at 0.96 m (room=0.36 m -> k_fwd*room=0.216 < 0.25) with clear obstacles,
    policy.step must still issue forward_floor=0.25 instead of stalling.
    """
    cfg = policy.Config(
        stop_distance_m=0.60, k_fwd=0.6, vx_max=0.55, wz_max=0.83,
        floor_vx=0.25, floor_wz=0.33, floor_wz_moving=0.25,
        confirm_hits=1, half_fov_rad=0.487,
    )
    state = policy.State(target="person")
    dm = np.full((60, 80), 3.0, dtype=float)
    dm[10:50, 30:50] = 0.96
    depth = {"map": dm, "bands": {"left": 3.0, "center": 0.96, "right": 3.0}, "age_ms": 20}
    dec = None
    for ts in (1.0, 1.1):
        det = {"timestamp": ts, "objects": [
            {"name": "person", "confidence": 0.92, "position": [0.02, 0.0],
             "bbox_norm": [0.375, 0.16, 0.625, 0.84]},
        ]}
        dec = policy.step(detections=det, depth=depth, odom=None, config=cfg, state=state, dt=0.1)
    assert dec.publishes
    assert dec.values[0] == pytest.approx(0.25)


def test_persistent_yaw_only_avoidance_fails_after_blocked_timeout():
    """Repeated yaw-only AVOIDING commands without forward/lateral progress must
    terminate with FAILED once blocked_timeout_s elapses, even though idle_for_s
    stays zero on nonzero yaw commands.
    """
    cfg = policy.Config(
        stop_distance_m=0.60, obstacle_stop_m=0.60, vx_max=0.40, wz_max=0.80,
        floor_wz=0.15, floor_wz_moving=0.0, confirm_hits=1, blocked_timeout_s=12.0,
    )
    state = policy.State(target="person")
    # Wall directly ahead at 0.55 m (< obstacle_stop_m) while target is visible behind it
    # on the right -> AVOIDING emits nonzero yaw-only commands with vx=0, vy=0.
    dm = np.full((60, 80), 0.55, dtype=float)
    dm[:, 60:] = 2.5
    depth = {"map": dm, "bands": {"left": 0.55, "center": 0.55, "right": 2.5}, "age_ms": 20}
    saw_yaw_only = False
    last = None
    for tick in range(130):
        det = {"timestamp": 1.0 + tick * 0.1, "objects": [
            {"name": "person", "confidence": 0.92, "position": [0.45, 0.0],
             "bbox_norm": [0.60, 0.20, 0.85, 0.80]},
        ]}
        last = policy.step(detections=det, depth=depth, odom=None, config=cfg, state=state, dt=0.1)
        if last.status == policy.AVOIDING and last.values and abs(last.values[0]) < 1e-6 and abs(last.values[5]) > 1e-6:
            saw_yaw_only = True
        if last.status == policy.FAILED:
            break
    assert saw_yaw_only
    assert last is not None and last.status == policy.FAILED
    assert "前方被挡住了" in last.reason


def test_goal_only_front_edge_inside_stop_line_arrives_even_when_median_slightly_beyond():
    """When only the target person is ahead and their front edge (last_clearance)
    reaches <= forward_stop <= arrival_distance_m, arrive cleanly instead of
    deadlocking when the person's median distance is 10-20 cm further back.
    """
    cfg = policy.Config(
        stop_distance_m=0.60, stop_tolerance_m=0.05, obstacle_stop_m=0.60,
        vx_max=0.30, wz_max=1.0, floor_wz=0.15, floor_wz_moving=0.0, confirm_hits=1,
    )
    state = policy.State(target="person")
    # Background 3.0 m, person torso median 0.78 m, lower front edge 0.58 m.
    dm = np.full((60, 80), 3.0, dtype=float)
    dm[10:50, 28:52] = 0.78
    dm[37:50, 28:52] = 0.58
    depth = {"map": dm, "bands": {"left": 3.0, "center": 0.58, "right": 3.0}, "age_ms": 20}
    dec = None
    for tick in range(35):
        det = {"timestamp": 1.0 + tick * 0.1, "objects": [
            {"name": "person", "confidence": 0.95, "position": [0.0, 0.0],
             "bbox_norm": [0.35, 0.16, 0.65, 0.84]},
        ]}
        dec = policy.step(detections=det, depth=depth, odom={"vx": 0.0, "vy": 0.0, "wz": 0.0},
                          config=cfg, state=state, dt=0.1)
        if tick == 1:
            assert dec.status != policy.ARRIVED and dec.values[0] == 0.0
        if dec.status == policy.ARRIVED:
            break
    assert dec.status == policy.ARRIVED


def test_stationary_micro_creep_with_zero_odom_does_not_defeat_idle_timeout():
    """A sub-0.05 m/s forward command while wired odometry reports 0.0 m/s must
    not reset idle_for_s indefinitely; actual measured motion still resets idle.
    """
    cfg = policy.Config(idle_timeout_s=2.0)
    state = policy.State(target="person", last_odom_vx=0.0)
    creep = policy.Decision([0.03, 0.0, 0.0, 0.0, 0.0, 0.0], policy.APPROACHING, "creep")
    out = None
    for _ in range(25):
        out = policy.account_command(creep, state, cfg, 0.1)
        if out.status == policy.FAILED:
            break
    assert out is not None and out.status == policy.FAILED

    state_moving = policy.State(target="person", last_odom_vx=0.03)
    for _ in range(25):
        out_m = policy.account_command(creep, state_moving, cfg, 0.1)
    assert out_m.status == policy.APPROACHING
    assert state_moving.idle_for_s == 0.0

    # Verify decide_command populates state.last_odom_vx from odom (and clears when absent).
    live_state = policy.State(target="person")
    depth = {"bands": {"left": 3.0, "center": 3.0, "right": 3.0}}
    policy.decide_command(detections=None, depth=depth, odom={"vx": 0.0, "vy": 0.0, "wz": 0.0},
                          config=cfg, state=live_state, dt=0.1)
    assert live_state.last_odom_vx == 0.0
    policy.decide_command(detections=None, depth=depth, odom=None,
                          config=cfg, state=live_state, dt=0.1)
    assert live_state.last_odom_vx is None


def test_swept_footprint_honors_explicit_margin_beyond_passage_width():
    """An obstacle between 1.1 * half_width (0.198 m) and half_width + margin
    (0.33 m) must block straight-ahead heading selection when margin=0.15 is passed.
    """
    state = reactive.Avoidance()
    # Obstacle at y=0.25 m: outside 1.1*0.18=0.198 m, inside 0.18+0.15=0.33 m.
    obs = np.array([[0.80, 0.25]], dtype=float)
    vx, wz = reactive.command(
        obs, 0.0, 2.0, state, front=0., rear=0.40, half_width=0.18, margin=0.15,
        speed=0.40, yaw_limit=0.80, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.05, standstill_floor=0.15, yaw_gain=1.2, measured=(0., 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True,
    )
    # Straight heading (0 rad) is blocked by the right-side (r=+0.25 m) obstacle -> steer left (+theta, +wz).
    assert state.last_heading > 0.15
    assert wz > 0.0


def test_wide_fov_arrival_alignment_enforces_physical_angle_cap():
    """On a wide-FOV camera (e.g. half_fov_rad=1.0 rad), bearing=0.25 is within
    arrive_align_tol=0.30 but exceeds arrive_align_max_rad=0.20 (~11.5 deg):
    the robot must turn toward the target instead of stopping crooked, and
    arrive once within 0.20 rad.
    """
    cfg = policy.Config(
        stop_distance_m=0.60, stop_tolerance_m=0.05, half_fov_rad=1.0,
        arrive_align_tol=0.30, arrive_align_max_rad=0.20, arrive_patience_s=3.0,
        confirm_hits=1,
    )
    state = policy.State(target="person")
    depth = {"bands": {"left": 3.0, "center": 0.62, "right": 3.0}, "age_ms": 20}
    dec = None
    for ts in (1.0, 1.1):
        det = {"timestamp": ts, "objects": [
            {"name": "person", "confidence": 0.95, "position": [0.25, 0.0]},
        ]}
        dec = policy.step(detections=det, depth=depth, odom=None, config=cfg, state=state, dt=0.1)
    assert dec.status != policy.ARRIVED
    assert dec.values is not None and dec.values[5] < 0.0  # turning right toward +0.25 bearing

    # Once aligned within 0.20 rad (e.g. bearing=0.15 -> 0.15 rad), arrive cleanly.
    det_aligned = {"timestamp": 1.2, "objects": [
        {"name": "person", "confidence": 0.95, "position": [0.15, 0.0]},
    ]}
    dec_aligned = policy.step(detections=det_aligned, depth=depth, odom=None, config=cfg, state=state, dt=0.1)
    assert dec_aligned.status == policy.ARRIVED












def _mount_vendor(parent_frame, **extra):
    mount = {
        "schema": "motus.camera_mount/1",
        "topic": "/rig/camera/body_mount",
        "parent_frame": parent_frame,
        "child_frame": "optical",
        "mode": "static",
        "length_unit": "m",
        "transform_direction": "body_from_camera",
        "epoch": "e1",
        "version": "configured_mount_v1",
        **extra,
    }
    return {
        "frame_id": "optical",
        "clock_id": "host_realtime",
        "timestamp_semantics": "source_capture_mapped",
        "clock_reference": {
            "domain_id": "rig",
            "clock_id": "host_realtime",
            "timestamp_basis": "host_realtime",
        },
        "body_mount": mount,
    }


def test_body_projection_requires_a_declared_ground_origin():
    """`navi` reads the transform's z as the camera's height above the ground.

    A vendor `base_link` is usually the pelvis or the chassis plate, and the
    two differ by the robot's whole standing height. Taking that number as a
    ground height leaves the floor unfiltered, so it reads as a wall straight
    ahead — a permanent "front blocked" with nothing in any log. It cannot be
    told from the matrix either: 1.4 m above the ground and 0.4 m above a
    pelvis are both plausible head mounts. So it has to be declared.
    """
    from plugins.navi import camera as camera_mod

    # base_footprint is ground-projected by ROS convention: no extra field.
    assert camera_mod.mount_topic(_mount_vendor("base_footprint"))

    # base_link / body are not, and silence means "don't know", not "yes".
    assert camera_mod.mount_topic(_mount_vendor("base_link")) is None
    assert camera_mod.mount_topic(_mount_vendor("body")) is None

    # ...but the publisher can say so, having normalised the translation.
    assert camera_mod.mount_topic(_mount_vendor("base_link", origin="ground_projected"))
    assert camera_mod.mount_topic(_mount_vendor("body", origin="ground_projected"))

    # Anything else is still refused, including a plausible-looking value.
    assert camera_mod.mount_topic(_mount_vendor("base_link", origin="base_link")) is None
    assert camera_mod.mount_topic(_mount_vendor("pelvis", origin="ground_projected")) is None


def test_an_undeclared_mount_origin_degrades_loudly_instead_of_projecting():
    """The wrong direction to be wrong in is "quietly used anyway"."""
    from plugins.navi import plugin

    card = plugin.NaviPlugin({}, None)
    card._running = True
    card._binding = {"depth_map": "/rig/camera/depth"}
    card._depth_vendor = _mount_vendor("base_link")

    degraded = " ".join(card._degradations())
    assert "ground_projected" in degraded and "2D" in degraded

    card._depth_vendor = _mount_vendor("base_link", origin="ground_projected")
    assert "ground_projected" not in " ".join(card._degradations())


def test_lateral_sidestep_below_pivot_floor_and_no_blind_reverse_without_lidar():
    """Pure lateral sidestep works below pivot_floor when side corridor is clear,
    while unknown-rear visual nav (and bare policy without static map) still
    forbid blind reverse without verified LiDAR."""
    cfg = policy.Config(
        reactive_rear_m=0.24, half_width_m=0.21,
        stop_distance_m=0.80, obstacle_stop_m=0.60,
        vx_max=0.55, vx_min=-0.55, floor_vx=0.25,
        vy_max=0.20, floor_vy=0.12, use_lateral=True,
        reverse_escape_wait_s=0.3,
        reactive_intrinsics=(80, 62., 40.),
    )
    clear = np.full((60, 80), 2.5, dtype=np.float32)
    person = [{"name": "person", "confidence": 0.95, "position": [0.0, 0.0],
               "bbox_norm": [0.42, 0.10, 0.58, 0.85]}]

    # 1) Holonomic lateral sidestep below pivot_floor (0.08 m < 0.45 m) with open left.
    state = policy.State(target="person")
    for i in range(cfg.confirm_hits):
        t = 1.0 + i * 0.1
        policy.step(detections={"timestamp": t, "objects": person},
                    depth={"map": clear, "source_ms": int(t * 1000)},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)
    state.reactive.near_points = np.array([[0.08, 0.05, float("nan"), 0.0]])
    d_lat = policy.step(detections={"timestamp": 2.0, "objects": person},
                        depth={"map": clear, "source_ms": 2000},
                        odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)
    assert d_lat.values is not None
    assert d_lat.values[0] == 0.0 and d_lat.values[1] == pytest.approx(0.12) and d_lat.values[5] == 0.0

    # 2) Non-place visual nav without LiDAR + no lateral escape must NEVER reverse blindly.
    cfg_no_lat = policy.Config(
        reactive_rear_m=0.24, half_width_m=0.21,
        stop_distance_m=0.80, obstacle_stop_m=0.60,
        vx_max=0.55, vx_min=-0.55, floor_vx=0.25,
        vy_max=0.0, use_lateral=False,
        reverse_escape_wait_s=0.2,
        reactive_intrinsics=(80, 62., 40.),
    )
    state_vis = policy.State(target="person")
    for i in range(cfg_no_lat.confirm_hits):
        t = 1.0 + i * 0.1
        policy.step(detections={"timestamp": t, "objects": person},
                    depth={"map": clear, "source_ms": int(t * 1000)},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg_no_lat, state=state_vis, dt=0.1)
    for i in range(10):
        t = 2.0 + i * 0.1
        state_vis.reactive.near_points = np.array([[0.08, -0.10, float("nan"), 0.0],
                                                   [0.08, 0.10, float("nan"), 0.0]])
        d_vis = policy.step(detections={"timestamp": t, "objects": person},
                            depth={"map": clear, "source_ms": int(t * 1000)},
                            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg_no_lat, state=state_vis, dt=0.1)
        assert d_vis.values == [0.0] * 6
        assert d_vis.static_reverse_candidate is False

    # 3) Bare decide_command with MapWaypoint (no LiDAR) sets static_reverse_candidate=True
    #    but leaves authorization to plugin.py's NavigationMap clear() check (vx == 0.0).
    state_wp = policy.State(target="P0")
    state_wp.reactive.near_points = np.array([[0.08, -0.10, float("nan"), 0.0],
                                              [0.08, 0.10, float("nan"), 0.0]])
    d_wp = policy.decide_command(
        detections=None, depth={"map": clear, "source_ms": 3000},
        odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg_no_lat, state=state_wp, dt=0.1,
        waypoint=policy.MapWaypoint(2.0, 0.0, False),
    )
    assert d_wp.values == [0.0] * 6
    assert d_wp.static_reverse_candidate is True

    # 4) Remembered obstacle behind tail clears static_reverse_candidate.
    state_wp.reactive.near_points = np.array([[0.08, -0.10, float("nan"), 0.0],
                                              [0.08, 0.10, float("nan"), 0.0],
                                              [-0.30, 0.0, float("nan"), 0.0]])
    d_rear_blocked = policy.decide_command(
        detections=None, depth={"map": clear, "source_ms": 3100},
        odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg_no_lat, state=state_wp, dt=0.1,
        waypoint=policy.MapWaypoint(2.0, 0.0, False),
    )
    assert d_rear_blocked.static_reverse_candidate is False

    # 5) LiDAR-guarded reverse escape respects floor_vx and dt-scaled distance accounting.
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    clear_ring = np.column_stack((2.0 * np.cos(angles), 2.0 * np.sin(angles)))
    state_lidar = policy.State(target="P0")
    for i in range(4):
        state_lidar.reactive.near_points = np.array([[0.08, -0.10, float("nan"), 0.0],
                                                     [0.08, 0.10, float("nan"), 0.0]])
        d_l = policy.decide_command(
            detections=None,
            depth={"map": clear, "source_ms": 4000 + i * 100,
                   "lidar_verified_mount": True, "lidar_points": clear_ring},
            odom={"vx": -0.25 if i >= 2 else 0.0, "vy": 0., "wz": 0.},
            config=cfg_no_lat, state=state_lidar, dt=0.1,
            waypoint=policy.MapWaypoint(2.0, 0.0, False),
        )
    assert d_l.values[0] == pytest.approx(-0.25)
    assert 0.03 <= state_lidar.reverse_escape_m <= 0.08  # 2 reverse ticks * 0.025 m, not 0.50 m!


def test_advance_detour_propagates_2d_target_pos_through_translation_and_rotation():
    """Bypassing an obstacle by turning left +45 deg, walking 1.5 m, and turning
    back -45 deg must shift target_heading to the true right-hand bearing (~-48 deg)
    instead of returning to 0 deg and losing the person outside the camera FOV."""
    state = reactive.Avoidance(target_heading=0.0, target_pos=(2.0, 0.0))
    # Turn left +45 deg in place
    reactive.advance_detour(state, (0.0, 0.0, math.radians(45)), dt=1.0, rear=0.55)
    # Walk forward 1.5 m along +45 deg (world delta: dx=+1.06, dy=+1.06)
    for _ in range(15):
        reactive.advance_detour(state, (1.0, 0.0, 0.0), dt=0.1, rear=0.55)
    # Turn back -45 deg to face original world +X
    reactive.advance_detour(state, (0.0, 0.0, -math.radians(45)), dt=1.0, rear=0.55)
    # True target relative position: (2.0 - 1.0607, 0.0 - 1.0607) = (0.9393, -1.0607) -> -48.5 deg
    expected = math.atan2(-1.5 * math.sin(math.radians(45)), 2.0 - 1.5 * math.cos(math.radians(45)))
    assert state.target_heading == pytest.approx(expected, abs=0.03)
    assert state.target_heading < -math.radians(40)
