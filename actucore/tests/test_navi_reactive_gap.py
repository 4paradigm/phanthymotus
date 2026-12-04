"""Tests for the unified blind-zone memory + swept-footprint gap reactive controller."""

from __future__ import annotations

import math

import numpy as np

from plugins.navi import reactive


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
        dt=.1,
        forward_stop=.60,
        target_observed=True,
    )
    params.update(overrides)
    return reactive.command(obstacles, target_yaw, target_room, state, **params)


def test_blind_zone_memory_retains_out_of_fov_and_ray_clears_when_open():
    state = reactive.Avoidance()
    # Close obstacle in front at 0.55 m
    obs_near = np.array([[0.55, 0.0], [0.55, 0.05], [0.55, -0.05]])
    reactive.update_blind_zone(
        obs_near, state, rear=.46, half_width=.25, stop_line=.60,
        half_fov_rad=.58,
    )
    assert len(state.near_points) >= 1
    assert state.near_front is not None and state.near_front[0] <= .60

    # When current depth opens up to 3.0 m along the same rays, memory clears immediately
    xs = np.linspace(-1.5, 1.5, 31)
    obs_far = np.column_stack((np.full_like(xs, 3.0), xs))
    reactive.update_blind_zone(
        obs_far, state, rear=.46, half_width=.25, stop_line=.60,
        half_fov_rad=.58,
    )
    assert len(state.near_points) == 0
    assert state.near_front is None


def test_gap_scorer_refuses_to_turn_into_outer_wall_when_bypassing_box():
    state = reactive.Avoidance()
    # Frontal box centered slightly right; close left wall at r = -0.35 m
    box = np.column_stack((np.full(9, 0.70), np.linspace(-0.15, 0.25, 9)))
    left_wall = np.column_stack((np.linspace(0.0, 2.0, 21), np.full(21, -0.35)))
    obs = np.vstack((box, left_wall))
    reactive.update_blind_zone(obs, state, rear=.46, half_width=.25, stop_line=.60, half_fov_rad=.58)

    vx, wz = _cmd(obs, 0.0, 3.0, state, side_coverage=(0.05, 1.0))
    # Must steer RIGHT (wz < 0, away from the left wall), never left into the wall
    assert wz < 0.0


def test_gap_scorer_centers_in_corridor():
    state = reactive.Avoidance()
    # Corridor walls ahead in camera view: left wall close at -0.32 m, right wall farther at +0.65 m
    left_wall = np.column_stack((np.linspace(0.4, 2.0, 17), np.full(17, -0.32)))
    right_wall = np.column_stack((np.linspace(0.4, 2.0, 17), np.full(17, 0.65)))
    obs = np.vstack((left_wall, right_wall))

    vx, wz = _cmd(obs, 0.0, 3.0, state)
    assert vx > 0.0
    # Steer right (wz < 0) away from the closer left wall toward corridor center
    assert wz < 0.0


def test_turning_clear_respects_remembered_blind_zone_flank():
    state = reactive.Avoidance()
    # Remembered box flank right beside the robot (inside turn circle radius ~0.37 m)
    flank = np.array([[0.05, 0.30], [-0.10, 0.30]])
    reactive.update_blind_zone(flank, state, rear=.46, half_width=.25, stop_line=.60, half_fov_rad=.58)

    # Current live depth sees only far wall (flank left the FOV)
    far = np.column_stack((np.full(21, 3.0), np.linspace(-1.5, 1.5, 21)))
    _cmd(far, 0.0, 3.0, state, turn_obstacles=far)
    assert state.turn_clear is False


def test_hard_045m_safety_floor_blocks_inplace_pivot_while_052m_corner_pivots():
    # Obstacle at 0.40 m (< 0.45 m hard safety floor): must hold vx=0, wz=0
    state_close = reactive.Avoidance()
    wall_close = np.column_stack((np.full(15, 0.40), np.linspace(-0.10, 0.50, 15)))
    vx_c, wz_c = _cmd(wall_close, 0.0, 3.0, state_close, forward_stop=.60, front_clearance=.40)
    assert vx_c == 0.0 and wz_c == 0.0

    # Corner at 0.52 m (in [0.45 m, 0.60 m]) with open left side and clear turn circle: pivots left
    state_mid = reactive.Avoidance()
    corner_mid = np.column_stack((np.full(10, 0.52), np.linspace(0.05, 0.60, 10)))
    vx_m, wz_m = _cmd(corner_mid, 0.0, 3.0, state_mid, forward_stop=.60, front_clearance=.52)
    assert vx_m == 0.0 and wz_m > 0.0


def test_does_not_turn_back_early_while_bypassed_box_flank_beside_body():
    state = reactive.Avoidance()
    # Box flank still beside the robot's right shoulder/side (r = +0.35 m, f in [-0.35, +0.10])
    flank = np.column_stack((np.linspace(-0.35, 0.10, 10), np.full(10, 0.35)))
    reactive.update_blind_zone(flank, state, rear=.46, half_width=.25, stop_line=.60, half_fov_rad=.58)

    # Target is to the right (target_yaw = -0.55), live depth ahead is clear
    far = np.column_stack((np.full(21, 3.0), np.linspace(-1.5, 1.5, 21)))
    vx, wz = _cmd(far, -0.55, 3.0, state, turn_obstacles=far)
    # Must NOT turn hard right into the remembered right flank while it is still beside the body
    assert vx > 0.0
    assert wz >= 0.0

    # Advance forward until the flank clears behind the tail (-rear - 0.22 = -0.68 m)
    for _ in range(4):
        reactive.advance_detour(state, (0.25, 0.0, 0.0), 1.0, .46)
    reactive.update_blind_zone(far, state, rear=.46, half_width=.25, stop_line=.60, half_fov_rad=.58)
    assert len(state.near_points) == 0

    vx2, wz2 = _cmd(far, -0.55, 3.0, state, turn_obstacles=far)
    assert wz2 < 0.0

