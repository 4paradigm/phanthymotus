"""Unit tests for zero-dependency rolling local ESDF arc planner and active head pan-scan relocalization."""
from __future__ import annotations

import math
import numpy as np
import pytest

from plugins.navi import coordination as coord_mod
from plugins.navi import policy as policy_mod
from plugins.navi.local_esdf import LocalEsdf


def test_local_esdf_propagates_side_obstacles_decays_dynamic_and_curves_smoothly():
    esdf = LocalEsdf(decay_s=2.5)
    # Place a real obstacle ahead-right (x=0.75 m, y=-0.35..0.0 m) so curving LEFT (+wz) is strictly clearer.
    obs = np.array([[0.75, y] for y in np.linspace(-0.35, 0.0, 8)], dtype=np.float64)
    grid = esdf.update(obs, odom_delta=(0.0, 0.0, 0.0), now_s=10.0)
    assert float(grid.min()) == pytest.approx(0.0, abs=1e-4)

    arc = esdf.mppi_step(
        goal_dist_m=2.5, goal_yaw_rad=0.0,
        vx_max=0.40, wz_max=0.60, radius_m=0.25, safety_margin_m=0.08,
    )
    assert arc is not None
    vx, wz = arc
    # Must curve smoothly LEFT (+wz) around the right-of-center obstacle while keeping forward progress.
    assert vx > 0.10 and wz > 0.05

    # Propagate forward by 0.5 m with no new observations: obstacle shifts back to x=0.5 m (still remembered!).
    grid2 = esdf.update(None, odom_delta=(0.5, 0.0, 0.0), now_s=11.0)
    assert float(grid2.min()) == pytest.approx(0.0, abs=1e-4)

    # After decay_s (2.5 s) without re-observation, dynamic obstacle clears automatically.
    grid3 = esdf.update(None, odom_delta=(0.0, 0.0, 0.0), now_s=13.0)
    assert float(grid3.min()) >= 1.49


def test_active_head_pan_scan_sweeps_level_during_relocalization_and_reverses():
    cfg = policy_mod.Config(head_wz_max=0.6, head_wy_max=0.5)
    state = policy_mod.State(target="P0")
    dec = policy_mod.Decision([0.0] * 6, policy_mod.BLIND, "等待有效地图定位")

    def depth_with_mount(yaw: float, pitch: float = 0.25):
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        # Optical +Z is camera forward; pitch down tilts forward Z downward (-z in base_link).
        # Build R_base_from_cam such that forward axis = (cp*cy, cp*sy, -sp).
        fwd = np.array([cp * cy, cp * sy, -sp])
        left = np.array([-sy, cy, 0.0])
        up = np.cross(fwd, left)
        R = np.column_stack((-left, -up, fwd))
        M = np.eye(4)
        M[:3, :3] = R
        return {"head_from_optical": M}

    h1 = coord_mod.step_head(
        decision=dec, detections=None, depth=depth_with_mount(0.0, pitch=0.25),
        config=cfg, state=state, dt=0.1, place_mode=True, relocalizing=True,
    )
    assert h1.mode == "scan"
    assert h1.values is not None and h1.values[5] > 0.1  # sweeps left first
    assert h1.values[4] < 0.0  # levels pitch back toward 0.0

    # Reaching the left sweep limit (+0.85 rad) reverses sweep direction to right (-wz).
    h2 = coord_mod.step_head(
        decision=dec, detections=None, depth=depth_with_mount(0.84, pitch=0.0),
        config=cfg, state=state, dt=0.1, place_mode=True, relocalizing=True,
    )
    assert h2.mode == "scan"
    assert h2.values is not None and h2.values[5] < -0.1


def test_mppi_curves_smoothly_around_front_obstacle_and_returns_none_on_dead_end():
    esdf = LocalEsdf(decay_s=2.5)
    # Centered obstacle 0.75 m ahead with open space on both sides.
    ys = np.linspace(-0.18, 0.18, 8)
    pts = np.column_stack((np.full_like(ys, 0.75), ys))
    esdf.update(pts, now_s=1.0)
    cmd1 = esdf.mppi_step(
        goal_dist_m=2.0, goal_yaw_rad=0.0,
        vx_max=0.40, wz_max=0.60, radius_m=0.28, safety_margin_m=0.08,
        prev_vx=0.25, prev_wz=0.0,
    )
    assert cmd1 is not None
    vx1, wz1 = cmd1
    assert vx1 > 0.08
    assert abs(wz1) > 0.15  # actively curves around centered obstacle

    # Consecutive warm-started tick preserves consistent steering direction (no oscillation).
    cmd2 = esdf.mppi_step(
        goal_dist_m=1.9, goal_yaw_rad=0.0,
        vx_max=0.40, wz_max=0.60, radius_m=0.28, safety_margin_m=0.08,
        prev_vx=vx1, prev_wz=wz1,
    )
    assert cmd2 is not None
    assert (cmd2[1] > 0) == (wz1 > 0)

    # Full dead-end wall across [-1.5, 1.5] at x=0.40 m -> returns None cleanly.
    esdf_wall = LocalEsdf(decay_s=2.5)
    wall_y = np.linspace(-1.4, 1.4, 60)
    esdf_wall.update(np.column_stack((np.full_like(wall_y, 0.40), wall_y)), now_s=1.0)
    assert esdf_wall.mppi_step(
        goal_dist_m=2.0, goal_yaw_rad=0.0,
        vx_max=0.40, wz_max=0.60, radius_m=0.28, safety_margin_m=0.08,
    ) is None


def test_mppi_three_disc_footprint_rejects_nose_collision_for_elongated_chassis():
    esdf = LocalEsdf(decay_s=2.5)
    # Wall across [-1.4, 1.4] at x=0.62 m: center disc (radius 0.25 + margin 0.08 = 0.33)
    # would clear at x=0.25, but an elongated chassis (half_length=0.55 -> nose +0.30 m)
    # hits the wall on step 1 and must return None.
    wall_y = np.linspace(-1.4, 1.4, 60)
    esdf.update(np.column_stack((np.full_like(wall_y, 0.62), wall_y)), now_s=1.0)
    assert esdf.mppi_step(
        goal_dist_m=2.0, goal_yaw_rad=0.0,
        vx_max=0.35, wz_max=0.50, radius_m=0.25, half_length_m=0.55, safety_margin_m=0.08,
    ) is None


def test_corridor_obstacle_near_ignores_side_walls_and_detects_lane_obstacle():
    esdf = LocalEsdf(decay_s=2.5)
    # Corridor side walls at y = +-1.1 m along x in [0, 1.5].
    xs = np.linspace(0.0, 1.4, 20)
    walls = np.vstack([
        np.column_stack((xs, np.full_like(xs, 1.1))),
        np.column_stack((xs, np.full_like(xs, -1.1))),
    ])
    esdf.update(walls, now_s=1.0)
    assert not esdf.corridor_obstacle_near(half_width_m=0.28, lookahead_m=1.25)

    # Now add a real obstacle inside the forward lane at (0.85, 0.10).
    obs = np.vstack([walls, np.array([[0.85, 0.10]])])
    esdf.update(obs, now_s=1.2)
    assert esdf.corridor_obstacle_near(half_width_m=0.28, lookahead_m=1.25)


def test_turn_side_blocked_ahead_clear_guards_premature_corner_turn():
    esdf = LocalEsdf(decay_s=2.5)
    # Continuous left wall at y = +0.65 m along x in [0, 1.2]; straight ahead is clear.
    xs = np.linspace(0.0, 1.2, 20)
    left_wall = np.column_stack((xs, np.full_like(xs, 0.65)))
    esdf.update(left_wall, now_s=1.0)
    # Sharp left turn requested (+50 deg) while left wall is solid -> hold straight!
    assert esdf.turn_side_blocked_ahead_clear(math.radians(50), radius_m=0.28, safety_margin_m=0.08)
    # Right turn requested (-50 deg) has no wall -> allow turn.
    assert not esdf.turn_side_blocked_ahead_clear(math.radians(-50), radius_m=0.28, safety_margin_m=0.08)
    # Small yaw correction (+12 deg) -> never suppressed.
    assert not esdf.turn_side_blocked_ahead_clear(math.radians(12), radius_m=0.28, safety_margin_m=0.08)
    # Once corner opens (empty grid) -> allow turn.
    esdf_open = LocalEsdf(decay_s=2.5)
    esdf_open.update(None, now_s=1.0)
    assert not esdf_open.turn_side_blocked_ahead_clear(math.radians(50), radius_m=0.28, safety_margin_m=0.08)


def test_open_turn_sign_picks_clearer_side_when_front_blocked():
    esdf = LocalEsdf(decay_s=2.5)
    # Obstacle blocking front and right side; left side is open.
    pts = np.vstack([
        np.column_stack((np.full(10, 0.45), np.linspace(-0.7, 0.15, 10))),
        np.column_stack((np.linspace(0.1, 0.5, 8), np.full(8, -0.55))),
    ])
    esdf.update(pts, now_s=1.0)
    assert esdf.open_turn_sign(radius_m=0.28, safety_margin_m=0.08) == 1.0


def test_mppi_narrow_doorway_centers_and_advances_smoothly():
    esdf = LocalEsdf(decay_s=2.5)
    # 0.95 m glass doorway centered at y=0, walls at y <= -0.475 and y >= +0.475 across x in [0.45, 0.95].
    xs = np.linspace(0.45, 0.95, 12)
    ys_left = np.linspace(0.48, 1.30, 14)
    ys_right = np.linspace(-1.30, -0.48, 14)
    xx_l, yy_l = np.meshgrid(xs, ys_left)
    xx_r, yy_r = np.meshgrid(xs, ys_right)
    pts = np.vstack([
        np.column_stack((xx_l.ravel(), yy_l.ravel())),
        np.column_stack((xx_r.ravel(), yy_r.ravel())),
    ])
    esdf.update(pts, now_s=1.0)
    # Slightly shifted goal heading (+12 deg) simulating 20 cm localization offset.
    cmd = esdf.mppi_step(
        goal_dist_m=2.0, goal_yaw_rad=math.radians(12.0),
        vx_max=0.35, wz_max=0.50, floor_vx=0.10,
        radius_m=0.25, safety_margin_m=0.08,
    )
    assert cmd is not None
    vx, wz = cmd
    assert vx >= 0.10
    assert abs(wz) < 0.35


def test_open_turn_sign_hysteresis_holds_prev_sign_within_tolerance():
    esdf = LocalEsdf(decay_s=2.5)
    # Right side slightly more open than left, but difference < 0.12 m -> prev_sign=1 holds left.
    pts = np.array([
        [0.45, 0.0],
        [0.30, 0.85],   # left wall closer
        [0.30, -0.92],  # right wall slightly farther
    ])
    esdf.update(pts, now_s=1.0)
    assert esdf.open_turn_sign(radius_m=0.25, safety_margin_m=0.08, prev_sign=1) == 1.0
    assert esdf.open_turn_sign(radius_m=0.25, safety_margin_m=0.08, prev_sign=-1) == -1.0


def test_lidar_guarded_waypoint_ignores_low_depth_coverage_on_glass_door():
    # All-NaN / sparse depth map simulating transparent glass door (coverage < 0.25),
    # paired with fresh verified 360-deg LiDAR showing clear forward space.
    sparse_depth = np.full((60, 80), np.nan, dtype=np.float32)
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    clear_ring = np.column_stack((2.5 * np.cos(angles), 2.5 * np.sin(angles)))
    cfg = policy_mod.Config(
        reactive_rear_m=0.24, half_width_m=0.21,
        obstacle_stop_m=0.60, vx_max=0.40, floor_vx=0.10,
        coverage_min=0.25,
        reactive_intrinsics=(80, 62., 40.),
        reactive_vertical_intrinsics=(60, 62., 30.),
    )
    mount = np.eye(4, dtype=float)
    mount[:3, :3] = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    state = policy_mod.State(target="P0")
    dec = policy_mod.decide_command(
        detections=None,
        depth={
            "map": sparse_depth,
            "paired_map": sparse_depth,
            "source_ms": 1000,
            "paired_source_ms": 1000,
            "body_from_optical": mount,
            "body_mount_required": True,
            "lidar_verified_mount": True,
            "lidar_points": clear_ring,
        },
        odom={"vx": 0., "vy": 0., "wz": 0.},
        config=cfg, state=state, dt=0.1,
        waypoint=policy_mod.MapWaypoint(2.0, 0.0, False),
    )
    assert dec.status != policy_mod.BLIND
    assert dec.values is not None and dec.values[0] > 0.0


def test_reverse_escape_cooldown_prevents_immediate_yoyo():
    cfg = policy_mod.Config(
        reactive_rear_m=0.24, half_width_m=0.21,
        obstacle_stop_m=0.60, vx_max=0.40, vx_min=-0.40, floor_vx=0.20,
        use_lateral=False, reverse_escape_wait_s=0.2, reverse_escape_max_m=0.25,
        reactive_intrinsics=(80, 62., 40.),
    )
    clear = np.full((60, 80), 2.5, dtype=np.float32)
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    clear_ring = np.column_stack((2.0 * np.cos(angles), 2.0 * np.sin(angles)))
    state = policy_mod.State(target="P0")
    # Enter reverse escape and accumulate >= 0.05 m.
    for i in range(5):
        state.reactive.near_points = np.array([[0.08, -0.10, float("nan"), 0.0],
                                               [0.08, 0.10, float("nan"), 0.0]])
        d = policy_mod.decide_command(
            detections=None,
            depth={"map": clear, "source_ms": 1000 + i * 100,
                   "lidar_verified_mount": True, "lidar_points": clear_ring},
            odom={"vx": -0.20 if i >= 2 else 0.0, "vy": 0., "wz": 0.},
            config=cfg, state=state, dt=0.1,
            waypoint=policy_mod.MapWaypoint(2.0, 0.0, False),
        )
    assert d.values[0] == pytest.approx(-0.20)
    assert state.reverse_escaping is True
    assert state.reverse_escape_m >= 0.05

    # One tick becomes free (detaches from front_blocked) -> sets 4.0 s cooldown.
    state.reactive.near_points = np.empty((0, 4), dtype=float)
    policy_mod.decide_command(
        detections=None,
        depth={"map": clear, "source_ms": 1600,
               "lidar_verified_mount": True, "lidar_points": clear_ring},
        odom={"vx": 0.0, "vy": 0., "wz": 0.},
        config=cfg, state=state, dt=0.1,
        waypoint=policy_mod.MapWaypoint(2.0, 0.0, False),
    )
    assert state.reverse_escaping is False
    assert state.reverse_cooldown_s > 3.5

    # Re-blocked immediately while still stationary -> cooldown suppresses a second reverse!
    for i in range(5):
        state.reactive.near_points = np.array([[0.08, -0.10, float("nan"), 0.0],
                                               [0.08, 0.10, float("nan"), 0.0]])
        d2 = policy_mod.decide_command(
            detections=None,
            depth={"map": clear, "source_ms": 1700 + i * 100,
                   "lidar_verified_mount": True, "lidar_points": clear_ring},
            odom={"vx": 0.0, "vy": 0., "wz": 0.},
            config=cfg, state=state, dt=0.1,
            waypoint=policy_mod.MapWaypoint(2.0, 0.0, False),
        )
        assert d2.values[0] >= 0.0


def test_reactive_corridor_side_slowdown_preserves_forward_floor_in_dwa_mode():
    from plugins.navi import reactive as reactive_mod

    # Wall running 0.02 m outside width (= half_width + margin) on the right side.
    xs = np.linspace(0.0, 1.2, 16)
    width = 0.25 + 0.025
    wall = np.column_stack((xs, np.full_like(xs, width + 0.02)))
    state = reactive_mod.Avoidance()
    vx, wz = reactive_mod.command(
        wall, target_yaw=0.0, target_room=2.0, state=state,
        front=0.0, rear=0.50, half_width=0.25, margin=0.025,
        speed=0.35, yaw_limit=0.60, braking=0.45, hold=0.25,
        forward_floor=0.10, yaw_floor=0.0, standstill_floor=0.15,
        yaw_gain=1.0, measured=(0.25, 0.0, 0.0), dt=0.1,
        use_dwa=True, forward_stop=0.45, target_observed=True,
        front_clearance=2.5,
    )
    assert state.side_limited is True
    assert vx >= 0.45 * 0.35 - 1e-3


def test_paired_waypoint_with_fresh_lidar_skips_unprojected_raw_floor_veto():
    # Raw unprojected depth shows close floor return (0.30 m), while paired
    # body-projected depth and verified 360-deg LiDAR are completely clear (2.5 m).
    raw_floor = np.full((60, 80), 0.30, dtype=np.float32)
    paired_clear = np.full((60, 80), 2.50, dtype=np.float32)
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    clear_ring = np.column_stack((2.5 * np.cos(angles), 2.5 * np.sin(angles)))
    cfg = policy_mod.Config(
        reactive_rear_m=0.24, half_width_m=0.21,
        obstacle_stop_m=0.60, vx_max=0.40, floor_vx=0.10,
        reactive_intrinsics=(80, 62., 40.),
        reactive_vertical_intrinsics=(60, 62., 30.),
    )
    mount = np.eye(4, dtype=float)
    mount[:3, :3] = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    state = policy_mod.State(target="P0")
    dec = policy_mod.decide_command(
        detections=None,
        depth={
            "map": raw_floor,
            "paired_map": paired_clear,
            "source_ms": 1000,
            "paired_source_ms": 1000,
            "body_from_optical": mount,
            "body_mount_required": True,
            "lidar_verified_mount": True,
            "lidar_points": clear_ring,
        },
        odom={"vx": 0., "vy": 0., "wz": 0.},
        config=cfg, state=state, dt=0.1,
        waypoint=policy_mod.MapWaypoint(2.0, 0.0, False),
    )
    assert state.unpaired_front_stop_ms is None
    assert dec.values is not None and dec.values[0] > 0.0
