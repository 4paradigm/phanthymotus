"""Unit tests for zero-dependency rolling local ESDF arc planner and active head pan-scan relocalization."""
from __future__ import annotations

import math
import numpy as np
import pytest

from plugins.navi import coordination as coord_mod
from plugins.navi import policy as policy_mod
from plugins.navi.local_esdf import LocalEsdf


def test_local_esdf_propagates_side_obstacles_and_decays_dynamic():
    esdf = LocalEsdf(decay_s=2.5)
    # Place a real obstacle ahead-right (x=0.75 m, y=-0.35..0.0 m).
    obs = np.array([[0.75, y] for y in np.linspace(-0.35, 0.0, 8)], dtype=np.float64)
    grid = esdf.update(obs, odom_delta=(0.0, 0.0, 0.0), now_s=10.0)
    assert float(grid.min()) == pytest.approx(0.0, abs=1e-4)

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


def test_dwa_omnidirectional_strafes_around_offset_obstacle_and_caps_corner_speed():
    from plugins.navi import dwa as dwa_mod
    from plugins.navi.place_controller import _corner_speed_cap

    # Obstacle blocking straight-right (f=0.80 m, r in [-0.05, 0.45]): omnidirectional
    # DWA (vy_max=0.30) can strafe left (+vy) while advancing cleanly.
    obs = np.array([[0.80, r] for r in np.linspace(-0.05, 0.45, 10)], dtype=np.float32)
    res = dwa_mod.solve(
        obs, goal_yaw=0.0, goal_dist=2.5,
        v_max=0.40, w_max=0.80, vy_max=0.30,
        half_width=0.28, rear=0.56, margin=0.04,
    )
    assert res is not None
    assert res.vx > 0.05
    assert res.vy > 0.0 or res.wz > 0.05

    # Corner lookahead speed cap smoothly slows fast (0.50 m/s) approach to a 90 deg turn.
    path = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]
    assert _corner_speed_cap(path, 1, 0.5, 0.0, 0.50) == pytest.approx(0.50)
    v_mid = _corner_speed_cap(path, 1, 1.4, 0.0, 0.50)
    v_near = _corner_speed_cap(path, 1, 1.85, 0.0, 0.50)
    assert 0.18 <= v_near < v_mid < 0.50


def test_open_turn_sign_picks_clearer_side_when_front_blocked():
    esdf = LocalEsdf(decay_s=2.5)
    # Obstacle blocking front and right side; left side is open.
    pts = np.vstack([
        np.column_stack((np.full(10, 0.45), np.linspace(-0.7, 0.15, 10))),
        np.column_stack((np.linspace(0.1, 0.5, 8), np.full(8, -0.55))),
    ])
    esdf.update(pts, now_s=1.0)
    assert esdf.open_turn_sign(radius_m=0.28, safety_margin_m=0.08) == 1.0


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


def test_omni_dwa_pure_lateral_strafe_probes_along_strafe_vector():
    """An omnidirectional base nose-to-wall should pure-strafe laterally when the side is open."""
    from plugins.navi import dwa as dwa_mod

    # Close wall directly ahead at f = 0.55 m spanning r in [-0.45, +0.45], open on the left (r < -0.5).
    wall = np.column_stack((np.full(25, 0.55), np.linspace(-0.45, 0.45, 25)))
    res = dwa_mod.solve(
        wall,
        goal_yaw=math.radians(35.0), goal_dist=2.0,
        v_cur=0.0, w_cur=0.0,
        v_max=0.35, w_max=0.60, vy_max=0.25,
        v_floor=0.08, w_floor=0.08, vy_floor=0.05,
        half_width=0.28, rear=0.45, margin=0.04,
    )
    assert res is not None
    assert res.vy > 0.05, f"expected leftward strafe around front wall, got vy={res.vy:.3f}, vx={res.vx:.3f}"
