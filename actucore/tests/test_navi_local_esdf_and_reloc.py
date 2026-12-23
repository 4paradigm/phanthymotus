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
