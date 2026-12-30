"""Tests for anti-glass wall fitting, front-wall anchor, and obstacle box."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.corridornavi.wall import (
    analyze_corridor,
    check_forward_obstacle,
    fit_front_wall,
    fit_side_wall,
)


def _make_corridor_cloud(
    *,
    left_y: float | None = 0.90,
    right_y: float | None = -0.90,
    yaw_rad: float = 0.0,
    front_x: float | None = None,
    right_glass_clutter: bool = False,
    rear_follower: bool = False,
    tilted_floor_roll_deg: float = 0.0,
    pedestrian_x: float | None = None,
    pedestrian_y: float = 0.0,
) -> np.ndarray:
    """Synthesize a realistic 3D body-frame corridor cloud (+X front, +Y left, +Z up)."""
    rng = np.random.default_rng(7)
    parts = []
    c, s = math.cos(-yaw_rad), math.sin(-yaw_rad)

    def rot_xy(x, y):
        return c * x - s * y, s * x + c * y

    xs = np.linspace(-0.5, 4.0, 120)
    zs = np.linspace(-0.55, 0.20, 4)
    gx, gz = np.meshgrid(xs, zs)
    gx = gx.ravel()
    gz = gz.ravel()

    if left_y is not None:
        ly = np.full_like(gx, left_y) + rng.normal(0.0, 0.01, size=gx.size)
        rx, ry = rot_xy(gx, ly)
        parts.append(np.column_stack((rx, ry, gz)))

    if right_y is not None:
        ry_raw = np.full_like(gx, right_y) + rng.normal(0.0, 0.01, size=gx.size)
        rx, ry = rot_xy(gx, ry_raw)
        parts.append(np.column_stack((rx, ry, gz)))

    if right_glass_clutter:
        # Heavy glass penetration: 600 far room returns 1.0..6.0 m behind right glass
        gx_far = rng.uniform(-0.5, 4.0, size=600)
        gy_far = rng.uniform(-2.55, -1.60, size=600)
        gz_far = rng.uniform(-0.55, 0.20, size=600)
        rx, ry = rot_xy(gx_far, gy_far)
        parts.append(np.column_stack((rx, ry, gz_far)))

    if rear_follower:
        # Follower walking 0.70 m directly behind robot (must be ignored by wall ROI)
        fx = rng.uniform(-0.90, -0.65, size=300)
        fy = rng.uniform(-0.35, 0.35, size=300)
        fz = rng.uniform(-0.55, 0.20, size=300)
        parts.append(np.column_stack((fx, fy, fz)))

    if front_x is not None:
        fy = np.linspace(-0.8, 0.8, 80)
        fz = np.linspace(-0.55, 0.20, 4)
        gy, gz2 = np.meshgrid(fy, fz)
        fx = np.full(gy.size, front_x) + rng.normal(0.0, 0.01, size=gy.size)
        parts.append(np.column_stack((fx, gy.ravel(), gz2.ravel())))

    if tilted_floor_roll_deg != 0.0:
        # Simulate fast-walk gravity-alignment roll swing lifting floor to z ≈ -0.66 m
        fx = rng.uniform(0.35, 2.0, size=600)
        fy = rng.uniform(-0.5, 0.5, size=600)
        fz = -1.12 + np.tan(math.radians(tilted_floor_roll_deg)) * np.abs(fy) + 0.30
        fz = np.minimum(fz, -0.66)
        parts.append(np.column_stack((fx, fy, fz)))

    if pedestrian_x is not None:
        px = rng.uniform(pedestrian_x, pedestrian_x + 0.15, size=180)
        py = rng.uniform(pedestrian_y - 0.18, pedestrian_y + 0.18, size=180)
        pz = rng.uniform(-0.55, 0.10, size=180)
        parts.append(np.column_stack((px, py, pz)))

    return np.vstack(parts).astype(np.float32)


def test_dual_wall_centered_and_yaw_sign():
    # Robot turned +10 deg LEFT inside a 1.80 m corridor (left=0.90, right=-0.90)
    yaw_deg = 10.0
    cloud = _make_corridor_cloud(left_y=0.90, right_y=-0.90, yaw_rad=math.radians(yaw_deg))
    obs = analyze_corridor(cloud)

    assert obs.left is not None and obs.right is not None
    assert abs(obs.left.dist_m - 0.90) < 0.03
    assert abs(obs.right.dist_m - 0.90) < 0.03
    assert abs(obs.corridor_width_m - 1.80) < 0.05
    # Robot turned +10 deg LEFT -> walls slope at -10 deg in body frame
    assert abs(math.degrees(obs.left.angle_rad) - (-yaw_deg)) < 1.5
    assert abs(math.degrees(obs.right.angle_rad) - (-yaw_deg)) < 1.5
    assert not obs.obstacle.blocked_raw


def test_anti_glass_nearest_surface_ignores_behind_glass_room_clutter():
    # Left solid wall at +0.90 m, right glass at -0.90 m with 600 far returns behind glass
    cloud = _make_corridor_cloud(
        left_y=0.90,
        right_y=-0.90,
        right_glass_clutter=True,
        rear_follower=True,
    )
    obs = analyze_corridor(cloud)
    assert obs.left is not None and obs.right is not None
    # Right wall locks onto the real -0.90 m glass surface, NOT the -2.0 m far room!
    assert abs(obs.right.dist_m - 0.90) < 0.04
    assert obs.right.behind_pts > 400
    assert obs.left.behind_pts < 10
    assert obs.right.behind_ratio > obs.left.behind_ratio


def test_front_wall_natural_anchor_detection():
    cloud = _make_corridor_cloud(left_y=0.80, right_y=-0.80, front_x=0.95)
    obs = analyze_corridor(cloud)
    assert obs.front_wall is not None
    assert abs(obs.front_wall.dist_m - 0.95) < 0.04
    assert abs(math.degrees(obs.front_wall.angle_rad)) < 3.0
    assert obs.front_wall.inliers >= 100


def test_torso_band_immune_to_fast_walk_floor_roll_swing():
    # Floor swung up to -0.66 m must NOT trigger torso-band obstacle box (z >= -0.62)
    cloud = _make_corridor_cloud(
        left_y=0.90,
        right_y=-0.90,
        tilted_floor_roll_deg=20.0,
    )
    obs = analyze_corridor(cloud)
    assert obs.obstacle.stop_pts == 0
    assert not obs.obstacle.blocked_raw


def test_wall_exclusion_prevents_angled_side_wall_false_stop():
    # Robot walking close to left wall (0.50 m) and angled +18 deg toward left wall:
    # the left wall itself enters |y| <= 0.32 m around x = 0.7..1.2 m,
    # and wall-exclusion must strip those wall points while keeping real pedestrians.
    cloud = _make_corridor_cloud(left_y=0.52, right_y=-1.28, yaw_rad=math.radians(18.0))
    obs = analyze_corridor(cloud)
    assert obs.left is not None
    assert not obs.obstacle.blocked_raw
    assert obs.obstacle.stop_pts < 10

    # Now add a real pedestrian at x=0.80 m in the middle of the corridor
    cloud_ped = _make_corridor_cloud(
        left_y=0.52,
        right_y=-1.28,
        yaw_rad=math.radians(18.0),
        pedestrian_x=0.75,
        pedestrian_y=-0.05,
    )
    obs_ped = analyze_corridor(cloud_ped)
    assert obs_ped.obstacle.blocked_raw
    assert obs_ped.obstacle.stop_pts >= 100
    assert obs_ped.obstacle.nearest_x_m is not None
    assert 0.70 <= obs_ped.obstacle.nearest_x_m <= 0.90


def test_empty_or_sparse_inputs_return_none():
    empty = np.empty((0, 2), dtype=np.float32)
    assert fit_side_wall(empty, "left") is None
    assert fit_front_wall(empty) is None
    reading, pts = check_forward_obstacle(np.empty((0, 3), dtype=np.float32), None, None)
    assert not reading.blocked_raw and pts.shape == (0, 2)
