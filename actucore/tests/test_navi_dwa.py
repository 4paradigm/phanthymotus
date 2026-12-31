"""Unit tests for the unified NumPy-vectorized DWA local trajectory planner."""

from __future__ import annotations

import time
import numpy as np
import pytest

from plugins.navi import dwa


def test_dwa_threads_passable_doorway_and_rejects_impassable_doorway():
    for door_width, should_pass in [(0.85, True), (0.50, False)]:
        half_gap = door_width / 2.0
        left_jamb = np.column_stack((np.full(10, 0.80), np.linspace(-1.5, -half_gap, 10)))
        right_jamb = np.column_stack((np.full(10, 0.80), np.linspace(half_gap, 1.5, 10)))
        obs = np.vstack((left_jamb, right_jamb))
        res = dwa.solve(
            obs, 0.0, 3.0,
            v_max=0.30, w_max=0.80, v_floor=0.05, w_floor=0.10,
            half_width=0.25, rear=0.46, margin=0.025, stop_line=0.60,
        )
        if should_pass:
            assert res is not None
            assert res.vx > 0.0
            assert abs(res.wz) <= 0.25
        else:
            assert res is None


def test_dwa_arcs_around_off_center_obstacle():
    # Box blocking straight-left (f=0.90, r in [-0.30, +0.10]); right side is open.
    box = np.column_stack((np.full(12, 0.90), np.linspace(-0.30, 0.10, 12)))
    res = dwa.solve(
        box, 0.0, 3.0,
        v_max=0.30, w_max=0.80, v_floor=0.05, w_floor=0.10,
        half_width=0.25, rear=0.46, margin=0.025, stop_line=0.60,
    )
    assert res is not None
    assert res.vx > 0.0
    assert res.wz < 0.0  # Steer right (negative left-positive yaw) around box.


def test_dwa_centers_away_from_close_corridor_wall():
    left_wall = np.column_stack((np.linspace(0.4, 2.0, 17), np.full(17, -0.32)))
    right_wall = np.column_stack((np.linspace(0.4, 2.0, 17), np.full(17, 0.65)))
    obs = np.vstack((left_wall, right_wall))
    res = dwa.solve(
        obs, 0.0, 3.0,
        v_max=0.30, w_max=0.80, v_floor=0.05, w_floor=0.15,
        half_width=0.25, rear=0.46, margin=0.025, stop_line=0.60,
    )
    assert res is not None
    assert res.vx > 0.0
    assert res.wz < 0.0


def test_dwa_preserves_open_space_nominal_tracking_law():
    far = np.column_stack((np.full(20, 4.0), np.linspace(-2.0, 2.0, 20)))
    res = dwa.solve(
        far, 0.12, 2.5,
        v_max=0.30, w_max=0.80, v_floor=0.0, w_floor=0.0,
        nominal_v=0.24, nominal_w=0.072,
    )
    assert res is not None
    assert res.vx == pytest.approx(0.24, abs=1e-6)
    assert res.wz == pytest.approx(0.072, abs=1e-6)


def test_dwa_smoothness_prevents_symmetric_oscillation_and_stays_fast():
    # Symmetric obstacle dead-center ahead; prior left turn keeps left bypass cleanly.
    box = np.column_stack((np.full(9, 1.0), np.linspace(-0.20, 0.20, 9)))
    res_left = dwa.solve(
        box, 0.0, 3.0, v_cur=0.25, w_cur=0.35,
        v_max=0.30, w_max=0.80, half_width=0.25, rear=0.46, margin=0.025,
    )
    res_right = dwa.solve(
        box, 0.0, 3.0, v_cur=0.25, w_cur=-0.35,
        v_max=0.30, w_max=0.80, half_width=0.25, rear=0.46, margin=0.025,
    )
    assert res_left is not None and res_left.wz > 0.0
    assert res_right is not None and res_right.wz < 0.0

    # Work-bounded check on a dense 300-point obstacle cloud (no wall-clock
    # assertion, which flakes on shared/QEMU CI containers).
    rng = np.random.default_rng(7)
    dense = np.column_stack((rng.uniform(0.5, 2.5, 300), rng.uniform(-1.5, 1.5, 300)))
    subsampled = dwa._subsample_obstacles(dense, max_range_m=3.0)
    assert subsampled.ndim == 2 and subsampled.shape[1] == 2
    assert subsampled.shape[0] <= 256
    for _ in range(10):
        res = dwa.solve(dense, 0.05, 3.0, v_max=0.30, w_max=0.80)
        if res is not None:
            assert np.isfinite(res.vx) and np.isfinite(res.wz)


def test_dwa_short_goal_near_wall_drives_straight_without_veering():
    wall = np.column_stack((np.full(21, 1.0), np.linspace(-1.0, 1.0, 21)))
    res = dwa.solve(
        wall, 0.0, 0.25,
        v_max=0.30, w_max=0.80, v_floor=0.0, w_floor=0.0,
        half_width=0.35, rear=0.70, margin=0.035, stop_line=0.60,
        nominal_v=0.05, nominal_w=0.0,
    )
    assert res is not None
    assert res.vx > 0.0
    assert abs(res.wz) < 0.05


def test_visual_mode_bypasses_dwa_while_place_mode_uses_it(monkeypatch):
    from plugins.navi import reactive

    left_wall = np.column_stack((np.linspace(0.4, 2.0, 17), np.full(17, -0.35)))
    right_wall = np.column_stack((np.linspace(0.4, 2.0, 17), np.full(17, 0.65)))
    corridor = np.vstack((left_wall, right_wall))

    calls = []
    real_solve = dwa.solve

    def spy(*args, **kwargs):
        calls.append(True)
        return real_solve(*args, **kwargs)

    monkeypatch.setattr(dwa, "solve", spy)
    common = dict(
        front=0.0, rear=0.50, half_width=0.25, margin=0.025,
        speed=0.25, yaw_limit=0.80, braking=0.45, hold=0.25,
        forward_floor=0.05, yaw_floor=0.10, yaw_gain=1.0,
        measured=(0.15, 0.0, 0.0), dt=0.1, forward_stop=0.55,
    )
    vx_vis, _ = reactive.command(corridor, 0.0, 3.0, reactive.Avoidance(), use_dwa=False, **common)
    assert vx_vis > 0.0
    assert calls == [], "visual mode (use_dwa=False) must not invoke DWA"

    vx_place, _ = reactive.command(corridor, 0.0, 3.0, reactive.Avoidance(), use_dwa=True, **common)
    assert vx_place > 0.0
    assert len(calls) == 1, "place mode (use_dwa=True) should invoke DWA"


def test_dwa_doorway_with_opposite_corridor_wall_slows_smoothly_without_deadlock():
    """In fast mode (v_max=1.0), approaching a passable doorway with an opposite
    corridor wall 1.65 m ahead must slow smoothly through the doorway from both
    standstill (v_cur=0) and cruise speed (v_cur=0.9) instead of returning None."""
    pts = []
    for y in np.linspace(-2.0, -0.45, 30):
        pts.append((0.5, y))
    for y in np.linspace(0.45, 2.0, 30):
        pts.append((0.5, y))
    for y in np.linspace(-2.0, 2.0, 60):
        pts.append((1.65, y))
    obs = np.array(pts, dtype=np.float32)

    for v_cur in (0.0, 0.90):
        res = dwa.solve(
            obs, goal_yaw=0.25, goal_dist=2.0,
            v_cur=v_cur, w_cur=0.0, v_max=1.0, w_max=0.8,
            half_width=0.30, rear=0.56, stop_line=0.55,
        )
        assert res is not None, f"doorway deadlocked at v_cur={v_cur}"
        assert res.vx >= 0.15, f"expected forward doorway entry, got vx={res.vx}"
        if v_cur >= 0.85:
            assert res.vx <= 0.55, f"expected smooth speed step-down at doorway, got vx={res.vx}"
