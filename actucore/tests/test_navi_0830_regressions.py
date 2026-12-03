"""Reproducible regressions for the 2026-12-03 08:30 Shanmao field test (ba75dfc4)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.navi import policy, reactive


def test_close_confirmed_person_excluded_from_detour_steering():
    """08:30 A01 (08:31:59..08:32:01): when the confirmed user stands directly ahead
    while a prior detour edge is still latched, goal_surface must still exclude the
    user's torso from steering obstacles (while preserving the 0.60 m forward brake),
    preventing strong obstacle-avoidance spin away from the user.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
                        stop_distance_m=0.60, stop_tolerance_m=0.05, obstacle_stop_m=0.60,
                        reactive_intrinsics=(80, 62., 40.))
    state = policy.State(target="person")

    def det_at(t):
        return {
            "timestamp": t,
            "objects": [{
                "name": "person",
                "position": [0.0, 0.0],
                "bbox_norm": [0.25, 0.05, 0.75, 0.95],
                "confidence": 0.92,
                "color": "dim vivid green",
            }],
        }

    # Confirm user at 1.2 m first
    for i in range(4):
        t = 1.0 + i * 0.2
        policy.step(detections=det_at(t),
                    depth={"map": np.full((60, 80), 1.2), "source_ms": int(t * 1000)},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.2)
    assert state.tracker.track and state.tracker.track.observed

    # User is now 0.45 m in front of the camera (corridor background at 3.0 m) while an old
    # detour edge is still latched. Forward braking at 0.60 m is preserved (vx == 0),
    # and goal_surface excludes the person's torso so reactive.command does not latch
    # the person as a new front obstacle face or spin hard away.
    state.reactive.side = -1
    state.reactive.edge = (0.75, 0.35)
    state.reactive.target_heading = 0.0
    frame = np.full((60, 80), 3.0)
    frame[3:57, 20:60] = 0.45
    decision = policy.step(detections=det_at(2.0),
                           depth={"map": frame, "source_ms": 2000},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.2)
    assert decision.values is not None
    assert decision.values[0] == 0.0
    # When only the confirmed user is inside the 0.60 m front stop line, hold stationary
    # without spinning away toward an old detour edge.
    assert decision.values[5] == 0.0


def test_corridor_forward_steering_suppresses_small_sign_reversal_chatter():
    """08:30 A01 (08:31:49..08:31:56): while driving forward in an open corridor (no
    detour edge or doorway opening), small depth-frame repulsion jitter (< 0.14 rad)
    must not repeatedly flip steering sign back and forth.
    """
    state = reactive.Avoidance()
    # Left-leaning open corridor drive establishes positive last_wz
    pts_left = np.array([[1.6, 0.55], [1.6, -0.65]])
    vx1, wz1 = reactive.command(
        pts_left, 0.12, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.55, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.8, measured=(0.50, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx1 > 0. and wz1 > 0.

    # Next depth frame has a slightly closer left wall (r=-0.35) nudging repulsion slightly
    # opposite to target_yaw (+0.12 -> net heading ~ -0.08): must not flip steering sign.
    pts_jitter = np.array([[1.6, 0.65], [1.6, -0.35]])
    vx2, wz2 = reactive.command(
        pts_jitter, 0.12, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.55, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.8, measured=(0.50, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx2 > 0. and wz2 == 0.

    # A genuine larger opposite turn (e.g. target/wall at -0.25 rad) still turns immediately.
    vx3, wz3 = reactive.command(
        pts_jitter, -0.25, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.55, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.8, measured=(0.50, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx3 > 0. and wz3 < 0.


def test_recheck_detour_gap_switches_to_open_opposite_side_when_blocked_edge_vanishes():
    """08:30 A01 (08:32:06..08:32:14): when a latched blocked_edge no longer matches
    same_edge and gap_visible_beyond fails on the original side, a stationary chassis
    must still switch to the opposite side if it has a measured >= 2*width opening,
    while staying stopped if both sides are blocked.
    """
    state = reactive.Avoidance(side=-1, edge=(0.75, 0.30), blocked_edge=(0.75, -0.13),
                               axis=0.0, target_heading=0.0, edge_offset=0.32)
    # Right side (-1) is blocked at gate=0.75; left side (+1) has a measured 0.55 m opening within FOV.
    right_blocker = np.column_stack((np.full(10, 0.75), np.linspace(-0.05, 0.45, 10)))
    left_wall = np.column_stack((np.full(5, 0.75), np.linspace(-0.70, -0.60, 5)))
    points = np.vstack((right_blocker, left_wall))
    ok = reactive.recheck_detour_gap(
        points[:, 0], points[:, 1], points, (0.0, 0.0), state,
        body_length=0.46, width=0.22, margin=0.02, view_tangent=0.96,
        aligned=True, velocity=(0.0, 0.0, 0.0),
    )
    assert ok is True
    assert state.side == 1
    assert state.blocked_edge is None

    # When both sides are genuinely blocked (< 2*width), must stay stopped with blocked_edge latched.
    narrow_state = reactive.Avoidance(side=-1, edge=(0.75, 0.30), blocked_edge=(0.75, -0.13),
                                      axis=0.0, target_heading=0.0, edge_offset=0.32)
    narrow_left_wall = np.column_stack((np.full(5, 0.75), np.linspace(-0.45, -0.35, 5)))
    narrow_points = np.vstack((right_blocker, narrow_left_wall))
    ok_narrow = reactive.recheck_detour_gap(
        narrow_points[:, 0], narrow_points[:, 1], narrow_points, (0.0, 0.0), narrow_state,
        body_length=0.46, width=0.22, margin=0.02, view_tangent=0.96,
        aligned=True, velocity=(0.0, 0.0, 0.0),
    )
    assert ok_narrow is False
    assert narrow_state.side == -1
    assert narrow_state.blocked_edge is not None
