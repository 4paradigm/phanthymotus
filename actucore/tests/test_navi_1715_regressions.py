"""Reproducible regressions for the 2026-12-03 17:15 Shanmao field test (7e559bf)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.navi import policy, reactive


def test_soft_reacquisition_waits_for_detour_and_turn_back_before_taking_over_bystander():
    """17:15 (17:16:54..17:17:03 & 17:17:34..17:17:42): while actively detouring around
    a box (avoid.edge set) or turning back toward the original person (|target_heading| >
    return_tolerance), soft reacquisition must NOT hijack onto a seated bystander visible
    on the detour side. Once the detour clears and turn-back finishes, soft reacquisition
    may proceed after reacquire_grace_s.
    """
    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.60, obstacle_stop_m=0.60, floor_wz=0.25,
        reactive_intrinsics=(80, 62., 40.), strict_person_identity=False,
        reacquire_grace_s=1.5,
    )
    state = policy.State(target="person")
    dm = np.full((60, 80), 2.5)

    # Confirm original green-shirt person straight ahead.
    for i in range(4):
        t = 1.0 + i * 0.2
        policy.step(
            detections={"timestamp": t, "objects": [
                {"name": "person", "confidence": 0.92, "position": [0.0, 0.0],
                 "bbox_norm": [0.40, 0.10, 0.60, 0.85], "color": "dim muted green"},
            ]},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.2,
        )
    assert state.tracker.track is not None and state.tracker.track.observed


    # Robot detours left (side=+1, edge set, target_heading=-0.9 pointing right to original).
    # Original person exits right edge; a seated bystander (neutral) sits in view on the left
    # for 3 full seconds (> reacquire_grace_s=1.5 s) while detouring.
    state.tracker.track = None
    state.reactive.side = 1
    state.reactive.edge = (0.8, -0.35)
    state.reactive.remaining = 1.0
    state.reactive.target_heading = -0.9
    state.reactive.last_target_yaw = -0.9
    state.reactive.target_hue = "green"

    bystander = {"name": "person", "confidence": 0.72, "position": [-0.25, 0.0],
                 "bbox_norm": [0.30, 0.30, 0.44, 0.55], "color": "bright gray neutral"}
    for i in range(15):
        t = 3.0 + i * 0.2
        policy.step(
            detections={"timestamp": t, "objects": [bystander]},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0.15, "vy": 0., "wz": 0.15}, config=cfg, state=state, dt=0.2,
        )
    assert state.tracker.track is None, "Must not lock onto bystander during active detour"

    # Even after edge clears, while still turning back (|target_heading| > return_tolerance),
    # soft reacquisition must still wait for the turn-back to finish.
    state.reactive.edge = None
    state.reactive.side = 0
    state.reactive.target_heading = -0.8
    for i in range(10):
        t = 7.0 + i * 0.2
        policy.step(
            detections={"timestamp": t, "objects": [bystander]},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.2,
        )
    assert state.tracker.track is None, "Must not lock onto bystander before turn-back completes"

    # Once turn-back has finished (target_heading within tolerance) and original is still
    # absent for >= reacquire_grace_s, soft reacquisition may confirm a visible person.
    state.tracker.last_measured_point = np.array([2.0, 0.0])
    state.reactive.target_heading = 0.0
    for i in range(12):
        t = 10.0 + i * 0.2
        policy.step(
            detections={"timestamp": t, "objects": [bystander]},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.2,
        )
    assert state.tracker.track is not None and state.tracker.track.observed


def test_short_box_measures_flank_clear_depth_during_approach():
    """Allow clear_flank_section to measure the true depth of a short box while
    approaching (flank_clearance > 0) before the back edge exits camera FOV.
    """
    mount = np.array([[0., 0., 1., 0.215], [-1., 0., 0., 0.], [0., -1., 0., 0.35], [0., 0., 0., 1.]])
    intr = (80, 62., 40.)
    vintr = (60, 62., 30.)
    # Open 4.0 m background; short box spans x=1.0..1.35 m on left (y > 0)
    dm = np.full((60, 80), 4.0)
    state = reactive.Avoidance(side=-1, edge=(1.0, 0.12), axis=0.0, edge_offset=0.32,
                               obstacle_depth=0.30, target_heading=0.0)
    pts = np.array([[1.0, -0.12], [1.2, -0.12], [1.35, -0.12]])
    reactive.command(
        pts, 0.0, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.75, measured=(0.20, 0., 0.), dt=0.1, forward_stop=0.60,
        flank_view=(dm, mount, intr, vintr, None),
    )
    assert state.flank_clear_depth is not None and state.flank_clear_depth <= 0.50


def test_post_detour_turn_back_is_responsive():
    """Once detour edge clears and chassis has braked, post-detour turn-back uses
    boosted proportional gain (1.5x yaw_gain) within yaw_limit.
    """
    state = reactive.Avoidance(side=0, edge=None, target_heading=0.50)
    pts = np.array([[2.0, 0.8], [2.0, -0.8]])
    vx, wz = reactive.command(
        pts, 0.50, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.3, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=0.75,
        measured=(0.02, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx == 0.0
    assert wz >= 0.55
