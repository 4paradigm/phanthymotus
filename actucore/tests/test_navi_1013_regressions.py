"""Reproducible regressions for the 2026-12-03 10:13 Shanmao field test and soft-preference reacquisition."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.navi import policy, track


def test_strict_mode_neutral_fallback_does_not_lock_onto_bystander_when_multiple_people_visible():
    """10:13 A4 (10:17:47.5..10:17:48.5) under strict_person_identity=True: when a lost
    chromatic track sees two people in view, the neutral fallback must NOT confirm the
    seated white-shirt bystander.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(640, 380., 320.),
                        strict_person_identity=True)
    tr = track.Tracker()
    tr._confirmed_hues["green"] = 6
    tr.last_measured_point = np.array([1.72, 0.55])
    tr._last_obs_stamp = 100.0
    tr._last_range_source = 100_000
    tr._last_scaled_width = 0.24

    dm = np.full((360, 640), 3.0)
    dm[75:200, 100:196] = 1.72
    dm[0:355, 220:415] = 0.65

    for i in range(4):
        t = 110.0 + i * 0.25
        dets = {
            "timestamp": t,
            "objects": [
                {"name": "person", "confidence": 0.90, "position": [0.0, 0.0],
                 "bbox_norm": [228 / 640, 0.0, 413 / 640, 332 / 360], "color": "dim muted lime"},
                {"name": "person", "confidence": 0.78, "position": [-0.54, 0.0],
                 "bbox_norm": [103 / 640, 78 / 360, 194 / 640, 196 / 360], "color": "bright gray neutral"},
            ],
        }
        tr.step(detections=dets, depth={"map": dm, "source_ms": int(t * 1000)},
                target="person", config=cfg, ego=(0., 0., 0.), dt=0.25,
                reacquire_yaw=0.31, reacquire_hue="green")

    assert tr.track is None


def test_soft_reacquisition_prefers_close_pants_only_foreground_person_over_seated_bystander():
    """Default mode (strict_person_identity=False): after reacquire_grace_s (1.5 s),
    a close foreground standing person whose shirt is clipped above the frame (only black
    pants visible, 'dark gray neutral') is confirmed instead of staying lost or locking
    onto a farther seated white-shirt bystander ('bright gray neutral').
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(640, 380., 320.),
                        strict_person_identity=False, reacquire_grace_s=1.5)
    tr = track.Tracker()
    tr._confirmed_hues["green"] = 6
    tr.last_measured_point = np.array([1.72, 0.55])
    tr._last_obs_stamp = 100.0
    tr._last_range_source = 100_000
    tr._last_scaled_width = 0.24
    tr._lost_for_s = 2.0

    dm = np.full((360, 640), 3.0)
    dm[75:200, 100:196] = 1.72
    dm[0:360, 210:420] = 0.62

    for i in range(cfg.confirm_hits):
        t = 110.0 + i * 0.25
        dets = {
            "timestamp": t,
            "objects": [
                {"name": "person", "confidence": 0.89, "position": [0.0, 0.0],
                 "bbox_norm": [210 / 640, 0.0, 420 / 640, 1.0], "color": "dark gray neutral"},
                {"name": "person", "confidence": 0.78, "position": [-0.54, 0.0],
                 "bbox_norm": [103 / 640, 78 / 360, 194 / 640, 196 / 360], "color": "bright gray neutral"},
            ],
        }
        tr.step(detections=dets, depth={"map": dm, "source_ms": int(t * 1000)},
                target="person", config=cfg, ego=(0., 0., 0.), dt=0.25,
                reacquire_yaw=0.31, reacquire_hue="green")

    assert tr.track is not None and tr.track.observed
    assert tr.matched_object["color"] == "dark gray neutral"
    assert tr.track.range_m < 1.0


def test_soft_reacquisition_recovers_after_lighting_hue_shift_and_stale_point():
    """Default mode (strict_person_identity=False): recovers cleanly when lighting shifts
    a jacket from yellow to green (08:30 A11) or when last_measured_point is stale (09:31 A4).
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.),
                        strict_person_identity=False, reacquire_grace_s=1.5)
    tr = track.Tracker()
    tr._confirmed_hues["yellow"] = 5
    tr.last_measured_point = np.array([2.8, -5.6])
    tr._last_obs_stamp = 100.0
    tr._last_range_source = 100_000
    tr._lost_for_s = 2.0

    dm = np.full((60, 80), 2.4)
    for i in range(cfg.confirm_hits):
        t = 118.0 + i * 0.25
        dets = {
            "timestamp": t,
            "objects": [
                {"name": "person", "confidence": 0.90, "position": [0.02, 0.0],
                 "bbox_norm": [0.42, 0.1, 0.58, 0.85], "color": "dark muted green"},
            ],
        }
        tr.step(detections=dets, depth={"map": dm, "source_ms": int(t * 1000)},
                target="person", config=cfg, ego=(0., 0., 0.), dt=0.25,
                reacquire_yaw=0.0, reacquire_hue="yellow")

    assert tr.track is not None and tr.track.observed
    assert tr.track.hue == "green"


def test_obstacle_depth_does_not_swallow_disconnected_furniture_behind_box():
    """10:13 A4/A1: a disconnected table leg > 0.15 m behind a short cardboard box along
    the same flank line must not inflate state.obstacle_depth.
    """
    from plugins.navi import reactive
    state = reactive.Avoidance(side=-1, edge=(0.50, 0.30), axis=0.0, edge_offset=0.32,
                               obstacle_depth=0.25, target_heading=0.0)
    # Continuous box flank [0.50..0.75] + disconnected table leg at [1.10..1.20] (> 0.15 m gap)
    pts = np.array([[0.50, -0.30], [0.62, -0.30], [0.75, -0.30],
                    [1.10, -0.30], [1.20, -0.30]])
    reactive.command(
        pts, 0.0, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.8, measured=(0.20, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert state.obstacle_depth <= 0.30


def test_corridor_repulsion_ignores_single_noisy_depth_column():
    """Single-column depth glint on one side of a clear corridor must not swing steering."""
    from plugins.navi import reactive
    state = reactive.Avoidance()
    # 3 normal wall points at r=±0.65, plus 1 single noisy glint at r=-0.28
    pts = np.array([[1.6, 0.65], [1.7, 0.65], [1.8, 0.65],
                    [1.6, -0.65], [1.7, -0.65], [1.5, -0.28]])
    vx, wz = reactive.command(
        pts, 0.0, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.50, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.8, measured=(0.45, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx > 0. and wz == 0.0


def test_soft_reacquisition_prefers_moving_human_over_static_humanoid_robot():
    """With equal distance and confidence, a walking human gets the motion bonus over
    a stationary humanoid robot labeled 'person'.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.),
                        strict_person_identity=False, reacquire_grace_s=1.5)
    tr = track.Tracker()
    tr._confirmed_hues["blue"] = 5
    tr.last_measured_point = np.array([4.0, -3.0])
    tr._last_obs_stamp = 100.0
    tr._last_range_source = 100_000
    tr._lost_for_s = 2.0

    dm = np.full((60, 80), 2.0)
    # Frame 1: seeds _prev_people (humanoid static at x=-0.10, human at x=+0.30)
    tr.step(
        detections={"timestamp": 110.0, "objects": [
            {"name": "person", "confidence": 0.85, "position": [-0.10, 0.0],
             "bbox_norm": [0.38, 0.1, 0.52, 0.85], "color": "medium gray neutral"},
            {"name": "person", "confidence": 0.85, "position": [0.30, 0.0],
             "bbox_norm": [0.58, 0.1, 0.72, 0.85], "color": "dark muted red"},
        ]},
        depth={"map": dm, "source_ms": 110_000}, target="person", config=cfg,
        ego=(0., 0., 0.), dt=0.25, reacquire_yaw=0.0, reacquire_hue="blue",
    )
    # Frame 2..4: humanoid stays still, human walks laterally (+0.15 m per step)
    for i in range(1, cfg.confirm_hits + 1):
        t = 110.0 + i * 0.25
        pos_x = 0.30 - i * 0.08
        tr.step(
            detections={"timestamp": t, "objects": [
                {"name": "person", "confidence": 0.85, "position": [-0.10, 0.0],
                 "bbox_norm": [0.38, 0.1, 0.52, 0.85], "color": "medium gray neutral"},
                {"name": "person", "confidence": 0.85, "position": [pos_x, 0.0],
                 "bbox_norm": [0.45 + pos_x * 0.5, 0.1, 0.59 + pos_x * 0.5, 0.85], "color": "dark muted red"},
            ]},
            depth={"map": dm, "source_ms": int(t * 1000)}, target="person", config=cfg,
            ego=(0., 0., 0.), dt=0.25, reacquire_yaw=0.0, reacquire_hue="blue",
        )
    assert tr.track is not None and tr.track.observed
    assert tr.matched_object["color"] == "dark muted red"


def test_stale_depth_age_caps_angular_velocity():
    """When depth age exceeds 450 ms, cap angular velocity to <= 0.55 rad/s."""
    cfg = policy.Config(reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
                        stop_distance_m=0.60, obstacle_stop_m=0.60, wz_max=1.0, floor_wz=0.25,
                        reactive_intrinsics=(80, 62., 40.))
    state = policy.State(target="person")
    state.reactive.target_heading = 0.9
    state.reactive.edge = None
    dm = np.full((60, 80), 3.0)
    d_fresh = policy.step(detections={"timestamp": 1.0, "objects": []},
                          depth={"map": dm, "source_ms": 1000, "age_ms": 150},
                          odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)
    d_stale = policy.step(detections={"timestamp": 1.1, "objects": []},
                          depth={"map": dm, "source_ms": 1000, "age_ms": 600},
                          odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)
    assert d_fresh.values is not None and abs(d_fresh.values[5]) > 0.55
    assert d_stale.values is not None and abs(d_stale.values[5]) <= 0.55 + 1e-6
