"""Reproducible regressions for the 2026-12-03 07:30 Shanmao field test (d0016c7b)."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.navi import policy, reactive, track
from plugins.navi.plugin import NaviPlugin


def test_detour_sides_does_not_treat_blind_wall_void_as_open_gap():
    """Action 3 (+4.4s) & Action 5 (+6.0s): solid left wall with zero returns beyond it
    must not be chosen as an unbounded passable gap over the open corridor on the right.
    """
    # Left angled wall at f=0.78, r in [-0.24, -0.19], plus open corridor returns on the right (r > 0, f > 1.5).
    wall = np.array([[0.78, -0.24], [0.78, -0.22], [0.78, -0.195], [1.05, -0.114]])
    corridor = np.column_stack((np.linspace(1.5, 4.0, 20), np.linspace(0.0, 2.0, 20)))
    points = np.vstack((wall, corridor))
    choices = reactive.detour_sides(points[:, 0], points[:, 1], 0.78, 0.46, view_tangent=0.96)
    left_choice = next(c for c in choices if c[0] == 1)
    assert left_choice[2] == 0.0, f"Blind void behind solid left wall reported gap={left_choice[2]}"


def test_recovery_brake_uses_ego_registered_obstacles_when_fixed_camera_spins():
    """Action 6 (+18.4s..+19.8s): while spinning during recovery search, a stale unregistered
    depth map may not show the obstacle in the front strip yet, while ego-registered obstacles do.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
                        obstacle_stop_m=0.60, reactive_intrinsics=(80, 62., 40.))
    state = policy.State(target="person")
    # Unregistered depth map is clear (2.0 m), but registered raw_obstacles has a box at (0.42, 0.05).
    depth = {"map": np.full((60, 80), 2.0), "source_ms": 1000}
    registered = np.array([[0.42, 0.05], [2.0, -0.5]])
    brake = policy._recovery_brake(depth, cfg, state, registered, use_body=False,
                                   stop_line=0.60, stamp=1000)
    assert brake is not None and brake.values == [0.] * 6


def test_lone_confirmed_person_reacquires_after_multi_second_occlusion_walk():
    """Action 1 (+25s) & Action 7 (+7s..+34s): after >1.2s out of view, a lone person with
    the already-confirmed hue walking 2m down the corridor must reacquire within confirm_hits,
    instead of staying lost forever due to coast frozen at max_coast_s=1.2s.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.),
                        half_fov_rad=0.80, confirm_hits=3, max_coast_s=1.2)
    tracker = track.Tracker()
    depth_near = {"map": np.full((60, 80), 1.0), "source_ms": 1000}

    def det_at(t, u=0.0, dist=1.0, hue="dim vivid green"):
        half_w = 0.15 / dist
        return {
            "timestamp": t,
            "objects": [{
                "name": "person",
                "position": [u, 0.0],
                "bbox_norm": [0.5 + u * 0.5 - half_w, 0.10, 0.5 + u * 0.5 + half_w, 0.90],
                "confidence": 0.91,
                "color": hue,
            }],
        }

    # Confirm user at ~1.0 m
    for i in range(4):
        t = 1.0 + i * 0.2
        depth_near["source_ms"] = int(t * 1000)
        tr = tracker.step(detections=det_at(t, dist=1.0), depth=depth_near, target="person", config=cfg,
                          ego=(0.0, 0.0, 0.0), dt=0.2)
    assert tr is not None and tr.observed

    # User occluded / robot turns away for 4.0 s -> track becomes lost
    for i in range(20):
        t = 2.0 + i * 0.2
        tracker.step(detections={"timestamp": t, "objects": []}, depth=depth_near, target="person",
                     config=cfg, ego=(0.0, 0.0, 0.0), dt=0.2)
    assert tracker.track is None or not tracker.track.observed

    # User reappears alone dead-center at 3.0 m (2.0 m farther than last_measured_point, same physical width)
    depth_far = {"map": np.full((60, 80), 3.0), "source_ms": 6000}
    for i in range(cfg.confirm_hits + 1):
        t = 6.2 + i * 0.2
        depth_far["source_ms"] = int(t * 1000)
        tr = tracker.step(detections=det_at(t, u=0.0, dist=3.0), depth=depth_far, target="person", config=cfg,
                          ego=(0.0, 0.0, 0.0), dt=0.2, reacquire_yaw=0.0, reacquire_hue="green")
    assert tr is not None and tr.observed


def test_observation_accepts_ego_registered_lidar_depth_between_500ms_and_800ms():
    """0730 LiDAR depth median interval is 538ms (61.5% > 500ms). With fresh odom
    ego-motion registration, depth up to 800ms old should stay valid instead of
    dropping into blind pauses; without fresh odom, >500ms must still be rejected.
    """
    card = NaviPlugin({}, None)
    card._config.reactive_experiment = True
    card._config.max_obs_age_ms = 500
    card._config.max_depth_age_ms = None
    now_ms = int(time.time() * 1000)
    card._set_depth_map(np.full((60, 80), 1.5, dtype=np.float32),
                        received_ms=now_ms - 650, source_ms=now_ms - 650)
    # Without fresh odom -> must be rejected as stale
    _, depth_no_odom, _ = card.observation()
    assert depth_no_odom is None

    # With fresh odom samples spanning the depth interval -> ego-registered depth stays valid
    for dt_ms in range(700, -1, -50):
        card._motion_samples.append((now_ms - dt_ms, (0.2, 0.0, 0.0)))
    card._odom = {"vx": 0.2, "vy": 0.0, "wz": 0.0}
    card._odom_ms = now_ms - 20
    _, depth_with_odom, _ = card.observation()
    assert depth_with_odom is not None and depth_with_odom.get("planar_delta") is not None
