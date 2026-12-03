"""Reproducible regressions for the 2026-12-03 09:31 Shanmao field test (50935a67)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.navi import policy, reactive, track


def test_person_torso_distance_filters_bimodal_upper_torso_foreground_bleed():
    """09:31 A6 (09:35:20..09:35:24): when foreground depth (~0.58 m) bleeds into the
    upper torso (20%-50%) making it strongly bimodal while torso p75 (~2.20 m) agrees
    with the lower body (50%-75%, ~2.24 m), report the person (~2.24 m).
    """
    dm = np.full((60, 80), 4.0)
    # Person box [0.65, 0.05, 0.80, 0.65] -> rows 3..39, cols 52..64
    dm[3:39, 52:64] = 2.24
    # Foreground bleed into part of upper torso (rows 10..17, leaving p75 at 2.24 m)
    dm[10:17, 52:64] = 0.58
    obj = {"name": "person", "bbox_norm": [0.65, 0.05, 0.80, 0.65]}
    assert policy.person_torso_distance(obj, {"map": dm}) == pytest.approx(2.24, abs=0.05)

    # Real close person (uniform ~0.53 m) still reports ~0.53 m.
    dm_close = np.full((60, 80), 4.0)
    dm_close[3:57, 24:56] = 0.53
    obj_close = {"name": "person", "bbox_norm": [0.30, 0.05, 0.70, 0.95]}
    assert policy.person_torso_distance(obj_close, {"map": dm_close}) == pytest.approx(0.53, abs=0.02)

    # Uniform cylinder/person with background wall (4.5 m) around it never jumps to wall.
    dm_bg = np.full((60, 80), 4.5)
    dm_bg[3:39, 55:61] = 1.50
    assert policy.person_torso_distance(obj, {"map": dm_bg}) == pytest.approx(1.50, abs=0.05)


def test_post_detour_unlock_brakes_forward_momentum_before_pivoting():
    """09:31 A3 (09:33:34.6): when detour edge clears while chassis still has forward
    speed (0.32 m/s), brake straight (vx=0, wz=0) before pivoting at standstill_wz.
    """
    state = reactive.Avoidance(side=0, edge=None, target_heading=0.8)
    pts = np.array([[2.0, 0.8], [2.0, -0.8]])
    vx1, wz1 = reactive.command(
        pts, 0.8, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.3, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=0.8,
        measured=(0.32, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx1 == 0.0 and wz1 == 0.0

    # Once chassis decelerates below 0.12 m/s, pivot proceeds normally.
    vx2, wz2 = reactive.command(
        pts, 0.8, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.3, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=0.8,
        measured=(0.05, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx2 == 0.0 and wz2 > 0.25


def test_centered_unique_hue_match_reacquires_past_stale_point_with_neutral_distractor():
    """09:31 A4 (09:34:25..09:34:38): when search_bearing has centered on a unique
    hue-matched person alongside a neutral humanoid robot after a long occlusion,
    reacquisition must not be blocked forever by a 20 s stale last_measured_point.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.))
    tr = track.Tracker()
    # Seed a previously confirmed green track that went lost 18 s ago at a stale point.
    tr._confirmed_hues["green"] = 5
    tr.last_measured_point = np.array([2.8, -5.6])
    tr._last_obs_stamp = 100.0
    tr._last_range_source = 100_000
    tr._last_scaled_width = 0.40
    tr.search_hint = track.SearchHint(stamp=118.0, yaw=0.0, width=0.16, border_turn=0.0, frames=3)

    dm = np.full((60, 80), 2.5)
    dets = {
        "timestamp": 118.2,
        "objects": [
            {"name": "person", "confidence": 0.90, "position": [0.02, 0.0],
             "bbox_norm": [0.42, 0.1, 0.58, 0.8], "color": "dim muted green"},
            {"name": "person", "confidence": 0.72, "position": [-0.30, 0.0],
             "bbox_norm": [0.22, 0.1, 0.36, 0.8], "color": "medium gray neutral"},
        ],
    }
    tr.step(detections=dets, depth={"map": dm, "source_ms": 118_200},
            target="person", config=cfg, ego=(0., 0., 0.), dt=0.1,
            reacquire_yaw=0.0, reacquire_hue="green")
    assert tr.track is not None
    assert tr.matched_object["color"] == "dim muted green"
