"""Tests for corridornavi policy, odometry, deadband adoption, and safety invariants."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.corridornavi.odom import SegmentOdom, axis_of
from plugins.corridornavi.policy import (
    ARRIVED,
    FAILED,
    FOLLOWING,
    OBSTACLE_HOLD,
    SETTLING,
    TURNING,
    WAITING_SENSOR,
    Config,
    SegmentSpec,
    State,
    adopt_limits,
    step,
)
from plugins.corridornavi.wall import (
    CorridorObservation,
    FrontWallFit,
    ObstacleReading,
    WallFit,
)

# Real Shanghai 009 Unitree G1 loco_servo descriptor captured 2026-12-28.
G1_DESCRIPTOR = {
    "control_interface": "motus.control/1",
    "mode": "twist",
    "dof": 6,
    "joint_names": ["vx", "vy", "vz", "wx", "wy", "wz"],
    "limits": {
        "lower": [-0.5, -0.3, 0.0, 0.0, 0.0, -1.0],
        "upper": [0.6, 0.3, 0.0, 0.0, 0.0, 1.0],
    },
    "min_magnitude": [0.15, 0.15, 0.0, 0.0, 0.0, 0.25],
    "min_magnitude_moving": [0.10, 0.10, 0.0, 0.0, 0.0, 0.10],
    "rate": {"expected_hz": 10.0, "max_hz": 20.0, "watchdog_ms": 300, "max_obs_age_ms": 500},
    "footprint": {"half_width": 0.30, "half_length": 0.24, "height": 1.32},
}


def _obs(
    *,
    left_d: float | None = 0.90,
    left_ang: float = 0.0,
    left_beh: int = 0,
    right_d: float | None = 0.90,
    right_ang: float = 0.0,
    right_beh: int = 0,
    front_d: float | None = None,
    stop_pts: int = 0,
    slow_pts: int = 0,
    nearest_x: float | None = None,
) -> CorridorObservation:
    L = (
        WallFit("left", left_d, math.tan(left_ang), left_d / max(math.cos(left_ang), 0.1),
                left_ang, 500, 500, 3.0, left_beh, 0.01)
        if left_d is not None else None
    )
    R = (
        WallFit("right", right_d, math.tan(right_ang), -right_d / max(math.cos(right_ang), 0.1),
                right_ang, 500, 500, 3.0, right_beh, 0.01)
        if right_d is not None else None
    )
    F = FrontWallFit(front_d, 0.0, 300, 1.0) if front_d is not None else None
    obs = ObstacleReading(
        stop_pts=stop_pts,
        slow_pts=max(slow_pts, stop_pts),
        nearest_x_m=nearest_x,
        blocked_raw=stop_pts >= 35,
        slow_raw=max(slow_pts, stop_pts) >= 35,
    )
    width = (left_d + right_d) if (left_d is not None and right_d is not None) else None
    empty = np.empty((0, 2), dtype=np.float32)
    return CorridorObservation(L, R, F, obs, width, empty, empty)


def test_odom_none_is_not_zero_and_stationary_bias_suppressed():
    sample = {
        "schema": "motus.odom/1",
        "frame": "body",
        "twist": [None, 0.0, None, None, None, 0.005],
    }
    assert axis_of(sample, "vx") is None
    assert axis_of(sample, "vy") == 0.0
    assert axis_of(sample, "wz") == 0.005

    # Wrong frame must return None
    assert axis_of({**sample, "frame": "world"}, "vy") is None

    # Stationary gyro bias (< 0.01 rad/s) must not integrate phantom yaw
    integ = SegmentOdom(wz_stationary_deadband=0.01)
    for k in range(100):
        integ.update({"vx": 0.0, "vy": 0.0, "wz": 0.004}, stamp_ms=1000 + k * 100)
    assert integ.yaw_rad == 0.0
    assert integ.distance_m == 0.0


def test_adopt_limits_respects_g1_descriptor_and_deadband():
    cfg = Config(cruise_vx_mps=0.10, vx_max=0.90, wz_max=1.50, turn_rate_rad_s=0.15)
    notes = adopt_limits(cfg, G1_DESCRIPTOR)
    assert cfg.vx_max == 0.6
    assert cfg.wz_max == 1.0
    assert cfg.floor_vx == 0.15
    assert cfg.floor_vx_moving == 0.10
    assert cfg.floor_wz == 0.25
    assert cfg.floor_wz_moving == 0.10
    # Cruise & turn rates lifted above standing deadband
    assert cfg.cruise_vx_mps >= 0.15
    assert cfg.turn_rate_rad_s >= 0.25
    assert len(notes) >= 3


def test_closed_loop_corridor_convergence_and_no_reverse():
    # Start misaligned +12 deg LEFT and offset +0.35 m toward LEFT wall (L=0.55, R=1.25)
    cfg = Config(cruise_vx_mps=0.30)
    adopt_limits(cfg, G1_DESCRIPTOR)
    st = State()
    st.start_segments([SegmentSpec(action="follow_corridor", distance_m=6.0, wall_mode="center")], config=cfg)

    x, y, yaw = 0.0, 0.35, math.radians(12.0)
    dt = 0.1
    t_ms = 1000
    vx_meas, vy_meas, wz_meas = 0.0, 0.0, 0.0
    arrived = False

    for _ in range(300):
        # Perpendicular distances in a 1.80 m corridor (walls at y=+0.90 and y=-0.90)
        left_d = (0.90 - y) * math.cos(yaw)
        right_d = (0.90 + y) * math.cos(yaw)
        corridor = _obs(left_d=left_d, left_ang=-yaw, right_d=right_d, right_ang=-yaw)
        dec = step(
            corridor=corridor,
            odom={"vx": vx_meas, "vy": vy_meas, "wz": wz_meas},
            odom_stamp_ms=t_ms,
            aruco_markers=None,
            config=cfg,
            state=st,
            dt=dt,
        )
        t_ms += int(dt * 1000)
        if dec.status == ARRIVED:
            arrived = True
            assert dec.trigger == "distance"
            break
        assert dec.status == FOLLOWING
        assert dec.values is not None
        vx, vy, _, _, _, wz = dec.values
        # Hard safety invariant: NEVER reverse!
        assert vx >= 0.0
        # Simple kinematic rollout
        vx_meas, vy_meas, wz_meas = vx, vy, wz
        mid = yaw + 0.5 * wz * dt
        x += (math.cos(mid) * vx - math.sin(mid) * vy) * dt
        y += (math.sin(mid) * vx + math.cos(mid) * vy) * dt
        yaw += wz * dt

    assert arrived
    assert abs(y) < 0.08, f"expected centered near y=0, got y={y:.3f}"
    assert abs(math.degrees(yaw)) < 4.0, f"expected aligned near 0 deg, got {math.degrees(yaw):.2f}"
    assert 5.8 <= x <= 6.2


def test_obstacle_3frame_debounce_clear_and_timeout():
    cfg = Config(obstacle_confirm_frames=3, obstacle_clear_frames=5, obstacle_timeout_s=2.0)
    st = State()
    st.start_segments([SegmentSpec(distance_m=5.0, wall_mode="center")], config=cfg)

    t_ms = 1000
    # 2 blocked frames should NOT yet enter OBSTACLE_HOLD (immune to 1-2 frame glitches)
    for _ in range(2):
        dec = step(
            corridor=_obs(stop_pts=80, nearest_x=0.75),
            odom={"vx": 0.25, "vy": 0.0, "wz": 0.0},
            odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=0.1,
        )
        t_ms += 100
        assert dec.status == FOLLOWING

    # 3rd consecutive blocked frame enters OBSTACLE_HOLD with explicit zero brake
    dec = step(
        corridor=_obs(stop_pts=80, nearest_x=0.75),
        odom={"vx": 0.25, "vy": 0.0, "wz": 0.0},
        odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=0.1,
    )
    t_ms += 100
    assert dec.status == OBSTACLE_HOLD
    assert dec.values == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Subsequent holding tick emits None (watchdog silence)
    dec = step(
        corridor=_obs(stop_pts=80, nearest_x=0.75),
        odom={"vx": 0.0, "vy": 0.0, "wz": 0.0},
        odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=0.1,
    )
    t_ms += 100
    assert dec.status == OBSTACLE_HOLD and dec.values is None

    # 5 consecutive clear frames resume FOLLOWING
    for _ in range(5):
        dec = step(
            corridor=_obs(stop_pts=0),
            odom={"vx": 0.0, "vy": 0.0, "wz": 0.0},
            odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=0.1,
        )
        t_ms += 100
    assert dec.status == FOLLOWING

    # Prolonged block > obstacle_timeout_s fails cleanly
    for _ in range(30):
        dec = step(
            corridor=_obs(stop_pts=90, nearest_x=0.70),
            odom={"vx": 0.0, "vy": 0.0, "wz": 0.0},
            odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=0.1,
        )
        t_ms += 100
        if dec.status == FAILED:
            break
    assert dec.status == FAILED and dec.values is None


def test_window_gated_gap_ignores_early_doorway_and_triggers_in_window():
    cfg = Config(gap_confirm_frames=3)
    st = State()
    st.start_segments(
        [
            SegmentSpec(
                distance_m=10.0,
                wall_mode="left",
                stop_on_gap="right",
                gap_window_m=(4.5, 6.5),
                gap_threshold_m=2.0,
            )
        ],
        config=cfg,
    )
    t_ms = 1000
    # At s ~ 1.0 m (outside window), right doorway opens for 6 frames -> must NOT trigger!
    for _ in range(10):
        dec = step(
            corridor=_obs(left_d=0.90, right_d=None),
            odom={"vx": 0.5, "vy": 0.0, "wz": 0.0},
            odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=0.1,
        )
        t_ms += 100
        assert dec.status == FOLLOWING

    # Advance to s = 5.0 m (inside window), then right wall opens for 3 frames -> ARRIVED!
    for _ in range(85):
        dec = step(
            corridor=_obs(left_d=0.90, right_d=0.90),
            odom={"vx": 0.5, "vy": 0.0, "wz": 0.0},
            odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=0.1,
        )
        t_ms += 100
        assert dec.status == FOLLOWING

    for _ in range(4):
        dec = step(
            corridor=_obs(left_d=0.90, right_d=None),
            odom={"vx": 0.5, "vy": 0.0, "wz": 0.0},
            odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=0.1,
        )
        t_ms += 100
        if dec.status == ARRIVED:
            break
    assert dec.status == ARRIVED and dec.trigger == "gap_right"


def test_front_wall_anchor_precedes_obstacle_hold_and_runs_multi_segment_route():
    # Models Shanghai 38F P2 -> P3 (front wall at 0.95 m) -> +70 deg left turn -> P3 -> P4
    cfg = Config(segment_settle_s=0.2, front_wall_confirm_frames=2)
    adopt_limits(cfg, G1_DESCRIPTOR)
    st = State()
    st.start_segments(
        [
            SegmentSpec(
                action="follow_corridor",
                name="P2_to_P3",
                distance_m=3.0,
                wall_mode="center",
                stop_on_front_wall_m=0.95,
            ),
            SegmentSpec(action="turn_in_place", name="turn_P3", turn_deg=70.0),
            SegmentSpec(
                action="follow_corridor",
                name="P3_to_P4",
                distance_m=2.0,
                wall_mode="center",
            ),
        ],
        route_name="p2_to_p4_test",
        config=cfg,
    )

    t_ms = 1000
    dt = 0.1
    # Walk toward front wall (even with 500 obstacle points on the target wall at 1.15 -> 0.92 m!)
    for d_fw in [1.80, 1.50, 1.25, 1.10, 0.94, 0.92]:
        pts = 400 if d_fw <= 1.20 else 0
        dec = step(
            corridor=_obs(left_d=0.80, right_d=0.80, front_d=d_fw, stop_pts=pts, nearest_x=d_fw),
            odom={"vx": 0.30, "vy": 0.0, "wz": 0.0},
            odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=dt,
        )
        t_ms += 100
        if dec.status == SETTLING:
            assert dec.trigger == "front_wall"
            break
    assert dec.status == SETTLING and st.segment_index == 1

    # Settle ticks (0.2 s)
    for _ in range(3):
        dec = step(
            corridor=_obs(), odom={"vx": 0.0, "vy": 0.0, "wz": 0.0},
            odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=dt,
        )
        t_ms += 100

    # Turn +70 deg
    assert dec.status == TURNING
    wz_cmd = dec.values[5]
    assert wz_cmd > 0.0
    for _ in range(60):
        dec = step(
            corridor=_obs(), odom={"vx": 0.0, "vy": 0.0, "wz": wz_cmd},
            odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=dt,
        )
        t_ms += 100
        if dec.status == SETTLING:
            assert dec.trigger == "turn_complete"
            break
        wz_cmd = dec.values[5]
    assert dec.status == SETTLING and st.segment_index == 2

    # Settle then finish final 2.0 m leg
    for _ in range(90):
        dec = step(
            corridor=_obs(left_d=0.90, right_d=0.90),
            odom={"vx": 0.30, "vy": 0.0, "wz": 0.0},
            odom_stamp_ms=t_ms, aruco_markers=None, config=cfg, state=st, dt=dt,
        )
        t_ms += 100
        if dec.status == ARRIVED:
            break
    assert dec.status == ARRIVED and dec.trigger == "distance"


def test_fail_closed_on_missing_sensors_and_unmeasured_odom_and_stuck():
    cfg = Config(sensor_timeout_s=0.3, stuck_window_s=0.4)
    st = State()
    st.start_segments([SegmentSpec(distance_m=4.0, wall_mode="center")], config=cfg)

    # Missing odom -> WAITING_SENSOR with values=None, then FAILED after timeout
    for _ in range(2):
        dec = step(corridor=_obs(), odom=None, odom_stamp_ms=None,
                   aruco_markers=None, config=cfg, state=st, dt=0.1)
        assert dec.status == WAITING_SENSOR and dec.values is None
    dec = step(corridor=_obs(), odom=None, odom_stamp_ms=None,
               aruco_markers=None, config=cfg, state=st, dt=0.15)
    assert dec.status == FAILED and dec.values is None

    # Unmeasured vx=None -> immediate refusal (None != 0.0)
    st.start_segments([SegmentSpec(distance_m=4.0, wall_mode="center")], config=cfg)
    dec = step(corridor=_obs(), odom={"vx": None, "vy": 0.0, "wz": 0.0}, odom_stamp_ms=1000,
               aruco_markers=None, config=cfg, state=st, dt=0.1)
    assert dec.status == FAILED and "vx" in dec.reason

    # Stuck robot (commanding vx > 0 while measured vx == 0) -> FAILED after stuck_window_s
    st.start_segments([SegmentSpec(distance_m=4.0, wall_mode="center")], config=cfg)
    t_ms = 1000
    for _ in range(10):
        dec = step(corridor=_obs(), odom={"vx": 0.0, "vy": 0.0, "wz": 0.0}, odom_stamp_ms=t_ms,
                   aruco_markers=None, config=cfg, state=st, dt=0.1)
        t_ms += 100
        if dec.status == FAILED:
            break
    assert dec.status == FAILED and "卡死" in dec.reason


def test_auto_mode_picks_opaque_left_wall_over_glass_right():
    cfg = Config()
    st = State()
    st.start_segments([SegmentSpec(distance_m=5.0, wall_mode="auto", target_offset_m=0.90)], config=cfg)
    # Right side has heavy glass penetration (behind_pts=800 vs inliers=200 => ratio=4.0)
    # Left side is clean solid wall (behind_pts=10, dist=1.10 -> too far right -> steer LEFT +wz)
    corridor = _obs(left_d=1.10, left_ang=0.0, left_beh=10, right_d=0.60, right_ang=0.0, right_beh=800)
    dec = step(corridor=corridor, odom={"vx": 0.25, "vy": 0.0, "wz": 0.0},
               odom_stamp_ms=1000, aruco_markers=None, config=cfg, state=st, dt=0.1)
    assert dec.status == FOLLOWING
    assert "锁左墙" in dec.reason
    assert dec.values[5] > 0.0  # Steer LEFT toward left wall (target 0.90 vs actual 1.10)


def test_aruco_stop_anchor():
    cfg = Config(min_trigger_dist_m=0.2)
    st = State()
    st.start_segments([SegmentSpec(distance_m=10.0, wall_mode="center", stop_on_aruco_id=42, aruco_stop_m=1.2)], config=cfg)
    t_ms = 1000
    for _ in range(10):
        dec = step(
            corridor=_obs(), odom={"vx": 0.3, "vy": 0.0, "wz": 0.0},
            odom_stamp_ms=t_ms, aruco_markers=[{"id": 42, "distance_m": 2.5}],
            config=cfg, state=st, dt=0.1,
        )
        t_ms += 100
        assert dec.status == FOLLOWING
    dec = step(
        corridor=_obs(), odom={"vx": 0.3, "vy": 0.0, "wz": 0.0},
        odom_stamp_ms=t_ms, aruco_markers=[{"id": 42, "distance_m": 1.05}],
        config=cfg, state=st, dt=0.1,
    )
    assert dec.status == ARRIVED and dec.trigger == "aruco"
