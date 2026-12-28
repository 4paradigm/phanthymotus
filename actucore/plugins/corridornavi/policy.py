"""SLAM-free corridor wall-following, turning, and multi-segment route policy.

Pure ROS-free state machine and control law: one observation in, one decision
out. Every safety invariant is enforced and unit-tested here:

* **No reverse**: ``vx >= 0.0`` always (no blind backing up).
* **Fail-closed on stale/missing sensors**: missing LiDAR or odometry returns
  ``values=None`` so the downstream driver watchdog halts the chassis.
* **Three-frame debounced obstacle hold**: stops immediately with one explicit
  zero twist, then stays silent until clear for 5 consecutive frames or fails
  cleanly after ``obstacle_timeout_s``.
* **Bipedal deadband hysteresis (`Gate`)**: adopts downstream ``min_magnitude``
  and ``min_magnitude_moving`` so legged bases steer smoothly without hunting.
* **Natural anchors**: distance target, window-gated lateral gap, perpendicular
  front wall (``stop_on_front_wall_m``), and optional ArUco tag stop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .odom import SegmentOdom
from .wall import CorridorObservation, WallFit

# Decision statuses
IDLE = "idle"
FOLLOWING = "following"
TURNING = "turning"
SETTLING = "settling"
OBSTACLE_HOLD = "obstacle_hold"
WAITING_SENSOR = "waiting_sensor"
ARRIVED = "arrived"
FAILED = "failed"
CANCELLED = "cancelled"

WALL_MODES = ("auto", "center", "left", "right")
GAP_MODES = ("none", "left", "right")
SEGMENT_ACTIONS = ("follow_corridor", "turn_in_place")


@dataclass
class Gate:
    """Hysteretic switch for one velocity axis to avoid deadband chattering."""

    active: bool = False

    def apply(
        self,
        raw: float,
        *,
        on_threshold: float,
        off_threshold: float,
        floor: float,
        ceiling: float,
    ) -> float:
        mag = abs(raw)
        if not self.active:
            if mag >= on_threshold:
                self.active = True
        else:
            if mag <= off_threshold:
                self.active = False
        if not self.active or ceiling <= 0.0:
            return 0.0
        lifted = max(mag, floor)
        clamped = min(lifted, ceiling)
        return math.copysign(clamped, raw)

    def reset(self) -> None:
        self.active = False


@dataclass
class SegmentSpec:
    """One executable leg in a corridor route."""

    action: str = "follow_corridor"          # "follow_corridor" | "turn_in_place"
    name: str = ""
    # follow_corridor fields
    distance_m: float = 3.0
    wall_mode: str = "auto"                  # "auto" | "center" | "left" | "right"
    target_offset_m: float | None = None     # desired dist to tracked wall (single-side)
    speed_mps: float | None = None           # overrides config.cruise_vx_mps if set
    stop_on_gap: str = "none"                # "none" | "left" | "right"
    gap_window_m: tuple[float, float] | None = None
    gap_threshold_m: float = 2.0
    stop_on_front_wall_m: float | None = None
    stop_on_aruco_id: int | None = None
    aruco_stop_m: float = 1.2
    # turn_in_place fields
    turn_deg: float = 0.0
    turn_rate_rad_s: float | None = None

    def validate(self) -> None:
        if self.action not in SEGMENT_ACTIONS:
            raise ValueError(f"unsupported segment action: {self.action!r}")
        if self.action == "follow_corridor":
            if self.wall_mode not in WALL_MODES:
                raise ValueError(f"unsupported wall_mode: {self.wall_mode!r}")
            if self.stop_on_gap not in GAP_MODES:
                raise ValueError(f"unsupported stop_on_gap: {self.stop_on_gap!r}")
            if not math.isfinite(self.distance_m) or self.distance_m <= 0.0:
                raise ValueError("distance_m must be finite and > 0")
            if self.target_offset_m is not None and (
                not math.isfinite(self.target_offset_m)
                or not (0.45 <= self.target_offset_m <= 2.2)
            ):
                raise ValueError("target_offset_m must be within [0.45, 2.2] m")
            if self.speed_mps is not None and (
                not math.isfinite(self.speed_mps) or self.speed_mps <= 0.0
            ):
                raise ValueError("speed_mps must be finite and > 0")
            if self.gap_window_m is not None and (
                len(self.gap_window_m) != 2
                or not all(math.isfinite(v) for v in self.gap_window_m)
                or self.gap_window_m[0] < 0.0
                or self.gap_window_m[1] <= self.gap_window_m[0]
            ):
                raise ValueError("gap_window_m must be [min_m, max_m] with 0 <= min < max")
            if self.stop_on_front_wall_m is not None and (
                not math.isfinite(self.stop_on_front_wall_m)
                or not (0.50 <= self.stop_on_front_wall_m <= 3.0)
            ):
                raise ValueError("stop_on_front_wall_m must be within [0.50, 3.0] m")
        else:
            if not math.isfinite(self.turn_deg) or abs(self.turn_deg) < 1.0 or abs(self.turn_deg) > 360.0:
                raise ValueError("turn_deg must be finite with 1 <= |turn_deg| <= 360")
            if self.turn_rate_rad_s is not None and (
                not math.isfinite(self.turn_rate_rad_s) or self.turn_rate_rad_s <= 0.0
            ):
                raise ValueError("turn_rate_rad_s must be finite and > 0")

    def to_dict(self) -> dict:
        out: dict = {"action": self.action}
        if self.name:
            out["name"] = self.name
        if self.action == "follow_corridor":
            out["distance_m"] = self.distance_m
            out["wall_mode"] = self.wall_mode
            if self.target_offset_m is not None:
                out["target_offset_m"] = self.target_offset_m
            if self.speed_mps is not None:
                out["speed_mps"] = self.speed_mps
            if self.stop_on_gap != "none":
                out["stop_on_gap"] = self.stop_on_gap
                if self.gap_window_m is not None:
                    out["gap_window_m"] = list(self.gap_window_m)
                out["gap_threshold_m"] = self.gap_threshold_m
            if self.stop_on_front_wall_m is not None:
                out["stop_on_front_wall_m"] = self.stop_on_front_wall_m
            if self.stop_on_aruco_id is not None:
                out["stop_on_aruco_id"] = self.stop_on_aruco_id
                out["aruco_stop_m"] = self.aruco_stop_m
        else:
            out["turn_deg"] = self.turn_deg
            if self.turn_rate_rad_s is not None:
                out["turn_rate_rad_s"] = self.turn_rate_rad_s
        return out

    @classmethod
    def from_dict(cls, raw: dict) -> SegmentSpec:
        if not isinstance(raw, dict):
            raise TypeError("segment must be a JSON object")
        gap_win = raw.get("gap_window_m")
        if gap_win is not None:
            if not isinstance(gap_win, (list, tuple)) or len(gap_win) != 2:
                raise ValueError("gap_window_m must be a 2-element list [min_m, max_m]")
            gap_win = (float(gap_win[0]), float(gap_win[1]))
        spec = cls(
            action=str(raw.get("action") or "follow_corridor").strip(),
            name=str(raw.get("name") or "").strip(),
            distance_m=float(raw.get("distance_m", 3.0)),
            wall_mode=str(raw.get("wall_mode") or "auto").strip(),
            target_offset_m=(
                float(raw["target_offset_m"])
                if raw.get("target_offset_m") is not None else None
            ),
            speed_mps=(
                float(raw["speed_mps"])
                if raw.get("speed_mps") is not None else None
            ),
            stop_on_gap=str(raw.get("stop_on_gap") or "none").strip(),
            gap_window_m=gap_win,
            gap_threshold_m=float(raw.get("gap_threshold_m", 2.0)),
            stop_on_front_wall_m=(
                float(raw["stop_on_front_wall_m"])
                if raw.get("stop_on_front_wall_m") is not None else None
            ),
            stop_on_aruco_id=(
                int(raw["stop_on_aruco_id"])
                if raw.get("stop_on_aruco_id") is not None else None
            ),
            aruco_stop_m=float(raw.get("aruco_stop_m", 1.2)),
            turn_deg=float(raw.get("turn_deg", 0.0)),
            turn_rate_rad_s=(
                float(raw["turn_rate_rad_s"])
                if raw.get("turn_rate_rad_s") is not None else None
            ),
        )
        spec.validate()
        return spec


@dataclass
class Config:
    """Tunable corridor navigation parameters + adopted chassis limits.

    ``cloud_frame_preset`` defaults to empty ``""`` (fail-closed) so a new
    robot model never silently inherits G1's inverted-Z transform unless
    explicitly selected or declared via ``motus.scan/1``.
    """

    # Point cloud & geometry (Z bands calibrated on 2026-12-28 Shanghai 009 G1
    # 40 m recording: lidar height 1.12 m above floor, fast-walk floor roll -0.66 m).
    cloud_frame_preset: str = ""
    wall_z_min_m: float = -0.65            # [estimated] G1 baseline: 0.47 m above -1.12 m floor
    wall_z_max_m: float = 0.25             # [estimated] G1 baseline: 1.37 m above floor
    self_radius_m: float = 0.30            # [estimated] torso/lidar radial self-filter
    obs_z_min_m: float = -0.62             # [measured: G1-009] above -0.66 m fast-walk floor roll
    obs_z_max_m: float = 0.15              # [estimated] torso/shoulder upper bound
    obstacle_stop_m: float = 0.95          # [estimated] forward stop margin
    obstacle_slow_m: float = 1.35          # [estimated] begin slowing
    obstacle_half_width_m: float = 0.32    # [derived] adopts footprint.half_width + 0.02 at start
    wall_exclusion_m: float = 0.14         # [estimated] excludes fitted side-wall points
    obstacle_min_points: int = 35          # [estimated] tuned for 0 false holds on 009 20 m replay
    obstacle_confirm_frames: int = 3       # [estimated] 0.3 s @ 10 Hz debounce
    obstacle_clear_frames: int = 5         # [estimated] 0.5 s clear before resume

    # Wall-following control gains
    cruise_vx_mps: float = 0.30            # [estimated] conservative humanoid cruise
    vx_max: float = 0.45
    vy_max: float = 0.15
    wz_max: float = 0.65
    turn_rate_rad_s: float = 0.40
    use_lateral: bool = False              # [default] steer-only for natural bipedal gait
    k_yaw_heading: float = 1.2             # rad/s per rad wall angle error
    k_yaw_lateral: float = 0.75            # rad/s per m lateral offset error
    k_vy_lateral: float = 0.35             # m/s per m lateral offset (when enabled)
    lateral_deadband_m: float = 0.12
    k_turn: float = 1.1                    # rad/s per rad remaining turn angle
    default_wall_offset_m: float = 0.85    # [estimated] fallback single-wall target distance
    min_wall_clearance_m: float = 0.50     # hard safety clamp on target offset
    slow_down_dist_m: float = 0.80         # begin decelerating before leg end
    dist_tolerance_m: float = 0.05
    turn_tolerance_rad: float = 0.05       # ~2.9 deg
    segment_settle_s: float = 0.30         # brief pause between route legs

    # Anchor & fault timeouts
    gap_confirm_frames: int = 4            # 0.4 s @ 10 Hz
    front_wall_confirm_frames: int = 2     # 0.2 s @ 10 Hz
    min_trigger_dist_m: float = 0.30       # ignore premature anchor right at start
    wall_lost_timeout_s: float = 2.5
    obstacle_timeout_s: float = 20.0
    sensor_timeout_s: float = 5.0
    max_obs_age_ms: int = 500              # [default] aligned with navi max_obs_age_ms
    stuck_window_s: float = 3.5
    stuck_speed_ratio: float = 0.20

    # Odometry calibration (G1-009 40 m bag measured path ratio 1.0003, static bias +0.02 deg/s)
    odom_scale: float = 1.0                # [default] unity nominal scale
    wz_stationary_deadband: float = 0.01   # [estimated] above G1-009 measured 0.00035 rad/s bias

    # Adopted from downstream driver `control_interface` at start (not user-edited)
    floor_vx: float = 0.0
    floor_vy: float = 0.0
    floor_wz: float = 0.0
    floor_vx_moving: float = 0.0
    floor_vy_moving: float = 0.0
    floor_wz_moving: float = 0.0
    chassis_half_width_m: float = 0.30


def estimate_route_duration_s(segments: list[SegmentSpec], config: Config) -> float:
    """Rough lower-bound travel time for warning when a route nears ACP timeout."""
    total = 0.0
    for seg in segments:
        if seg.action == "follow_corridor":
            spd = min(
                seg.speed_mps if seg.speed_mps is not None else config.cruise_vx_mps,
                max(config.vx_max, 0.05),
            )
            total += seg.distance_m / max(spd, 0.05)
        else:
            rate = min(
                seg.turn_rate_rad_s if seg.turn_rate_rad_s is not None else config.turn_rate_rad_s,
                max(config.wz_max, 0.1),
            )
            total += math.radians(abs(seg.turn_deg)) / max(rate, 0.1) + 1.0
        total += config.segment_settle_s
    return round(total, 1)


def adopt_limits(config: Config, descriptor: dict | None) -> list[str]:
    """Clamp/lift policy limits to match downstream `motus.control/1` descriptor.

    Returns human-readable degradation/adaptation notes surfaced in `info()`.
    """
    notes: list[str] = []
    if not isinstance(descriptor, dict) or not descriptor:
        return notes

    limits = descriptor.get("limits") or {}
    lower = limits.get("lower") or []
    upper = limits.get("upper") or []
    if len(upper) >= 6 and len(lower) >= 6:
        drv_vx = max(0.0, float(upper[0]))
        drv_vy = max(0.0, min(abs(float(lower[1])), abs(float(upper[1]))))
        drv_wz = max(0.0, min(abs(float(lower[5])), abs(float(upper[5]))))
        if drv_vx < config.vx_max:
            notes.append(f"vx_max 已按底盘上限收紧：{config.vx_max:g} -> {drv_vx:g} m/s")
            config.vx_max = drv_vx
        config.cruise_vx_mps = min(config.cruise_vx_mps, config.vx_max)
        if drv_vy == 0.0 and config.use_lateral:
            notes.append("下游底盘不支持横移（vy=0），已自动关闭 use_lateral")
            config.use_lateral = False
        config.vy_max = min(config.vy_max, drv_vy)
        if drv_wz < config.wz_max:
            notes.append(f"wz_max 已按底盘上限收紧：{config.wz_max:g} -> {drv_wz:g} rad/s")
            config.wz_max = drv_wz
        config.turn_rate_rad_s = min(config.turn_rate_rad_s, config.wz_max)

    min_mag = descriptor.get("min_magnitude") or []
    if len(min_mag) >= 6:
        config.floor_vx = max(0.0, float(min_mag[0]))
        config.floor_vy = max(0.0, float(min_mag[1]))
        config.floor_wz = max(0.0, float(min_mag[5]))
        if config.floor_vx > 0 and config.cruise_vx_mps < config.floor_vx:
            lifted = min(config.vx_max, config.floor_vx * 1.15)
            notes.append(
                f"cruise_vx_mps 低于底盘静止死区 {config.floor_vx:g} m/s，"
                f"已抬升至 {lifted:.2f} m/s"
            )
            config.cruise_vx_mps = lifted
        if config.floor_wz > 0 and config.turn_rate_rad_s < config.floor_wz:
            lifted = min(config.wz_max, config.floor_wz * 1.15)
            notes.append(
                f"turn_rate_rad_s 低于底盘静止死区 {config.floor_wz:g} rad/s，"
                f"已抬升至 {lifted:.2f} rad/s"
            )
            config.turn_rate_rad_s = lifted

    min_moving = descriptor.get("min_magnitude_moving") or []
    if len(min_moving) >= 6:
        config.floor_vx_moving = max(0.0, float(min_moving[0]))
        config.floor_vy_moving = max(0.0, float(min_moving[1]))
        config.floor_wz_moving = max(0.0, float(min_moving[5]))
    else:
        config.floor_vx_moving = config.floor_vx
        config.floor_vy_moving = config.floor_vy
        config.floor_wz_moving = config.floor_wz

    footprint = descriptor.get("footprint") or {}
    hw = footprint.get("half_width")
    if isinstance(hw, (int, float)) and not isinstance(hw, bool) and math.isfinite(hw) and hw > 0:
        config.chassis_half_width_m = float(hw)
        # Keep safety box at least chassis half_width + 0.02 m
        min_box = float(hw) + 0.02
        if config.obstacle_half_width_m < min_box:
            config.obstacle_half_width_m = min_box
            notes.append(f"安全盒半宽已按底盘 footprint 扩至 {min_box:.2f} m")

    rate = descriptor.get("rate") or {}
    drv_age = rate.get("max_obs_age_ms")
    if isinstance(drv_age, (int, float)) and not isinstance(drv_age, bool) and drv_age > 0:
        eff = min(int(config.max_obs_age_ms), int(drv_age))
        if eff != config.max_obs_age_ms:
            notes.append(f"max_obs_age_ms 已按底盘上限收紧为 {eff} ms")
            config.max_obs_age_ms = eff

    return notes


@dataclass
class Decision:
    """Output of a single control tick."""

    status: str
    values: list[float] | None          # None => publish nothing (watchdog holds)
    reason: str
    segment_index: int = 0
    segment_count: int = 0
    segment_name: str = ""
    distance_m: float = 0.0
    target_distance_m: float = 0.0
    yaw_deg: float = 0.0
    target_yaw_deg: float = 0.0
    left_dist_m: float | None = None
    right_dist_m: float | None = None
    front_wall_m: float | None = None
    obstacle_pts: int = 0
    trigger: str = ""

    @property
    def publishes(self) -> bool:
        return self.values is not None


@dataclass
class State:
    """Mutable per-task execution state owned by the card."""

    active: bool = False
    route_name: str = ""
    segments: list[SegmentSpec] = field(default_factory=list)
    segment_index: int = 0
    odom: SegmentOdom = field(default_factory=SegmentOdom)

    # Active wall tracking memory within current segment
    locked_offset_m: float | None = None
    locked_side: str = ""
    yaw_gate: Gate = field(default_factory=Gate)
    vy_gate: Gate = field(default_factory=Gate)
    in_motion: bool = False

    # Counters & timers
    obs_hit_frames: int = 0
    obs_clear_frames: int = 0
    obs_holding: bool = False
    obs_hold_s: float = 0.0
    gap_frames: int = 0
    front_wall_frames: int = 0
    wall_lost_s: float = 0.0
    sensor_missing_s: float = 0.0
    stuck_s: float = 0.0
    settle_remaining_s: float = 0.0
    last_command: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def start_segments(self, segments: list[SegmentSpec], *, route_name: str = "", config: Config | None = None) -> None:
        if not segments:
            raise ValueError("segments cannot be empty")
        for seg in segments:
            seg.validate()
        self.active = True
        self.route_name = route_name
        self.segments = list(segments)
        self.segment_index = 0
        self.odom = SegmentOdom(
            odom_scale=config.odom_scale if config else 1.0,
            wz_stationary_deadband=config.wz_stationary_deadband if config else 0.01,
        )
        self._reset_segment_state()

    def _reset_segment_state(self) -> None:
        self.odom.reset()
        self.locked_offset_m = None
        self.locked_side = ""
        self.yaw_gate.reset()
        self.vy_gate.reset()
        self.in_motion = False
        self.obs_hit_frames = 0
        self.obs_clear_frames = 0
        self.obs_holding = False
        self.obs_hold_s = 0.0
        self.gap_frames = 0
        self.front_wall_frames = 0
        self.wall_lost_s = 0.0
        self.sensor_missing_s = 0.0
        self.stuck_s = 0.0
        self.last_command = (0.0, 0.0, 0.0)

    def clear(self) -> None:
        self.active = False
        self.route_name = ""
        self.segments = []
        self.segment_index = 0
        self.settle_remaining_s = 0.0
        self._reset_segment_state()

    @property
    def current_segment(self) -> SegmentSpec | None:
        if not self.active or not (0 <= self.segment_index < len(self.segments)):
            return None
        return self.segments[self.segment_index]


def step(
    *,
    corridor: CorridorObservation | None,
    odom: dict[str, float | None] | None,
    odom_stamp_ms: int | None,
    aruco_markers: list[dict] | None,
    config: Config,
    state: State,
    dt: float,
) -> Decision:
    """Advance corridor navigation policy by one control tick."""
    dt = max(0.0, min(float(dt), 0.5))
    seg = state.current_segment
    if seg is None:
        return Decision(IDLE, None, "空闲，等待导航指令")

    seg_idx = state.segment_index
    seg_cnt = len(state.segments)
    seg_name = seg.name or f"seg_{seg_idx + 1}"

    # Brief settle window between route legs so chassis stops cleanly before next leg.
    if state.settle_remaining_s > 0.0:
        state.settle_remaining_s = max(0.0, state.settle_remaining_s - dt)
        return _decision(
            SETTLING, None, f"段间稳停过渡（{seg_name}）", seg, state, corridor
        )

    # Require fresh odometry for BOTH corridor following and turning.
    if odom is None or odom_stamp_ms is None:
        state.sensor_missing_s += dt
        state.in_motion = False
        if state.sensor_missing_s >= config.sensor_timeout_s:
            state.clear()
            return Decision(
                FAILED, None, f"里程计 state/odom 超时缺失超过 {config.sensor_timeout_s:g} s",
                segment_index=seg_idx, segment_count=seg_cnt, segment_name=seg_name,
            )
        return _decision(
            WAITING_SENSOR, None, "等待新鲜里程计 state/odom 观测", seg, state, corridor
        )

    # Require fresh point cloud for corridor following (turning only needs odom,
    # though corridor obs is still recorded for diagnostic view when present).
    if seg.action == "follow_corridor" and corridor is None:
        state.sensor_missing_s += dt
        state.in_motion = False
        if state.sensor_missing_s >= config.sensor_timeout_s:
            state.clear()
            return Decision(
                FAILED, None, f"激光点云 sensor/pointcloud 超时缺失超过 {config.sensor_timeout_s:g} s",
                segment_index=seg_idx, segment_count=seg_cnt, segment_name=seg_name,
            )
        return _decision(
            WAITING_SENSOR, None, "等待新鲜激光点云 sensor/pointcloud 观测", seg, state, corridor
        )

    state.sensor_missing_s = 0.0
    state.odom.update(odom, odom_stamp_ms)

    if seg.action == "turn_in_place":
        return _step_turn(seg, odom, corridor, config, state, dt)
    return _step_follow(seg, odom, corridor, aruco_markers, config, state, dt)


def _step_turn(
    seg: SegmentSpec,
    odom: dict[str, float | None],
    corridor: CorridorObservation | None,
    config: Config,
    state: State,
    dt: float,
) -> Decision:
    if odom.get("wz") is None:
        state.clear()
        return Decision(
            FAILED, None, "里程计未提供 wz 轴，无法执行闭环原地转向",
            segment_index=state.segment_index, segment_count=len(state.segments),
            segment_name=seg.name,
        )

    target_rad = math.radians(seg.turn_deg)
    rem = target_rad - state.odom.yaw_rad
    if abs(rem) <= config.turn_tolerance_rad or (
        target_rad > 0 and state.odom.yaw_rad >= target_rad - config.turn_tolerance_rad
    ) or (
        target_rad < 0 and state.odom.yaw_rad <= target_rad + config.turn_tolerance_rad
    ):
        return _complete_segment(seg, state, corridor, config, trigger="turn_complete")

    # Stuck check on wz
    cmd_wz_prev = state.last_command[2]
    meas_wz = odom.get("wz")
    if abs(cmd_wz_prev) >= max(0.08, config.floor_wz * 0.5) and meas_wz is not None:
        if abs(meas_wz) < abs(cmd_wz_prev) * config.stuck_speed_ratio:
            state.stuck_s += dt
            if state.stuck_s >= config.stuck_window_s:
                state.clear()
                return Decision(
                    FAILED, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    f"原地转向卡死（wz 无响应持续 {config.stuck_window_s:g} s）",
                    segment_index=state.segment_index, segment_count=len(state.segments),
                    segment_name=seg.name,
                )
        else:
            state.stuck_s = 0.0

    rate_cap = min(
        seg.turn_rate_rad_s if seg.turn_rate_rad_s is not None else config.turn_rate_rad_s,
        config.wz_max,
    )
    floor_wz = config.floor_wz_moving if state.in_motion else config.floor_wz
    raw_wz = math.copysign(min(rate_cap, max(floor_wz, config.k_turn * abs(rem))), rem)
    state.in_motion = True
    state.last_command = (0.0, 0.0, raw_wz)
    return _decision(
        TURNING,
        [0.0, 0.0, 0.0, 0.0, 0.0, raw_wz],
        f"原地转向中：已转 {math.degrees(state.odom.yaw_rad):+.1f}° / 目标 {seg.turn_deg:+.1f}°",
        seg,
        state,
        corridor,
    )


def _step_follow(
    seg: SegmentSpec,
    odom: dict[str, float | None],
    corridor: CorridorObservation,
    aruco_markers: list[dict] | None,
    config: Config,
    state: State,
    dt: float,
) -> Decision:
    if odom.get("vx") is None:
        state.clear()
        return Decision(
            FAILED, None, "里程计未提供 vx 轴，无法执行走廊计距与卡死保护",
            segment_index=state.segment_index, segment_count=len(state.segments),
            segment_name=seg.name,
        )

    dist_traveled = state.odom.distance_m

    # 1. Check completion triggers BEFORE obstacle hold when approaching an
    # intentional target anchor (front wall or ArUco).
    if dist_traveled >= seg.distance_m - config.dist_tolerance_m:
        return _complete_segment(seg, state, corridor, config, trigger="distance")

    if (
        seg.stop_on_aruco_id is not None
        and dist_traveled >= config.min_trigger_dist_m
        and _aruco_hit(aruco_markers, seg.stop_on_aruco_id, seg.aruco_stop_m)
    ):
        return _complete_segment(seg, state, corridor, config, trigger="aruco")

    # Natural perpendicular front-wall anchor (e.g. P2 -> P3 end wall).
    # Do not gate behind `min_trigger_dist_m`: if already facing the end wall
    # at <= stop_on_front_wall_m, complete immediately rather than stalling.
    if seg.stop_on_front_wall_m is not None:
        fw = corridor.front_wall
        if fw is not None and fw.dist_m <= seg.stop_on_front_wall_m:
            state.front_wall_frames += 1
            if state.front_wall_frames >= config.front_wall_confirm_frames:
                return _complete_segment(seg, state, corridor, config, trigger="front_wall")
        else:
            state.front_wall_frames = 0

    # Window-gated lateral gap / turn-opening anchor.
    if seg.stop_on_gap != "none" and _in_gap_window(dist_traveled, seg):
        gap_wall = corridor.left if seg.stop_on_gap == "left" else corridor.right
        is_open = gap_wall is None or gap_wall.dist_m >= seg.gap_threshold_m
        if is_open:
            state.gap_frames += 1
            if state.gap_frames >= config.gap_confirm_frames:
                return _complete_segment(
                    seg, state, corridor, config, trigger=f"gap_{seg.stop_on_gap}"
                )
        else:
            state.gap_frames = 0
    else:
        state.gap_frames = 0

    # 2. Forward torso obstacle check (3-frame debounce, 5-frame clear).
    # When approaching an intentional target front wall, points belonging to that
    # wall itself must not freeze the robot in OBSTACLE_HOLD before the anchor
    # confirms; however a nearer obstacle (e.g. pedestrian > 0.25 m closer than
    # the wall) STILL triggers OBSTACLE_HOLD.
    obs = corridor.obstacle
    approaching_target_wall = (
        seg.stop_on_front_wall_m is not None
        and corridor.front_wall is not None
        and corridor.front_wall.dist_m <= seg.stop_on_front_wall_m + 0.45
        and corridor.front_wall.dist_m >= seg.stop_on_front_wall_m - 0.15
        and (
            obs.nearest_x_m is None
            or obs.nearest_x_m >= corridor.front_wall.dist_m - 0.25
        )
    )
    obs_blocked_now = obs.blocked_raw and not approaching_target_wall

    if obs_blocked_now:
        state.obs_hit_frames += 1
        state.obs_clear_frames = 0
        if not state.obs_holding and state.obs_hit_frames >= config.obstacle_confirm_frames:
            state.obs_holding = True
            state.obs_hold_s = 0.0
            state.in_motion = False
            state.last_command = (0.0, 0.0, 0.0)
            # Emit one explicit zero twist on entry for immediate braking (`zero_immediate`).
            return _decision(
                OBSTACLE_HOLD,
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                f"前方障碍停等（{obs.stop_pts} 点，最近 {obs.nearest_x_m:.2f} m）",
                seg,
                state,
                corridor,
            )
    else:
        state.obs_hit_frames = 0
        if state.obs_holding:
            state.obs_clear_frames += 1
            if state.obs_clear_frames >= config.obstacle_clear_frames:
                state.obs_holding = False
                state.obs_hold_s = 0.0
                state.obs_clear_frames = 0

    if state.obs_holding:
        state.obs_hold_s += dt
        state.in_motion = False
        state.last_command = (0.0, 0.0, 0.0)
        if state.obs_hold_s >= config.obstacle_timeout_s:
            state.clear()
            return Decision(
                FAILED, None,
                f"前方障碍持续阻挡超过 {config.obstacle_timeout_s:g} s，已安全中止",
                segment_index=state.segment_index, segment_count=len(state.segments),
                segment_name=seg.name, distance_m=dist_traveled,
                target_distance_m=seg.distance_m,
            )
        # Stay silent while holding so downstream watchdog keeps chassis stopped.
        return _decision(
            OBSTACLE_HOLD,
            None,
            f"前方障碍停等中（已等 {state.obs_hold_s:.1f}s / {config.obstacle_timeout_s:g}s）",
            seg,
            state,
            corridor,
        )

    # 3. Stuck detection on forward motion.
    cmd_vx_prev = state.last_command[0]
    meas_vx = odom.get("vx")
    if cmd_vx_prev >= max(0.08, config.floor_vx_moving * 0.6) and meas_vx is not None:
        if meas_vx < cmd_vx_prev * config.stuck_speed_ratio:
            state.stuck_s += dt
            if state.stuck_s >= config.stuck_window_s:
                state.clear()
                return Decision(
                    FAILED, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    f"走廊行进卡死（里程计 vx 无响应持续 {config.stuck_window_s:g} s）",
                    segment_index=state.segment_index, segment_count=len(state.segments),
                    segment_name=seg.name, distance_m=dist_traveled,
                    target_distance_m=seg.distance_m,
                )
        else:
            state.stuck_s = 0.0
    else:
        state.stuck_s = 0.0

    # 4. Select active wall reference and compute heading + lateral errors.
    ref = _select_wall_error(seg, corridor, config, state)
    if ref is None:
        state.wall_lost_s += dt
        state.in_motion = False
        state.last_command = (0.0, 0.0, 0.0)
        if state.wall_lost_s >= config.wall_lost_timeout_s:
            state.clear()
            return Decision(
                FAILED, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                f"走廊墙面丢失超过 {config.wall_lost_timeout_s:g} s（mode={seg.wall_mode}）",
                segment_index=state.segment_index, segment_count=len(state.segments),
                segment_name=seg.name, distance_m=dist_traveled,
                target_distance_m=seg.distance_m,
            )
        return _decision(
            WAITING_SENSOR,
            None,
            f"等待锁定走廊墙面（mode={seg.wall_mode}，已丢失 {state.wall_lost_s:.1f}s）",
            seg,
            state,
            corridor,
        )

    state.wall_lost_s = 0.0
    heading_err_rad, lateral_err_m, ref_desc = ref

    # 5. Compute forward speed (strictly non-negative, smooth deceleration near end/slow obstacle).
    base_vx = min(
        seg.speed_mps if seg.speed_mps is not None else config.cruise_vx_mps,
        config.vx_max,
    )
    rem_dist = max(0.0, seg.distance_m - dist_traveled)
    if approaching_target_wall and corridor.front_wall is not None and seg.stop_on_front_wall_m is not None:
        rem_dist = min(rem_dist, max(0.0, corridor.front_wall.dist_m - seg.stop_on_front_wall_m))

    speed_scale = 1.0
    if rem_dist < config.slow_down_dist_m:
        speed_scale = min(speed_scale, max(0.45, rem_dist / max(config.slow_down_dist_m, 1e-3)))
    if obs.slow_raw and not approaching_target_wall and obs.nearest_x_m is not None:
        span = max(0.10, config.obstacle_slow_m - config.obstacle_stop_m)
        frac = max(0.35, min(1.0, (obs.nearest_x_m - config.obstacle_stop_m) / span))
        speed_scale = min(speed_scale, frac)
    # Slow down slightly when heavily misaligned so yaw closes before drifting sideways.
    if abs(heading_err_rad) > 0.25:
        speed_scale = min(speed_scale, 0.6)

    vx_floor = config.floor_vx_moving if state.in_motion else config.floor_vx
    vx = max(0.0, min(config.vx_max, max(vx_floor, base_vx * speed_scale)))
    # Hard invariant: never reverse.
    vx = max(0.0, vx)

    # 6. Compute yaw & optional lateral correction through hysteretic deadband gates.
    raw_wz = config.k_yaw_heading * heading_err_rad + config.k_yaw_lateral * lateral_err_m
    wz_floor = config.floor_wz_moving if state.in_motion else config.floor_wz
    wz_on = max(0.06, wz_floor * 0.70)
    wz_off = max(0.03, wz_on * 0.50)
    wz = state.yaw_gate.apply(
        raw_wz,
        on_threshold=wz_on,
        off_threshold=wz_off,
        floor=wz_floor,
        ceiling=config.wz_max,
    )

    vy = 0.0
    if config.use_lateral and config.vy_max > 0.0 and abs(lateral_err_m) > config.lateral_deadband_m:
        raw_vy = config.k_vy_lateral * lateral_err_m
        vy_floor = config.floor_vy_moving if state.in_motion else config.floor_vy
        vy = state.vy_gate.apply(
            raw_vy,
            on_threshold=max(0.05, vy_floor * 0.75),
            off_threshold=max(0.025, vy_floor * 0.40),
            floor=vy_floor,
            ceiling=config.vy_max,
        )
    else:
        state.vy_gate.reset()

    state.in_motion = vx > 0.0 or abs(wz) > 0.0 or abs(vy) > 0.0
    state.last_command = (vx, vy, wz)
    return _decision(
        FOLLOWING,
        [vx, vy, 0.0, 0.0, 0.0, wz],
        f"沿走廊行进（{ref_desc}）：{dist_traveled:.2f}/{seg.distance_m:.2f} m，"
        f"偏角 {math.degrees(heading_err_rad):+.1f}°，侧偏 {lateral_err_m:+.2f} m",
        seg,
        state,
        corridor,
    )


def _select_wall_error(
    seg: SegmentSpec,
    corridor: CorridorObservation,
    config: Config,
    state: State,
) -> tuple[float, float, str] | None:
    """Return ``(heading_err_rad, lateral_err_m, desc)`` with +err meaning steer LEFT (+wz/+vy)."""
    L = corridor.left
    R = corridor.right
    mode = seg.wall_mode

    if mode == "left":
        if L is None:
            return None
        return _single_wall_error(L, seg, config, state)

    if mode == "right":
        if R is None:
            return None
        return _single_wall_error(R, seg, config, state)

    if mode == "center":
        if L is not None and R is not None:
            # Weight cleaner (less glass-penetrated) wall higher for heading.
            w_l = 1.0 / (1.0 + L.behind_ratio)
            w_r = 1.0 / (1.0 + R.behind_ratio)
            # Wall angle = atan(dy/dx); if wall slopes right (-y) ahead, robot points left => steer right (-wz).
            # So heading_err = +wall.angle_rad? Let's verify sign carefully:
            # Suppose robot is rotated LEFT by +theta relative to a straight corridor.
            # A point ahead on the left wall (world: X_w=x, Y_w=+d) transforms into body frame as:
            #   y_b = -sin(theta)*x + cos(theta)*d  => slope dy_b/dx_b = -tan(theta) < 0 => angle_rad = -theta!
            # Robot points LEFT (+theta), so we must steer RIGHT (negative wz) = -theta = +angle_rad!
            heading_err = (w_l * L.angle_rad + w_r * R.angle_rad) / (w_l + w_r)
            # Lateral error: if L.dist > R.dist, robot is closer to RIGHT wall => steer LEFT (+err)!
            lateral_err = 0.5 * (L.dist_m - R.dist_m)
            state.locked_side = "center"
            return heading_err, lateral_err, f"双墙居中 W={L.dist_m + R.dist_m:.2f}m"
        # Graceful single-wall fallback when one side temporarily drops out.
        survivor = L if L is not None else R
        if survivor is not None:
            return _single_wall_error(survivor, seg, config, state)
        return None

    # mode == "auto": prefer dual-wall center when both walls are clean;
    # otherwise lock onto the cleaner opaque wall (lower glass penetration).
    if L is not None and R is not None:
        if L.behind_ratio < 1.2 and R.behind_ratio < 1.2:
            w_l = 1.0 / (1.0 + L.behind_ratio)
            w_r = 1.0 / (1.0 + R.behind_ratio)
            heading_err = (w_l * L.angle_rad + w_r * R.angle_rad) / (w_l + w_r)
            lateral_err = 0.5 * (L.dist_m - R.dist_m)
            state.locked_side = "center"
            return heading_err, lateral_err, f"自动双墙居中 W={L.dist_m + R.dist_m:.2f}m"
        cleaner = L if L.behind_ratio <= R.behind_ratio else R
        return _single_wall_error(cleaner, seg, config, state)

    survivor = L if L is not None else R
    if survivor is not None:
        return _single_wall_error(survivor, seg, config, state)
    return None


def _single_wall_error(
    wall: WallFit,
    seg: SegmentSpec,
    config: Config,
    state: State,
) -> tuple[float, float, str]:
    """Compute ``(heading_err_rad, lateral_err_m, desc)`` tracking one side wall.

    Sign check:
    - Robot turned LEFT (+theta) -> wall slopes downward in body frame (``angle_rad = -theta < 0``)
      -> need RIGHT turn (``wz < 0``) -> ``heading_err = wall.angle_rad``.
    - Left wall: if ``wall.dist_m > target`` (too far RIGHT from left wall) -> steer LEFT (``+``)
      -> ``lateral_err = +(wall.dist_m - target)``.
    - Right wall: if ``wall.dist_m > target`` (too far LEFT from right wall) -> steer RIGHT (``-``)
      -> ``lateral_err = -(wall.dist_m - target)``.
    """
    if seg.target_offset_m is not None:
        target = max(config.min_wall_clearance_m, seg.target_offset_m)
    else:
        if state.locked_side != wall.side or state.locked_offset_m is None:
            # Capture comfortable initial wall offset clamped to safe corridor band.
            state.locked_side = wall.side
            state.locked_offset_m = max(
                config.min_wall_clearance_m,
                min(1.40, wall.dist_m if 0.55 <= wall.dist_m <= 1.60 else config.default_wall_offset_m),
            )
        target = state.locked_offset_m

    heading_err = wall.angle_rad
    if wall.side == "left":
        lateral_err = wall.dist_m - target
        tag = f"锁左墙 {wall.dist_m:.2f}m(目标{target:.2f}m)"
    else:
        lateral_err = target - wall.dist_m
        tag = f"锁右墙 {wall.dist_m:.2f}m(目标{target:.2f}m)"
    return heading_err, lateral_err, tag


def _in_gap_window(dist_m: float, seg: SegmentSpec) -> bool:
    if seg.gap_window_m is not None:
        return seg.gap_window_m[0] <= dist_m <= seg.gap_window_m[1]
    return dist_m >= 0.5 * seg.distance_m


def _aruco_hit(markers: list[dict] | None, target_id: int, stop_m: float) -> bool:
    if not markers:
        return False
    for m in markers:
        if not isinstance(m, dict):
            continue
        mid = m.get("id")
        if mid is None or int(mid) != int(target_id):
            continue
        dist = m.get("distance_m")
        if dist is None:
            tvec = m.get("tvec") or m.get("position")
            if isinstance(tvec, (list, tuple)) and len(tvec) >= 3:
                try:
                    dist = math.sqrt(sum(float(v) * float(v) for v in tvec[:3]))
                except (TypeError, ValueError):
                    dist = None
        if dist is not None and math.isfinite(float(dist)) and float(dist) <= stop_m:
            return True
    return False


def _complete_segment(
    seg: SegmentSpec,
    state: State,
    corridor: CorridorObservation | None,
    config: Config,
    *,
    trigger: str,
) -> Decision:
    seg_idx = state.segment_index
    seg_cnt = len(state.segments)
    seg_name = seg.name or f"seg_{seg_idx + 1}"
    dist_done = state.odom.distance_m
    yaw_done_deg = math.degrees(state.odom.yaw_rad)

    if seg_idx + 1 < seg_cnt:
        state.segment_index += 1
        state._reset_segment_state()
        state.settle_remaining_s = config.segment_settle_s
        # Emit explicit zero twist at segment boundary so robot brakes crisply.
        return Decision(
            status=SETTLING,
            values=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            reason=f"完成第 {seg_idx + 1}/{seg_cnt} 段（{seg_name}，触发：{trigger}），切入下一段",
            segment_index=seg_idx,
            segment_count=seg_cnt,
            segment_name=seg_name,
            distance_m=dist_done,
            target_distance_m=seg.distance_m if seg.action == "follow_corridor" else 0.0,
            yaw_deg=yaw_done_deg,
            target_yaw_deg=seg.turn_deg if seg.action == "turn_in_place" else 0.0,
            left_dist_m=corridor.left.dist_m if corridor and corridor.left else None,
            right_dist_m=corridor.right.dist_m if corridor and corridor.right else None,
            front_wall_m=corridor.front_wall.dist_m if corridor and corridor.front_wall else None,
            obstacle_pts=corridor.obstacle.stop_pts if corridor else 0,
            trigger=trigger,
        )

    route_label = state.route_name or seg_name
    state.clear()
    return Decision(
        status=ARRIVED,
        values=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        reason=f"已到达终点（{route_label}，末段触发：{trigger}）",
        segment_index=seg_idx,
        segment_count=seg_cnt,
        segment_name=seg_name,
        distance_m=dist_done,
        target_distance_m=seg.distance_m if seg.action == "follow_corridor" else 0.0,
        yaw_deg=yaw_done_deg,
        target_yaw_deg=seg.turn_deg if seg.action == "turn_in_place" else 0.0,
        left_dist_m=corridor.left.dist_m if corridor and corridor.left else None,
        right_dist_m=corridor.right.dist_m if corridor and corridor.right else None,
        front_wall_m=corridor.front_wall.dist_m if corridor and corridor.front_wall else None,
        obstacle_pts=corridor.obstacle.stop_pts if corridor else 0,
        trigger=trigger,
    )


def _decision(
    status: str,
    values: list[float] | None,
    reason: str,
    seg: SegmentSpec,
    state: State,
    corridor: CorridorObservation | None,
) -> Decision:
    return Decision(
        status=status,
        values=values,
        reason=reason,
        segment_index=state.segment_index,
        segment_count=len(state.segments),
        segment_name=seg.name or f"seg_{state.segment_index + 1}",
        distance_m=state.odom.distance_m,
        target_distance_m=seg.distance_m if seg.action == "follow_corridor" else 0.0,
        yaw_deg=math.degrees(state.odom.yaw_rad),
        target_yaw_deg=seg.turn_deg if seg.action == "turn_in_place" else 0.0,
        left_dist_m=corridor.left.dist_m if corridor and corridor.left else None,
        right_dist_m=corridor.right.dist_m if corridor and corridor.right else None,
        front_wall_m=corridor.front_wall.dist_m if corridor and corridor.front_wall else None,
        obstacle_pts=corridor.obstacle.stop_pts if corridor else 0,
    )
