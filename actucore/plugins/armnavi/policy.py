"""Pure visual-servoing state machine & safety policy for 3D arm navigation (ROS-free).

All motion decisions live here as pure functions over plain data so every
trajectory phase, hand-profile offset, table-floor guard, workspace bound,
occlusion coast, and stall timeout can be verified in fast deterministic tests.

Core safety invariant (same as `actucore/plugins/navi`):
**When in doubt, emit nothing (`values=None`).** Stale detections, missing live
flange pose, missing extrinsics, lost target, table/workspace violation, stall,
or completion all stop emitting commands so downstream `ik` / `servo` watchdogs
hold the arm in place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np

from .depth import ObjectGeometry3D
from .geometry import (
    axis_angle_to_matrix,
    build_approach_rotation,
    compute_approach_direction,
    flange_to_tcp,
    is_finite_seq,
    matrix_to_pose,
    matrix_to_quat,
    pose_distance,
    pose_to_matrix,
    quat_to_matrix,
    slerp,
    step_pose_toward,
    tcp_to_flange,
    unit_vector,
    validate_pose7,
)
from .profile import EEFProfile, PRESETS
from .scene import ObstacleSphere, SceneSnapshot, segment_to_point_distance
from .track import (
    COASTING,
    CONFIRMED,
    LOST,
    REACQUIRING,
    Observation3D,
    TargetTracker3D,
    TrackerConfig,
)

# Policy statuses
IDLE = "idle"
ACQUIRING = "acquiring"
TRANSIT = "transit"
APPROACHING = "approaching"
INSERTING = "inserting"
PLACING = "placing"
RETREATING = "retreating"
ARRIVED = "arrived"
BLIND = "blind"
FAILED = "failed"

# Motion modes
MODE_IDLE = ""
MODE_APPROACH = "approach"
MODE_ALIGN_INSERT = "align_and_insert"
MODE_RETREAT = "retreat"
MODE_PLACE = "place"

PLACE_RELATIONS = ("on", "into", "left_of", "right_of", "front_of", "table")


@dataclass
class Config:
    """Tunable parameters for `armnavi`.

    Hardware limits (`max_linear_speed_m_s`, `max_angular_speed_rad_s`, workspace bounds,
    `max_reach_m`) are clamped/adopted from downstream `control_interface` at start.
    Defaults below are conservative engineering estimates (pending real-machine tuning).
    """

    # Motion speed & tapering (all conservative engineering estimates, clamped by downstream descriptor)
    max_linear_speed_m_s: float = 0.08     # estimated: 8 cm/s conservative first-run visual approach cap
    max_angular_speed_rad_s: float = 0.65  # estimated: ~37 deg/s wrist reorientation cap
    insert_speed_m_s: float = 0.06         # estimated: 6 cm/s final contact-zone insertion cap
    retreat_speed_m_s: float = 0.08        # estimated: 8 cm/s conservative post-grasp lift/retreat cap
    slow_distance_m: float = 0.12          # estimated: linear taper zone before arrival
    min_linear_speed_m_s: float = 0.02     # estimated: minimum crawl speed near goal

    # Safe transit arc above tabletop before horizontal translation (estimated)
    transit_clearance_m: float = 0.06
    transit_trigger_xy_m: float = 0.12
    transit_exit_xy_m: float = 0.04
    transit_z_tol_m: float = 0.02

    # Arrival tolerances (estimated; checked on LIVE measured TCP pose, never commanded pose)
    pos_tolerance_m: float = 0.015
    rot_tolerance_rad: float = 0.08
    settle_s: float = 0.20
    # Goal deadband anti-jitter (suppresses sub-centimetre depth noise on stationary targets
    # while tracking real object motion immediately without lag)
    goal_deadband_m: float = 0.012
    goal_deadband_rad: float = 0.04

    # Command anchor re-sync threshold against live measured TCP pose (estimated)
    reanchor_pos_m: float = 0.06
    reanchor_rot_rad: float = 0.35

    # Safety guards (base_link / torso_link coordinates; all margins estimated pending machine tuning)
    min_table_z_m: float = 0.02            # estimated floor fallback when auto_table_avoidance has no depth plane
    explicit_min_table_z: bool = False     # True only when operator configured min_table_z_m or driver declared table_z_m
    table_z_floor_unconfigured: bool = False  # set by adopt_descriptor on non-ground frames without table_z_m
    auto_table_avoidance: bool = True
    require_table_surface: bool = False    # True = fail-closed on non-ground frames when no tabletop is seen; False = allow table-free scenes (mid-air handover/shelf) bounded by ground/workspace floor + 3D corridor obstacles
    obstacle_avoidance: bool = True
    table_margin_m: float = 0.02           # estimated 2 cm vertical/front clearance above/before detected table
    obstacle_margin_m: float = 0.03        # estimated 3 cm radial clearance around clustered obstacles
    workspace_lower: tuple[float, float, float] = (-1.2, -1.2, -0.4)
    workspace_upper: tuple[float, float, float] = (1.2, 1.2, 1.5)
    max_reach_m: float = 0.0  # 0 = disabled; adopted from ik workspace if declared
    shoulder_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Optional per-arm workspace map from multi-arm `ik` descriptor:
    # {arm_name: {"shoulder_origin": (x,y,z), "max_reach_m": r}}
    arm_workspaces: dict[str, dict] = field(default_factory=dict)

    # Observation freshness & timeouts
    # On Tianyi 2.0 Jetson (`10.100.129.72`), measured live rates are:
    # VOP ~4.3 Hz (~230 ms period, occasional bursts up to ~800 ms), depth ~8 Hz,
    # head torso_mount ~11.5 Hz, joint feedback ~27 Hz. `max_obs_age_ms = 1500` is
    # an estimate derived from that cadence (2x-3x missed VOP frames + 800 ms burst);
    # at default `max_linear_speed_m_s = 0.08`, 1.5 s corresponds to 0.12 m of blind
    # motion if a target moves suddenly, so EEF pose feedback is gated separately
    # by `max_eef_age_ms` (default 500 ms, tightened to driver `rate.max_obs_age_ms`).
    max_obs_age_ms: int = 1500             # estimated from measured Tianyi 2.0 VOP/depth/mount cadence
    max_eef_age_ms: int = 500              # estimated (tightened to downstream rate.max_obs_age_ms)
    acquire_timeout_s: float = 8.0         # estimated
    stuck_timeout_s: float = 5.0           # estimated
    stuck_min_progress_m: float = 0.005    # estimated
    stuck_min_progress_rad: float = 0.02   # estimated

    # Tracking parameters
    min_confidence: float = 0.35
    sustain_confidence: float = 0.15
    confirm_hits: int = 3
    confirm_window: int = 5
    gate_radius_m: float = 0.15
    max_coast_s: float = 1.5
    min_depth_m: float = 0.12
    max_depth_m: float = 3.0


@dataclass
class HandoffSnapshot:
    """Structured state captured on successful `approach` for downstream align/insert/grasp."""

    target: str
    frame: str
    target_position_base: tuple[float, float, float]
    target_extent_m: tuple[float, float] | None
    tcp_pose_base: tuple[float, ...]
    flange_pose_base: tuple[float, ...]
    approach_dir_base: tuple[float, float, float]
    standoff_m: float
    recommended_insert_m: float
    profile_name: str
    arm: str = ""
    approach_mode: str = ""
    approach_tilt_rad: float = 0.0
    object_geometry: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target": self.target,
            "frame": self.frame,
            "target_position_base": [round(v, 4) for v in self.target_position_base],
            "target_extent_m": (
                [round(v, 4) for v in self.target_extent_m]
                if self.target_extent_m is not None
                else None
            ),
            "tcp_pose_base": [round(v, 5) for v in self.tcp_pose_base],
            "flange_pose_base": [round(v, 5) for v in self.flange_pose_base],
            "approach_dir_base": [round(v, 4) for v in self.approach_dir_base],
            "standoff_m": round(self.standoff_m, 4),
            "recommended_insert_m": round(self.recommended_insert_m, 4),
            "profile": self.profile_name,
            "arm": self.arm,
        }
        if self.approach_mode:
            out["approach_mode"] = self.approach_mode
            out["approach_tilt_rad"] = round(float(self.approach_tilt_rad), 4)
        if self.object_geometry is not None:
            out["object_geometry"] = self.object_geometry
        return out


@dataclass(frozen=True)
class HeldPayload:
    """Universal geometry of a held object captured at grasp time.

    Works uniformly across dexterous hands, 2-finger grippers, and suction cups,
    and across small pinched items, tall bottles, and wide boxes:
    - `obj_in_tcp`: 3D vector from TCP origin to grasped object center in TCP frame.
    - `bottom_offset_z`: vertical distance from TCP origin down to the object's
      bottom support plane (`max(0.0, grasp_tcp_z - pick_table_z)`).
    - `extents_xy`: horizontal (width, depth) footprint in metres.
    """

    target: str = ""
    arm: str = ""
    obj_in_tcp: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bottom_offset_z: float = 0.05
    extents_xy: tuple[float, float] = (0.06, 0.06)
    height_m: float = 0.10
    major_axis_xy: tuple[float, float] | None = None
    elongation: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target": self.target,
            "arm": self.arm,
            "obj_in_tcp": [round(float(v), 4) for v in self.obj_in_tcp],
            "bottom_offset_z": round(float(self.bottom_offset_z), 4),
            "extents_xy": [round(float(v), 4) for v in self.extents_xy],
            "height_m": round(float(self.height_m), 4),
            "elongation": round(float(self.elongation), 3),
        }
        if self.major_axis_xy is not None:
            out["major_axis_xy"] = [round(float(v), 4) for v in self.major_axis_xy]
        return out


def build_held_payload(
    *,
    grasp_tcp_pose: tuple[float, ...] | None,
    target_pos_base: tuple[float, float, float] | None,
    handoff: HandoffSnapshot | None = None,
    table_z_m: float | None = None,
    arm: str = "",
) -> HeldPayload:
    """Capture universal `HeldPayload` geometry from live grasp state & handoff."""
    target_name = handoff.target if handoff is not None else ""
    resolved_arm = arm or (handoff.arm if handoff is not None else "")

    obj_in_tcp = (0.0, 0.0, 0.0)
    if grasp_tcp_pose is not None and target_pos_base is not None:
        R_tcp = quat_to_matrix(grasp_tcp_pose[3:7])
        diff = np.array(target_pos_base[:3], dtype=np.float64) - np.array(grasp_tcp_pose[:3], dtype=np.float64)
        local = R_tcp.T @ diff
        obj_in_tcp = tuple(float(max(-0.12, min(0.12, v))) for v in local)

    geom = handoff.object_geometry if (handoff is not None and isinstance(handoff.object_geometry, dict)) else None
    ext_xy = (0.06, 0.06)
    height_m = 0.10
    major_xy: tuple[float, float] | None = None
    elongation = 1.0
    if geom is not None:
        ext3 = geom.get("extents_3d")
        if isinstance(ext3, (list, tuple)) and len(ext3) >= 3 and is_finite_seq(ext3[:3]):
            ext_xy = (
                max(0.015, min(0.25, float(ext3[0]))),
                max(0.015, min(0.25, float(ext3[1]))),
            )
            height_m = max(0.01, min(0.40, float(ext3[2])))
        h_tbl = geom.get("height_above_table_m")
        if not isinstance(h_tbl, bool) and isinstance(h_tbl, (int, float)) and math.isfinite(float(h_tbl)) and float(h_tbl) > 0.005:
            height_m = max(0.01, min(0.40, float(h_tbl)))
        raw_el = geom.get("elongation")
        if not isinstance(raw_el, bool) and isinstance(raw_el, (int, float)) and math.isfinite(float(raw_el)):
            elongation = max(1.0, float(raw_el))
        maj = geom.get("major_axis_base")
        if (
            elongation >= 1.45
            and isinstance(maj, (list, tuple))
            and len(maj) >= 3
            and is_finite_seq(maj[:3])
        ):
            maj_arr = np.array(maj[:3], dtype=np.float64)
            if grasp_tcp_pose is not None:
                R_tcp = quat_to_matrix(grasp_tcp_pose[3:7])
                maj_local = R_tcp.T @ maj_arr
                mn = float(np.linalg.norm(maj_local))
                if mn > 1e-4:
                    major_xy = (float(maj_local[0] / mn), float(maj_local[1] / mn))
            else:
                hx, hy = float(maj_arr[0]), float(maj_arr[1])
                hn = math.hypot(hx, hy)
                if hn > 1e-4:
                    major_xy = (hx / hn, hy / hn)
    elif handoff is not None and handoff.target_extent_m is not None:
        w = max(0.015, min(0.25, float(handoff.target_extent_m[0])))
        ext_xy = (w, w)
        height_m = max(0.01, min(0.40, float(handoff.target_extent_m[1])))

    if grasp_tcp_pose is not None and table_z_m is not None and math.isfinite(float(table_z_m)):
        bottom_off = max(0.0, min(0.25, float(grasp_tcp_pose[2]) - float(table_z_m)))
    else:
        bottom_off = max(0.01, min(0.25, 0.5 * height_m))

    return HeldPayload(
        target=target_name,
        arm=resolved_arm,
        obj_in_tcp=obj_in_tcp,
        bottom_offset_z=bottom_off,
        extents_xy=ext_xy,
        height_m=height_m,
        major_axis_xy=major_xy,
        elongation=elongation,
    )


@dataclass
class State:
    """Mutable per-action state owned by the card and passed into `step()`."""

    mode: str = MODE_IDLE
    target: str = ""
    arm: str = ""
    frame: str = "base_link"
    profile: EEFProfile = field(default_factory=lambda: PRESETS["parallel_gripper"])
    tracker: TargetTracker3D = field(default_factory=TargetTracker3D)

    # Transit & phase tracking
    phase: str = IDLE
    pre_lift_done: bool = False
    pre_lift_flange: tuple[float, ...] | None = None
    bypass_tcp: tuple[float, ...] | None = None
    bypass_waypoints: tuple[tuple[float, ...], ...] = ()
    bypass_reason: str = ""
    transit_done: bool = False
    transit_z_m: float | None = None
    cmd_tcp_pose: tuple[float, ...] | None = None

    # Fixed goal for align_and_insert / retreat
    goal_tcp_pose: tuple[float, ...] | None = None
    goal_approach_dir: tuple[float, float, float] | None = None
    insert_depth_m: float = 0.0
    insert_offset_tcp: tuple[float, float, float] = (0.0, 0.0, 0.0)
    insert_rot_tcp: tuple[float, float, float] = (0.0, 0.0, 0.0)
    refine_visual: bool = True
    retreat_distance_m: float = 0.0
    retreat_direction: str = "up"

    # Placement goal & state (`MODE_PLACE`)
    place_relation: str = "on"
    place_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    place_release_clearance_m: float = 0.015
    place_held_payload: HeldPayload | None = None
    place_stage: str = ""  # "" (acquiring) -> "hover" -> "descend"
    place_hover_tcp: tuple[float, ...] | None = None
    place_summary: dict[str, Any] | None = None

    # Timers & progress monitors
    acquiring_for_s: float = 0.0
    settled_for_s: float = 0.0
    stuck_for_s: float = 0.0
    stuck_anchor_pose: tuple[float, ...] | None = None
    arrived: bool = False
    failed_reason: str = ""

    # Last computed geometry for view overlay and handoff
    last_target_base: tuple[float, float, float] | None = None
    last_approach_tcp: tuple[float, ...] | None = None
    last_approach_dir: tuple[float, float, float] | None = None
    last_handoff: HandoffSnapshot | None = None
    # Automatic approach-mode selection (from 3D foreground geometry + object height)
    # with multi-frame confirmation hysteresis so single-frame depth noise never flips
    # wrist orientation mid-approach.
    auto_approach_mode: bool = False
    resolved_approach_mode: str = ""
    resolved_approach_dir: tuple[float, float, float] | None = None
    resolved_approach_tilt_rad: float | None = None
    _auto_mode_flip_streak: int = 0
    # Close-range self-occlusion lock: once confirmed and TCP enters the arm's
    # eye-to-hand occlusion zone, keep the last confirmed static 3D target so
    # the robot's own arm crossing the camera view does not abort arrival.
    terminal_lock_pos: tuple[float, float, float] | None = None
    terminal_lock_extent: tuple[float, float] | None = None


@dataclass
class Decision:
    """One tick's output. `flange_pose` is None whenever nothing should be published."""

    flange_pose: tuple[float, ...] | None
    status: str
    reason: str = ""
    tcp_pose_goal: tuple[float, ...] | None = None
    target_pos_base: tuple[float, float, float] | None = None
    position_error_m: float | None = None
    rotation_error_rad: float | None = None
    handoff: dict[str, Any] | None = None

    @property
    def publishes(self) -> bool:
        return self.flange_pose is not None


def tracker_config_from(config: Config) -> TrackerConfig:
    return TrackerConfig(
        confirm_hits=config.confirm_hits,
        confirm_window=config.confirm_window,
        min_confidence=config.min_confidence,
        sustain_confidence=config.sustain_confidence,
        gate_radius_m=config.gate_radius_m,
        max_coast_s=config.max_coast_s,
    )


_GROUND_FRAMES = frozenset({"base_link", "base_footprint", "world", "odom", "map"})
_ELEVATED_FRAME_TOKENS = ("torso", "chest", "waist", "pelvis", "upper_body", "trunk", "spine")


def _is_ground_or_table_base_frame(frame: str) -> bool:
    """True when `frame`'s Z=0 sits on the ground or the arm's mounting table
    (e.g. `base_link`, `arm_base_link`, `panda_link0`, `fr3_link0`, `world`).
    Elevated humanoid upper-body frames (`torso_link`, `waist_yaw_link`, `pelvis_link`, ...)
    return False so they adopt depth tabletop detection / ground-workspace floor."""
    low = str(frame or "").strip().lower()
    if not low or low in _GROUND_FRAMES:
        return True
    if any(tok in low for tok in _ELEVATED_FRAME_TOKENS):
        return False
    return (
        "base" in low
        or low == "link0"
        or low.endswith("_link0")
        or low.endswith("_link_0")
        or "ground" in low
        or "footprint" in low
    )


def adopt_descriptor(
    config: Config,
    descriptor: dict | None,
    *,
    explicit_min_table_z: bool = False,
) -> list[str]:
    """Adopt workspace bounds, velocity ceilings, and observation budgets from downstream descriptor."""
    notes: list[str] = []
    if not isinstance(descriptor, dict) or not descriptor:
        return notes

    limits = descriptor.get("limits") or {}
    lower = limits.get("lower")
    upper = limits.get("upper")
    if (
        isinstance(lower, (list, tuple))
        and isinstance(upper, (list, tuple))
        and len(lower) >= 3
        and len(upper) >= 3
        and is_finite_seq(lower[:3])
        and is_finite_seq(upper[:3])
    ):
        config.workspace_lower = (float(lower[0]), float(lower[1]), float(lower[2]))
        config.workspace_upper = (float(upper[0]), float(upper[1]), float(upper[2]))

    frame = str(descriptor.get("frame") or "").strip().lower()
    # Upper-body frames (e.g. torso_link, waist_yaw_link) place Z=0 at chest/waist
    # level, so tabletop targets naturally sit at negative Z. Prefer an explicit
    # descriptor `table_z_m` surface if provided; otherwise rely on depth auto-table
    # detection when a tabletop is visible (failing closed in BLIND when
    # `require_table_surface=True`, or falling back to workspace floor + 3D corridor
    # obstacles for table-free mid-air/shelf scenes when `require_table_surface=False`)
    # and emit a clear degraded notice.
    config.explicit_min_table_z = bool(explicit_min_table_z)
    config.table_z_floor_unconfigured = False
    if not explicit_min_table_z and frame and not _is_ground_or_table_base_frame(frame):
        declared_table_z = descriptor.get("table_z_m")
        if (
            not isinstance(declared_table_z, bool)
            and isinstance(declared_table_z, (int, float))
            and math.isfinite(float(declared_table_z))
        ):
            config.min_table_z_m = float(declared_table_z)
            config.explicit_min_table_z = True
            notes.append(
                f"下游上身坐标系 {descriptor.get('frame')!r} 声明了桌面高度 "
                f"table_z_m={config.min_table_z_m:.2f} m，已采纳为 min_table_z_m"
            )
        elif config.auto_table_avoidance:
            config.table_z_floor_unconfigured = True
            if config.workspace_lower[2] < -0.15 and config.min_table_z_m > config.workspace_lower[2]:
                config.min_table_z_m = config.workspace_lower[2]
            if config.require_table_surface:
                notes.append(
                    f"提示：下游为上身坐标系 {descriptor.get('frame')!r} 且未显式配置桌面高度 "
                    f"min_table_z_m / table_z_m，已启用 require_table_surface=true，"
                    f"依赖深度自动桌面检测（auto_table_avoidance=true），无有效桌面平面时将 fail-closed 拒绝运动"
                )
            else:
                notes.append(
                    f"提示：下游为上身坐标系 {descriptor.get('frame')!r} 且未显式配置桌面高度 "
                    f"min_table_z_m / table_z_m：检测到桌面时自动启用防撞桌保护（auto_table_avoidance=true），"
                    f"无桌面场景（如空中递物/货架）回退至地面/工作空间下界 {config.min_table_z_m:.2f} m 与 3D 障碍物保护"
                )
        else:
            config.table_z_floor_unconfigured = True
            notes.append(
                f"警告：下游为上身坐标系 {descriptor.get('frame')!r}、未显式配置桌面高度 "
                f"min_table_z_m / table_z_m，且已关闭 auto_table_avoidance —— 将 fail-closed 拒绝抵近"
            )

    max_vel = limits.get("max_velocity")
    if isinstance(max_vel, (list, tuple)) and len(max_vel) >= 4 and is_finite_seq(max_vel[:4]):
        lin_cap = min(abs(float(v)) for v in max_vel[:3] if float(v) > 0) if any(float(v) > 0 for v in max_vel[:3]) else None
        ang_cap = abs(float(max_vel[3])) if float(max_vel[3]) > 0 else None
        if lin_cap is not None:
            if config.max_linear_speed_m_s > lin_cap:
                notes.append(
                    f"max_linear_speed_m_s {config.max_linear_speed_m_s:g} 超过下游上限 {lin_cap:g} m/s，已压回"
                )
                config.max_linear_speed_m_s = lin_cap
            config.insert_speed_m_s = min(config.insert_speed_m_s, lin_cap)
            config.retreat_speed_m_s = min(config.retreat_speed_m_s, lin_cap)
        if ang_cap is not None and config.max_angular_speed_rad_s > ang_cap:
            notes.append(
                f"max_angular_speed_rad_s {config.max_angular_speed_rad_s:g} 超过下游上限 {ang_cap:g} rad/s，已压回"
            )
            config.max_angular_speed_rad_s = ang_cap

    workspace = descriptor.get("workspace")
    if isinstance(workspace, dict):
        sh = workspace.get("shoulder_origin_m")
        if isinstance(sh, (list, tuple)) and len(sh) == 3 and is_finite_seq(sh):
            config.shoulder_origin = (float(sh[0]), float(sh[1]), float(sh[2]))
        reach = workspace.get("max_reach_m")
        if not isinstance(reach, bool) and isinstance(reach, (int, float)) and math.isfinite(float(reach)) and float(reach) > 0:
            config.max_reach_m = float(reach)

    arms_meta = descriptor.get("arms")
    if isinstance(arms_meta, dict):
        parsed_arms: dict[str, dict] = {}
        for arm_name, meta in arms_meta.items():
            ws = meta.get("workspace") if isinstance(meta, dict) else None
            if not isinstance(ws, dict):
                continue
            entry: dict = {}
            sh = ws.get("shoulder_origin_m")
            if isinstance(sh, (list, tuple)) and len(sh) == 3 and is_finite_seq(sh):
                entry["shoulder_origin"] = (float(sh[0]), float(sh[1]), float(sh[2]))
            reach = ws.get("max_reach_m")
            if not isinstance(reach, bool) and isinstance(reach, (int, float)) and math.isfinite(float(reach)) and float(reach) > 0:
                entry["max_reach_m"] = float(reach)
            if entry:
                parsed_arms[str(arm_name)] = entry
        config.arm_workspaces = parsed_arms

    rate = descriptor.get("rate") or {}
    obs_budget = rate.get("max_obs_age_ms")
    if not isinstance(obs_budget, bool) and isinstance(obs_budget, (int, float)) and float(obs_budget) > 0:
        # Downstream joint servos declare ~200-300 ms for 30 Hz joint telemetry;
        # honour that tighter budget for fast 15 Hz EEF pose feedback (with a 200 ms
        # floor so sub-frame transport jitter does not drop live 15 Hz poses), while
        # keeping visual VOP `max_obs_age_ms` separate for 4-8 Hz perception.
        eef_budget = max(200, int(float(obs_budget)))
        if eef_budget < config.max_eef_age_ms:
            config.max_eef_age_ms = eef_budget
            notes.append(f"末端位姿反馈新鲜度上限按驱动要求收紧到 {eef_budget} ms")

    return notes


def select_best_arm(target_pos_base: np.ndarray | tuple[float, float, float], config: Config) -> str:
    """Pick the arm whose shoulder origin is closest to `target_pos_base` (empty if single/unknown)."""
    if not config.arm_workspaces:
        return ""
    if len(config.arm_workspaces) == 1:
        return next(iter(config.arm_workspaces))
    tx, ty, tz = float(target_pos_base[0]), float(target_pos_base[1]), float(target_pos_base[2])
    best_arm = ""
    best_dist = float("inf")
    for arm_name, entry in config.arm_workspaces.items():
        sh = entry.get("shoulder_origin", config.shoulder_origin)
        dist = math.sqrt((tx - sh[0]) ** 2 + (ty - sh[1]) ** 2 + (tz - sh[2]) ** 2)
        if dist < best_dist:
            best_dist = dist
            best_arm = arm_name
    return best_arm


# ── Target name / colour matching (consistent with `navi/policy.py`) ─────────


def colour_text(obj: dict) -> str:
    color = obj.get("color")
    if isinstance(color, str):
        return color.strip().lower()
    if isinstance(color, dict):
        name = color.get("name") or color.get("primary") or ""
        return str(name).strip().lower()
    return ""


def hue_of(obj: dict) -> float | None:
    color = obj.get("color")
    if isinstance(color, dict):
        h = color.get("hue")
        if not isinstance(h, bool) and isinstance(h, (int, float)) and math.isfinite(float(h)):
            return float(h)
    return None


def object_key(obj: dict) -> str:
    name = str(obj.get("name") or "").strip()
    col = colour_text(obj)
    return f"{name}#{col}" if col else name


def match_objects(
    objects: list[dict] | None,
    target: str,
    *,
    min_confidence: float,
    has_active_track: bool = False,
) -> list[dict]:
    """Return all detections matching `target` (exact key > exact name > `#color` fallback > substring).

    When `target` carries a VOP color qualifier (e.g. `bottle#bright muted cyan`),
    arm shadows or auto-exposure shifts often flip the qualifier (`medium muted cyan`
    or `medium muted azure`) while the physical object has not moved. If no exact key
    matches:
    - when a 3D track is already active (`has_active_track=True`), fall back to all
      same-class detections so `TargetTracker3D`'s 3D spatial gate stays locked on
      the exact same object;
    - during initial acquisition, prefer same-class detections sharing the primary hue
      word, or fall back when there is a single unambiguous detection of that class.
    """
    wanted = (target or "").strip().lower()
    if not wanted or not objects:
        return []
    candidates = [
        o for o in objects
        if isinstance(o, dict) and float(o.get("confidence") or 0.0) >= min_confidence
    ]
    keyed = [o for o in candidates if object_key(o).lower() == wanted]
    if keyed:
        return keyed
    exact = [o for o in candidates if str(o.get("name", "")).lower() == wanted]
    if exact:
        return exact
    if "#" in wanted:
        base_name, wanted_col = wanted.split("#", 1)
        base_name = base_name.strip()
        wanted_col = wanted_col.strip()
        if base_name:
            by_class = [o for o in candidates if str(o.get("name", "")).lower() == base_name]
            if by_class:
                if has_active_track:
                    return by_class
                col_tokens = [tok for tok in wanted_col.split() if tok]
                if col_tokens:
                    hue_word = col_tokens[-1]
                    by_hue = [o for o in by_class if hue_word in colour_text(o)]
                    if by_hue:
                        return by_hue
                if len(by_class) == 1:
                    return by_class
                return []
    return [o for o in candidates if wanted in str(o.get("name", "")).lower()]


def stable_objects(frames: list[dict], *, min_frames: int, min_confidence: float) -> list[dict]:
    """Objects appearing consistently across recent VOP frames."""
    if not frames:
        return []
    counts: dict[str, int] = {}
    latest: dict[str, dict] = {}
    for payload in frames:
        seen_in_frame: set[str] = set()
        for obj in (payload.get("objects") or []):
            if not isinstance(obj, dict) or float(obj.get("confidence") or 0.0) < min_confidence:
                continue
            key = object_key(obj)
            if not key or key in seen_in_frame:
                continue
            seen_in_frame.add(key)
            counts[key] = counts.get(key, 0) + 1
            latest[key] = obj
    out = []
    for key, seen in counts.items():
        if seen < min_frames:
            continue
        obj = latest[key]
        out.append({
            "key": key,
            "name": str(obj.get("name") or ""),
            "color": colour_text(obj),
            "confidence": round(float(obj.get("confidence") or 0.0), 3),
            "seen_in_frames": seen,
            "of_frames": len(frames),
            "object": obj,
        })
    out.sort(key=lambda item: (-item["seen_in_frames"], -item["confidence"], item["key"]))
    return out


# ── Safety validation ────────────────────────────────────────────────────────


def arm_reach_spec(config: Config, arm: str) -> tuple[tuple[float, float, float], float]:
    """Return `(shoulder_origin, max_reach_m)` for the selected arm."""
    if arm and config.arm_workspaces:
        entry = config.arm_workspaces.get(arm)
        if entry is None:
            low = arm.lower()
            for name, val in config.arm_workspaces.items():
                if low in ("left", "l", "左", "左臂") and ("left" in name.lower() or name.lower().endswith("_l")):
                    entry = val
                    break
                if low in ("right", "r", "右", "右臂") and ("right" in name.lower() or name.lower().endswith("_r")):
                    entry = val
                    break
        if isinstance(entry, dict):
            return (
                entry.get("shoulder_origin", config.shoulder_origin),
                float(entry.get("max_reach_m", config.max_reach_m)),
            )
    return config.shoulder_origin, config.max_reach_m


def _min_clearance_z(
    tcp_pose: tuple[float, ...],
    profile: EEFProfile,
    *,
    finger_scale: float = 1.0,
) -> float:
    tcp_z = float(tcp_pose[2])
    R_tcp = quat_to_matrix(tcp_pose[3:7])
    z_axis_z = float(R_tcp[2, 2])
    fingertip_z = tcp_z + min(0.0, z_axis_z) * profile.finger_length_m * float(finger_scale)
    return min(tcp_z, fingertip_z)


def _hand_clearance_radius(profile: EEFProfile, config: Config) -> float:
    return max(0.03, min(float(profile.envelope_radius_m), 0.075)) + float(config.obstacle_margin_m)


def _segment_blocking_obstacle(
    p0: np.ndarray,
    p1: np.ndarray,
    scene: SceneSnapshot | None,
    clearance_r: float,
) -> ObstacleSphere | None:
    if scene is None or not scene.obstacles:
        return None
    worst: ObstacleSphere | None = None
    worst_pen = 0.0
    for obs in scene.obstacles:
        c = np.array(obs.center, dtype=np.float64)
        d = segment_to_point_distance(p0, p1, c)
        pen = (obs.radius_m + clearance_r) - d
        if pen > worst_pen:
            worst_pen = pen
            worst = obs
    return worst


def _segment_hits_table_prism(
    p0: np.ndarray,
    p1: np.ndarray,
    scene: SceneSnapshot | None,
    config: Config,
) -> bool:
    if not config.auto_table_avoidance or scene is None or scene.table is None:
        return False
    tbl = scene.table
    front_x = tbl.front_x_m - 0.04
    min_z = tbl.z_m + config.table_margin_m
    for s in (0.2, 0.4, 0.6, 0.8, 1.0):
        pt = p0 + s * (p1 - p0)
        if pt[0] >= front_x and pt[2] < min_z:
            return True
    return False


def _plan_obstacle_bypass(
    *,
    live_tcp: tuple[float, ...],
    goal_tcp: tuple[float, ...],
    blocking: ObstacleSphere,
    scene: SceneSnapshot,
    profile: EEFProfile,
    config: Config,
    arm: str,
    clearance_r_override: float | None = None,
) -> tuple[tuple[tuple[float, ...], ...], str]:
    """Synthesize a safe 1- or 2-corner detour polyline (over-top or lateral) around `blocking`."""
    p0 = np.array(live_tcp[:3], dtype=np.float64)
    p1 = np.array(goal_tcp[:3], dtype=np.float64)
    oc = np.array(blocking.center, dtype=np.float64)
    clearance_r = (
        float(clearance_r_override)
        if clearance_r_override is not None
        else _hand_clearance_radius(profile, config)
    )
    min_clear = blocking.radius_m + clearance_r
    # Apex of a single-waypoint triangle must sit > sqrt(2) * min_clear from the sphere center
    # so the diagonal chords `p0 -> wp` and `wp -> p1` do not clip the sphere's shoulders.
    pad_apex = min_clear * 1.50 + 0.03
    pad_direct = min_clear + 0.045

    sh, _ = arm_reach_spec(config, arm)
    side_sign = 1.0 if sh[1] >= 0.0 else -1.0

    # Lateral unit vector perpendicular to XY path (pointing outward toward shoulder side first)
    dxy = np.array([p1[0] - p0[0], p1[1] - p0[1]], dtype=np.float64)
    nxy = float(np.linalg.norm(dxy))
    if nxy > 1e-4:
        lat = np.array([-dxy[1] / nxy, dxy[0] / nxy], dtype=np.float64)
    else:
        lat = np.array([0.0, side_sign], dtype=np.float64)
    if lat[1] * side_sign < 0.0:
        lat = -lat

    mid = 0.5 * (p0 + p1)
    top_z_apex = max(oc[2] + pad_apex, p0[2] + 0.08, p1[2] + 0.08)
    top_z_lift = max(oc[2] + pad_direct, p0[2] + 0.08, p1[2] + 0.08)
    if scene.table is not None:
        floor_z = scene.table.z_m + config.table_margin_m + 0.08
        top_z_apex = max(top_z_apex, floor_z)
        top_z_lift = max(top_z_lift, floor_z)
    safe_z = max(
        oc[2],
        0.5 * (p0[2] + p1[2]),
        (scene.table.z_m + config.table_margin_m + 0.06) if scene.table is not None else -10.0,
    )

    candidates: list[tuple[np.ndarray, str]] = [
        # 1. Straight vertical lift above start XY then clear over top of obstacle
        (np.array([p0[0], p0[1], top_z_lift], dtype=np.float64), f"先抬高再越过障碍物({blocking.label})"),
        # 2. High over-top apex above obstacle / path midpoint
        (np.array([oc[0], oc[1], top_z_apex], dtype=np.float64), f"抬高越过障碍物({blocking.label})"),
        (np.array([mid[0], mid[1], top_z_apex], dtype=np.float64), f"中段抬高绕过障碍物({blocking.label})"),
        # 3. Outward shoulder-side lateral detour (apex radius clears both chords)
        (np.array([oc[0] + lat[0] * pad_apex, oc[1] + lat[1] * pad_apex, safe_z], dtype=np.float64), f"外侧绕过障碍物({blocking.label})"),
        # 4. Inward lateral detour
        (np.array([oc[0] - lat[0] * pad_apex, oc[1] - lat[1] * pad_apex, safe_z], dtype=np.float64), f"内侧绕过障碍物({blocking.label})"),
        # 5. Combined lifted + outward/inward detour
        (np.array([oc[0] + lat[0] * pad_direct, oc[1] + lat[1] * pad_direct, top_z_lift], dtype=np.float64), f"高外侧绕过障碍物({blocking.label})"),
        (np.array([oc[0] - lat[0] * pad_direct, oc[1] - lat[1] * pad_direct, top_z_lift], dtype=np.float64), f"高内侧绕过障碍物({blocking.label})"),
    ]

    # Pass 1: single-waypoint direct detours (`p0 -> wp -> p1`)
    for wp_xyz, desc in candidates:
        wp_tcp = (float(wp_xyz[0]), float(wp_xyz[1]), float(wp_xyz[2]), *goal_tcp[3:7])
        wp_flange = tcp_to_flange(wp_tcp, profile.tcp_offset)
        if _check_pose_safety(
            wp_tcp,
            wp_flange,
            profile,
            config,
            arm=arm,
            allow_table_z_recovery_from=live_tcp,
            scene=scene,
            check_obstacles=True,
        ):
            continue
        if _segment_blocking_obstacle(p0, wp_xyz, scene, clearance_r) is not None:
            continue
        if _segment_blocking_obstacle(wp_xyz, p1, scene, clearance_r) is not None:
            continue
        if _segment_hits_table_prism(p0, wp_xyz, scene, config):
            continue
        if _segment_hits_table_prism(wp_xyz, p1, scene, config):
            continue
        return (wp_tcp,), desc

    # Pass 2: 2-corner box arch (`p0 -> wp1 -> wp2 -> p1`) for obstacles close to `p0`
    # (e.g. vertical lift at `p0.xy`, horizontal glide over obstacle to `p1.xy`, descend to `p1`).
    arch_candidates: list[tuple[np.ndarray, np.ndarray, str]] = [
        (
            np.array([p0[0], p0[1], top_z_lift], dtype=np.float64),
            np.array([p1[0], p1[1], top_z_lift], dtype=np.float64),
            f"拱形抬高越过障碍物({blocking.label})",
        ),
        (
            np.array([p0[0] + lat[0] * pad_direct, p0[1] + lat[1] * pad_direct, safe_z], dtype=np.float64),
            np.array([p1[0] + lat[0] * pad_direct, p1[1] + lat[1] * pad_direct, safe_z], dtype=np.float64),
            f"双段外侧绕过障碍物({blocking.label})",
        ),
        (
            np.array([p0[0] - lat[0] * pad_direct, p0[1] - lat[1] * pad_direct, safe_z], dtype=np.float64),
            np.array([p1[0] - lat[0] * pad_direct, p1[1] - lat[1] * pad_direct, safe_z], dtype=np.float64),
            f"双段内侧绕过障碍物({blocking.label})",
        ),
    ]
    for wp1_xyz, wp2_xyz, desc in arch_candidates:
        wp1_tcp = (float(wp1_xyz[0]), float(wp1_xyz[1]), float(wp1_xyz[2]), *goal_tcp[3:7])
        wp2_tcp = (float(wp2_xyz[0]), float(wp2_xyz[1]), float(wp2_xyz[2]), *goal_tcp[3:7])
        if _check_pose_safety(
            wp1_tcp, tcp_to_flange(wp1_tcp, profile.tcp_offset), profile, config,
            arm=arm, allow_table_z_recovery_from=live_tcp, scene=scene, check_obstacles=True,
        ):
            continue
        if _check_pose_safety(
            wp2_tcp, tcp_to_flange(wp2_tcp, profile.tcp_offset), profile, config,
            arm=arm, allow_table_z_recovery_from=live_tcp, scene=scene, check_obstacles=True,
        ):
            continue
        if (
            _segment_blocking_obstacle(p0, wp1_xyz, scene, clearance_r) is not None
            or _segment_blocking_obstacle(wp1_xyz, wp2_xyz, scene, clearance_r) is not None
            or _segment_blocking_obstacle(wp2_xyz, p1, scene, clearance_r) is not None
        ):
            continue
        if (
            _segment_hits_table_prism(p0, wp1_xyz, scene, config)
            or _segment_hits_table_prism(wp1_xyz, wp2_xyz, scene, config)
            or _segment_hits_table_prism(wp2_xyz, p1, scene, config)
        ):
            continue
        return (wp1_tcp, wp2_tcp), desc
    return (), ""


def _check_pose_safety(
    tcp_pose: tuple[float, ...],
    flange_pose: tuple[float, ...],
    profile: EEFProfile,
    config: Config,
    arm: str = "",
    *,
    allow_table_z_recovery_from: tuple[float, ...] | None = None,
    scene: SceneSnapshot | None = None,
    check_obstacles: bool = False,
    contact_zone: bool = False,
) -> str:
    """Return an empty string if safe, or a human-readable violation message."""
    # 1. Workspace bounding box on flange (which is what IK actually solves for)
    lo = config.workspace_lower
    hi = config.workspace_upper
    fx, fy, fz = flange_pose[0], flange_pose[1], flange_pose[2]
    if not (lo[0] <= fx <= hi[0] and lo[1] <= fy <= hi[1] and lo[2] <= fz <= hi[2]):
        return (
            f"目标法兰位置 ({fx:.3f}, {fy:.3f}, {fz:.3f}) 超出工作空间范围 "
            f"[{lo[0]:.2f}..{hi[0]:.2f}, {lo[1]:.2f}..{hi[1]:.2f}, {lo[2]:.2f}..{hi[2]:.2f}]"
        )

    # 2. Spherical reach guard (when IK exposed shoulder_origin & max_reach_m)
    sh, max_reach = arm_reach_spec(config, arm)
    if max_reach > 1e-6:
        dist = math.sqrt((fx - sh[0]) ** 2 + (fy - sh[1]) ** 2 + (fz - sh[2]) ** 2)
        # Allow small margin (5%) because workspace_summary max_reach_m is sampled
        if dist > max_reach * 1.05:
            return (
                f"目标法兰距肩部 {dist:.3f} m，超出机械臂最大可达半径 {max_reach:.3f} m"
            )

    # 3. Static table / floor Z clearance guard on TCP and protruding fingertips
    # During slow `align_and_insert` contact-zone motion, fingers are pre-shaped/curled
    # (~65% straight overhang) and may descend closer to the tabletop (+5 mm floor)
    # while remaining strictly above the detected table plane.
    finger_scale = 0.65 if contact_zone else 1.0
    min_z = _min_clearance_z(tcp_pose, profile, finger_scale=finger_scale)
    if min_z < config.min_table_z_m:
        recovering_static = False
        if allow_table_z_recovery_from is not None:
            live_min_z = _min_clearance_z(allow_table_z_recovery_from, profile, finger_scale=finger_scale)
            if live_min_z < config.min_table_z_m and min_z > live_min_z + 1e-4:
                recovering_static = True
        if not recovering_static:
            return (
                f"目标末端最低高度 {min_z:.3f} m 低于桌面安全高度限制 "
                f"min_table_z_m={config.min_table_z_m:.3f} m"
            )

    # 4. Depth-detected tabletop & under-table exclusion prism (only forward of front edge)
    if config.auto_table_avoidance and scene is not None and scene.table is not None:
        tbl = scene.table
        eff_margin = min(config.table_margin_m, 0.005) if contact_zone else config.table_margin_m
        eff_table_z = tbl.z_m + eff_margin
        front_x = tbl.front_x_m - 0.04
        in_table_x = max(float(tcp_pose[0]), float(flange_pose[0])) >= front_x
        if in_table_x and min_z < eff_table_z:
            recovering_prism = False
            if allow_table_z_recovery_from is not None:
                live_flange_rec = tcp_to_flange(allow_table_z_recovery_from, profile.tcp_offset)
                live_in_table_x = max(float(allow_table_z_recovery_from[0]), float(live_flange_rec[0])) >= front_x
                live_min_z = _min_clearance_z(allow_table_z_recovery_from, profile, finger_scale=finger_scale)
                # Only allow monotonic recovery when ALREADY inside the prism (never when
                # entering from behind `front_x`), and never allow either axis to worsen.
                if (
                    live_in_table_x
                    and live_min_z < eff_table_z
                    and min_z >= live_min_z - 1e-4
                    and float(tcp_pose[0]) <= float(allow_table_z_recovery_from[0]) + 1e-4
                    and (
                        min_z > live_min_z + 1e-4
                        or float(tcp_pose[0]) < float(allow_table_z_recovery_from[0]) - 1e-4
                    )
                ):
                    recovering_prism = True
            if not recovering_prism:
                return (
                    f"目标末端 (x={tcp_pose[0]:.2f}, z={min_z:.3f} m) 侵入深度检测桌面禁区 "
                    f"(table_z={tbl.z_m:.3f} m, front_x={tbl.front_x_m:.2f} m)"
                )

    # 5. Depth / VOP non-target obstacle sphere clearance
    if check_obstacles and config.obstacle_avoidance and scene is not None and scene.obstacles:
        hand_r = _hand_clearance_radius(profile, config)
        p_tcp = np.array(tcp_pose[:3], dtype=np.float64)
        p_flg = np.array(flange_pose[:3], dtype=np.float64)
        p_live = (
            np.array(allow_table_z_recovery_from[:3], dtype=np.float64)
            if allow_table_z_recovery_from is not None
            else None
        )
        for obs in scene.obstacles:
            oc = np.array(obs.center, dtype=np.float64)
            min_allowed = obs.radius_m + hand_r
            d_tcp = float(np.linalg.norm(p_tcp - oc))
            d_flg = float(np.linalg.norm(p_flg - oc))
            d_min = min(d_tcp, d_flg)
            if d_min < min_allowed:
                if p_live is not None:
                    d_live = float(np.linalg.norm(p_live - oc))
                    if d_live < min_allowed and d_tcp > d_live + 1e-4:
                        continue
                return (
                    f"目标末端与环境障碍物 {obs.label!r} 过近（距离 {d_min:.3f} m < 安全阈值 {min_allowed:.3f} m）"
                )
    return ""


# ── Approach / insert / retreat goal synthesis ───────────────────────────────


_AUTO_ANGLED_TILT_RAD = 0.55  # ~31.5 deg downward pitch for flat/low objects on side-mounted hands
_AUTO_MODE_FLIP_FRAMES = 5


def resolve_auto_approach(
    profile: EEFProfile,
    *,
    extent_m: tuple[float, float] | None = None,
    geometry_3d: ObjectGeometry3D | None = None,
) -> tuple[str, float, tuple[float, float, float] | None]:
    """Choose `(approach_mode, approach_tilt_rad, closing_axis_hint)` from 3D object geometry.

    Respects each end-effector's kinematics:
    - `top_down` tools (parallel grippers / suction): stay `top_down` and align jaw
      closing axis perpendicular to a horizontally lying elongated object's principal axis.
    - `side` / `front` tools (humanoid dexterous hands): keep level side approach for
      upright objects (bottles, mugs, cans) and pitch downward (~31.5 deg) for flat/low
      or horizontally lying tabletop objects without forcing a 90 deg wrist-pitch limit.
    """
    base_mode = profile.approach_mode
    base_tilt = float(profile.approach_tilt_rad)
    if (
        profile.orientation_mode == "position_only"
        or profile.preferred_orientation is not None
        or base_mode in ("custom", "direct")
    ):
        return base_mode, base_tilt, None

    obj_h: float | None = None
    if geometry_3d is not None and geometry_3d.height_above_table_m is not None and geometry_3d.height_above_table_m > 0.005:
        obj_h = float(geometry_3d.height_above_table_m)
    elif geometry_3d is not None and geometry_3d.extents_3d[2] > 0.005:
        obj_h = float(geometry_3d.extents_3d[2])
    elif extent_m is not None and extent_m[1] > 0.005:
        obj_h = float(extent_m[1])

    obj_w: float | None = float(extent_m[0]) if (extent_m is not None and extent_m[0] > 0.005) else None

    low_flat = obj_h is not None and obj_h < 0.068 and (obj_w is None or obj_w >= 0.025 or obj_h < 0.055)
    lying_elongated = (
        geometry_3d is not None
        and geometry_3d.lying_flat
        and (obj_h is None or obj_h < 0.095)
    )
    is_flat_or_lying = low_flat or lying_elongated

    if base_mode == "top_down":
        closing_hint = geometry_3d.closing_axis_base if geometry_3d is not None else None
        return "top_down", 0.0, closing_hint

    if base_mode in ("side", "lateral", "front"):
        if is_flat_or_lying:
            return base_mode, max(base_tilt, _AUTO_ANGLED_TILT_RAD), None
        return base_mode, base_tilt, None

    return base_mode, base_tilt, None


def _rotate_xy(vec: np.ndarray, angle_rad: float) -> tuple[float, float, float]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (float(c * vec[0] - s * vec[1]), float(s * vec[0] + c * vec[1]), 0.0)


def select_best_approach(
    target_pos_base: np.ndarray,
    live_tcp_pose: tuple[float, ...],
    profile: EEFProfile,
    config: Config,
    *,
    arm: str = "",
    extent_m: tuple[float, float] | None = None,
    geometry_3d: ObjectGeometry3D | None = None,
    scene: SceneSnapshot | None = None,
    prev_mode: str = "",
    prev_dir: tuple[float, float, float] | None = None,
) -> tuple[str, tuple[float, float, float] | None, float, tuple[float, float, float] | None]:
    """Multi-candidate approach optimizer (< 0.2 ms pure NumPy).

    Evaluates a compact family of kinematically valid approach directions for the
    active end-effector (e.g. oblique outer-lateral 60° / 75° / 45° / 90° / 30°
    for side-opening dexterous hands; ±30° horizontal detours for radial tools;
    tilted fallback for top-down grippers) against workspace/reach comfort,
    tabletop clearance, and obstacle sweep clearance.

    Returns `(mode, dir_override, tilt_rad, closing_axis_hint)`.
    """
    rec_mode, rec_tilt, closing_hint = resolve_auto_approach(
        profile,
        extent_m=extent_m,
        geometry_3d=geometry_3d,
    )
    if (
        profile.orientation_mode == "position_only"
        or profile.preferred_orientation is not None
        or rec_mode in ("custom", "direct")
    ):
        return rec_mode, profile.approach_dir, rec_tilt, closing_hint

    sh, max_reach = arm_reach_spec(config, arm)
    side_sign = 1.0 if float(sh[1]) >= -1e-6 else -1.0
    sh_arr = np.asarray(sh, dtype=np.float64)
    hand_r = _hand_clearance_radius(profile, config)

    # Build candidate list: (mode, dir_override, tilt_rad, bias_penalty)
    candidates: list[tuple[str, tuple[float, float, float] | None, float, float]] = []
    if rec_mode == "lateral":
        # Angles measured from +X toward inward (-Y for left arm, +Y for right arm):
        # 75° default keeps wrist/shoulder yaw neutral through both standoff and full
        # insert; 60°/45° extend reach for outer/far targets; 90° dodges front obstacles.
        for deg, bias in ((75.0, 0.00), (60.0, 0.02), (90.0, 0.04), (45.0, 0.055), (30.0, 0.085)):
            rad = math.radians(deg)
            d = (math.cos(rad), -side_sign * math.sin(rad), 0.0)
            candidates.append(("lateral", d, rec_tilt, bias))
        # Allow steeper angled or top-down fallback if object is flat/low or all lateral paths blocked.
        if rec_tilt < 0.35:
            rad75 = math.radians(75.0)
            candidates.append(("lateral", (math.cos(rad75), -side_sign * math.sin(rad75), 0.0), _AUTO_ANGLED_TILT_RAD, 0.14))
        candidates.append(("top_down", None, 0.0, 0.22 if rec_tilt < 0.35 else 0.10))
    elif rec_mode in ("side", "front"):
        candidates.append((rec_mode, None, rec_tilt, 0.00))
        base_dir = compute_approach_direction(
            approach_mode=rec_mode,
            target_pos_base=target_pos_base,
            current_tcp_pos_base=live_tcp_pose[:3],
            approach_tilt_rad=0.0,
            shoulder_origin_base=sh,
        )
        # Try outward/inward 30 deg horizontal detours around blocking obstacles
        for yaw_deg, bias in ((30.0 * side_sign, 0.04), (-30.0 * side_sign, 0.055)):
            candidates.append(("lateral", _rotate_xy(base_dir, math.radians(yaw_deg)), rec_tilt, bias))
        if rec_tilt < 0.35:
            candidates.append((rec_mode, None, _AUTO_ANGLED_TILT_RAD, 0.12))
        candidates.append(("top_down", None, 0.0, 0.18 if rec_tilt < 0.35 else 0.09))
    elif rec_mode == "top_down":
        candidates.append(("top_down", None, 0.0, 0.00))
        candidates.append(("side", None, 0.85, 0.12))
    else:
        return rec_mode, profile.approach_dir, rec_tilt, closing_hint

    best_score = float("inf")
    best_choice: tuple[str, tuple[float, float, float] | None, float] | None = None

    for c_mode, c_dir, c_tilt, bias in candidates:
        c_tcp, c_unit = compute_approach_tcp_pose(
            target_pos_base,
            live_tcp_pose,
            profile,
            config,
            arm=arm,
            approach_mode_override=c_mode,
            approach_dir_override=c_dir,
            approach_tilt_override=c_tilt,
            closing_axis_hint=closing_hint if c_mode == "top_down" else None,
            geometry_3d=geometry_3d,
        )
        c_flange = tcp_to_flange(c_tcp, profile.tcp_offset)
        # Hard safety check on standoff (workspace, reach, table Z, obstacle sphere)
        if _check_pose_safety(
            c_tcp,
            c_flange,
            profile,
            config,
            arm=arm,
            allow_table_z_recovery_from=live_tcp_pose,
            scene=scene,
            check_obstacles=True,
        ):
            continue

        # Also check insert endpoint reachability so we never pick a standoff that cannot insert!
        ins_offset = 0.0
        ins_tcp_xyz = target_pos_base - ins_offset * np.asarray(c_unit, dtype=np.float64)
        ins_tcp = (float(ins_tcp_xyz[0]), float(ins_tcp_xyz[1]), float(ins_tcp_xyz[2]), *c_tcp[3:7])
        ins_flange = tcp_to_flange(ins_tcp, profile.tcp_offset)

        reach_cost = 0.0
        if max_reach > 1e-6:
            eff_reach = max_reach * 0.90
            d_st = float(np.linalg.norm(np.asarray(c_flange[:3], dtype=np.float64) - sh_arr))
            d_in = float(np.linalg.norm(np.asarray(ins_flange[:3], dtype=np.float64) - sh_arr))
            if d_in > max_reach * 1.02:
                continue
            r_worst = max(d_st, d_in) / eff_reach
            # Gentle linear preference for closer flange + steep penalty near straight-arm boundary (> 0.88)
            reach_cost = 0.12 * r_worst
            if r_worst > 0.88:
                reach_cost += 4.0 * ((r_worst - 0.88) ** 2)
            # Soft inward-adduction penalty on side-mounted humanoid shoulders (avoids jamming shoulder_roll)
            if abs(float(sh[1])) > 0.08:
                inward_y = side_sign * float(ins_flange[1])
                comfort_y = abs(float(sh[1])) + 0.08
                if inward_y < comfort_y:
                    reach_cost += 0.6 * (comfort_y - inward_y)

        # Check obstacle sweep along wrist->palm->fingertip envelope AND standoff->target corridor
        obs_cost = 0.0
        blocked_sweep = False
        if config.obstacle_avoidance and scene is not None and scene.obstacles:
            p_st = np.asarray(c_tcp[:3], dtype=np.float64)
            p_flg = np.asarray(c_flange[:3], dtype=np.float64)
            finger_tip_st = None
            if profile.finger_length_m > 0.015:
                R_c = quat_to_matrix(c_tcp[3:7])
                # For lateral palm-normal tools, extended fingers protrude along +X_tcp (left) or -X_tcp (right);
                # for axial tools (top_down/front/side), fingers protrude along +Z_tcp.
                if c_mode == "lateral":
                    f_axis = R_c[:, 0] * side_sign
                else:
                    f_axis = R_c[:, 2]
                finger_tip_st = p_st + float(profile.finger_length_m) * f_axis
            for obs in scene.obstacles:
                oc = np.asarray(obs.center, dtype=np.float64)
                d_sweep = min(
                    segment_to_point_distance(p_st, target_pos_base, oc),
                    segment_to_point_distance(p_flg, p_st, oc),
                )
                if finger_tip_st is not None:
                    d_sweep = min(
                        d_sweep,
                        segment_to_point_distance(p_st, finger_tip_st, oc),
                        float(np.linalg.norm(finger_tip_st - oc)),
                    )
                hard_clear = obs.radius_m + 0.025
                min_clear = obs.radius_m + hand_r
                if d_sweep < hard_clear:
                    blocked_sweep = True
                    break
                if d_sweep < min_clear + 0.05:
                    obs_cost += 2.5 * ((min_clear + 0.05 - d_sweep) / max(0.05, min_clear + 0.05 - hard_clear))
        if blocked_sweep:
            continue

        # Continuity hysteresis bonus to avoid oscillating between near-tied angles
        cont_bonus = 0.0
        if prev_mode and c_mode == prev_mode:
            if prev_dir is None and c_dir is None:
                cont_bonus = -0.02
            elif prev_dir is not None and c_dir is not None:
                dot = (
                    c_dir[0] * prev_dir[0]
                    + c_dir[1] * prev_dir[1]
                    + c_dir[2] * prev_dir[2]
                )
                if dot >= 0.98:
                    cont_bonus = -0.035

        score = bias + reach_cost + obs_cost + cont_bonus
        if score < best_score:
            best_score = score
            best_choice = (c_mode, c_dir, c_tilt)

    if best_choice is None:
        return rec_mode, profile.approach_dir, rec_tilt, closing_hint
    b_mode, b_dir, b_tilt = best_choice
    return b_mode, b_dir, b_tilt, (closing_hint if b_mode == "top_down" else None)


def _object_edge_adjustments(
    target_pos_base: np.ndarray,
    approach_dir: np.ndarray,
    tcp_quat: tuple[float, float, float, float],
    profile: EEFProfile,
    *,
    approach_mode: str,
    geometry_3d: ObjectGeometry3D | None,
) -> tuple[float, np.ndarray]:
    """Compute generic 3D edge-aware standoff pullback and finger-side lateral shift.

    Uses the foreground 3D point-cloud bounds (`bounds_min_base`, `bounds_max_base`)
    in the robot control frame so:
    1. `front_pullback_m` anchors `standoff_m` on the object's true front surface
       (even when transparent plastic or object thickness places `target_pos_base`
       deeper inside the body), ensuring fingertips never poke the object during
       `approach`.
    2. For asymmetric side-palm hands (`|flange_x_in_tcp| >= 2.5 cm`) performing
       axial forward/side insertion, `lateral_shift_base` shifts the TCP outward
       along the finger-wall normal just enough so the straight fingers glide
       >= 1.5 cm outside the object's real outer wall (adapting automatically to
       narrow bottles, rotated square bottles, mugs, and wide boxes).
    """
    zero_shift = np.zeros(3, dtype=np.float64)
    if (
        geometry_3d is None
        or geometry_3d.bounds_min_base is None
        or geometry_3d.bounds_max_base is None
    ):
        return 0.0, zero_shift

    lo = np.asarray(geometry_3d.bounds_min_base, dtype=np.float64)
    hi = np.asarray(geometry_3d.bounds_max_base, dtype=np.float64)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return 0.0, zero_shift

    # 1. Front-surface pullback along the approach axis (horizontal projection for
    #    side/front/lateral approaches so an elevated bottle cap doesn't over-pull
    #    axial insertion, full 3D projection for steep/top-down approaches).
    d_raw = np.asarray(approach_dir, dtype=np.float64)
    if abs(float(d_raw[2])) < 0.5 and math.hypot(float(d_raw[0]), float(d_raw[1])) > 1e-4:
        d_proj = unit_vector([float(d_raw[0]), float(d_raw[1]), 0.0], fallback=(1.0, 0.0, 0.0))
    else:
        d_proj = unit_vector(d_raw, fallback=(0.0, 0.0, -1.0))
    front_corner = np.where(d_proj >= 0.0, lo, hi)
    front_pullback_m = max(
        0.0,
        min(0.10, float(np.dot(target_pos_base - front_corner, d_proj))),
    )

    # 2. Finger-side outer-edge clearance for asymmetric side-palm hands (e.g. dexterous
    #    hands whose palm/4-fingers sit offset along +/-X_tcp from the grasp pocket).
    #    Symmetric parallel grippers / suction cups have `flange_in_tcp[0] == 0` -> zero shift.
    lateral_shift = zero_shift
    if approach_mode in ("side", "front"):
        T_flange_tcp = pose_to_matrix(profile.tcp_offset)
        flange_in_tcp = -(T_flange_tcp[:3, :3].T @ T_flange_tcp[:3, 3])
        palm_x = float(flange_in_tcp[0])
        if abs(palm_x) >= 0.025:
            finger_sign = 1.0 if palm_x > 0.0 else -1.0
            R_tcp = quat_to_matrix(tcp_quat)
            finger_dir = finger_sign * R_tcp[:, 0]
            outer_corner = np.where(finger_dir >= 0.0, hi, lo)
            outer_half_w = max(
                0.0,
                min(0.065, float(np.dot(outer_corner - target_pos_base, finger_dir))),
            )
            pad_clear = max(0.015, abs(palm_x) - 0.020)
            needed = max(0.0, min(0.035, outer_half_w + 0.015 - pad_clear))
            if needed > 1e-4:
                lateral_shift = needed * finger_dir

    return front_pullback_m, lateral_shift


def compute_approach_tcp_pose(
    target_pos_base: np.ndarray,
    live_tcp_pose: tuple[float, ...],
    profile: EEFProfile,
    config: Config,
    *,
    arm: str = "",
    approach_mode_override: str | None = None,
    approach_dir_override: Sequence[float] | None = None,
    approach_tilt_override: float | None = None,
    closing_axis_hint: tuple[float, float, float] | None = None,
    geometry_3d: ObjectGeometry3D | None = None,
) -> tuple[tuple[float, ...], tuple[float, float, float]]:
    """Compute the pre-grasp TCP pose in `base_link` and the unit approach direction."""
    sh, _ = arm_reach_spec(config, arm)
    eff_mode = approach_mode_override or profile.approach_mode
    eff_tilt = float(profile.approach_tilt_rad if approach_tilt_override is None else approach_tilt_override)
    eff_custom_dir = approach_dir_override if approach_dir_override is not None else profile.approach_dir
    approach_dir = compute_approach_direction(
        approach_mode=eff_mode,
        target_pos_base=target_pos_base,
        current_tcp_pos_base=live_tcp_pose[:3],
        custom_dir=eff_custom_dir,
        approach_tilt_rad=eff_tilt,
        shoulder_origin_base=sh,
    )

    if profile.orientation_mode == "position_only":
        tcp_quat = live_tcp_pose[3:7]
    elif profile.preferred_orientation is not None:
        tcp_quat = profile.preferred_orientation
    else:
        tcp_quat = build_approach_rotation(
            approach_dir,
            approach_mode=eff_mode,
            closing_axis_hint=closing_axis_hint,
            current_tcp_quat=live_tcp_pose[3:7],
            roll_rad=profile.roll_rad,
        )

    front_pullback_m, lateral_shift = _object_edge_adjustments(
        target_pos_base,
        approach_dir,
        tcp_quat,
        profile,
        approach_mode=eff_mode,
        geometry_3d=geometry_3d,
    )
    tcp_pos = (
        target_pos_base
        - (profile.standoff_m + front_pullback_m) * approach_dir
        + lateral_shift
    )
    tcp_pose = (float(tcp_pos[0]), float(tcp_pos[1]), float(tcp_pos[2]), *tcp_quat)
    return tcp_pose, (float(approach_dir[0]), float(approach_dir[1]), float(approach_dir[2]))


def compute_insert_tcp_pose(
    base_tcp_pose: tuple[float, ...],
    *,
    insert_depth_m: float,
    offset_tcp: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_tcp: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, ...]:
    """Apply TCP-frame fine alignment offset and axial insertion along `+Z_tcp`."""
    T_base_tcp = pose_to_matrix(base_tcp_pose)
    T_delta = np.eye(4, dtype=np.float64)
    # Apply fine rotation (droll, dpitch, dyaw) in TCP frame if requested
    dr, dp, dy = rot_tcp
    if abs(dr) > 1e-9 or abs(dp) > 1e-9 or abs(dy) > 1e-9:
        R_d = (
            axis_angle_to_matrix((0.0, 0.0, 1.0), dy)
            @ axis_angle_to_matrix((0.0, 1.0, 0.0), dp)
            @ axis_angle_to_matrix((1.0, 0.0, 0.0), dr)
        )
        T_delta[:3, :3] = R_d
    # TCP local translation: fine lateral/axial offset + insertion along +Z_tcp
    T_delta[:3, 3] = [
        float(offset_tcp[0]),
        float(offset_tcp[1]),
        float(offset_tcp[2]) + float(insert_depth_m),
    ]
    return matrix_to_pose(T_base_tcp @ T_delta)


def compute_retreat_tcp_pose(
    live_tcp_pose: tuple[float, ...],
    *,
    distance_m: float,
    direction: str = "up",
) -> tuple[float, ...]:
    """Compute retreat TCP pose keeping grasp orientation unchanged."""
    cur = validate_pose7(live_tcp_pose)
    mode = (direction or "up").strip().lower()
    if mode == "axial":
        R_tcp = quat_to_matrix(cur[3:7])
        back = -R_tcp[:, 2]
        pos = np.array(cur[:3], dtype=np.float64) + float(distance_m) * back
    elif mode == "up":
        pos = np.array([cur[0], cur[1], cur[2] + float(distance_m)], dtype=np.float64)
    else:
        raise ValueError(f"未知的 retreat direction: {direction!r}，可选 'up' 或 'axial'")
    return (float(pos[0]), float(pos[1]), float(pos[2]), *cur[3:7])


# ── Main per-tick control law ────────────────────────────────────────────────


def _reanchor_pose(
    anchor: tuple[float, ...] | None,
    live: tuple[float, ...],
    config: Config,
) -> tuple[float, ...]:
    """Single auditable re-anchor check used by both flange-space and TCP-space stepping."""
    if anchor is None:
        return live
    pos_drift, rot_drift = pose_distance(anchor, live)
    if pos_drift > config.reanchor_pos_m or rot_drift > config.reanchor_rot_rad:
        return live
    return anchor


def _sync_command_anchor(state: State, live_tcp: tuple[float, ...], config: Config) -> tuple[float, ...]:
    state.cmd_tcp_pose = _reanchor_pose(state.cmd_tcp_pose, live_tcp, config)
    return state.cmd_tcp_pose


def _check_stuck(
    state: State,
    live_tcp: tuple[float, ...],
    config: Config,
    dt: float,
    *,
    pos_err: float | None = None,
    rot_err: float | None = None,
    goal_flange: tuple[float, ...] | None = None,
) -> str:
    if state.stuck_anchor_pose is None:
        state.stuck_anchor_pose = live_tcp
        state.stuck_for_s = 0.0
        return ""
    pos_moved, rot_moved = pose_distance(state.stuck_anchor_pose, live_tcp)
    if pos_moved >= config.stuck_min_progress_m or rot_moved >= config.stuck_min_progress_rad:
        state.stuck_anchor_pose = live_tcp
        state.stuck_for_s = 0.0
        return ""
    state.stuck_for_s += dt
    if state.stuck_for_s >= config.stuck_timeout_s:
        detail = ""
        if pos_err is not None and rot_err is not None:
            detail = f"（剩余误差 {pos_err * 1000:.1f} mm / {math.degrees(rot_err):.1f}°"
            if goal_flange is not None:
                live_f = tcp_to_flange(live_tcp, state.profile.tcp_offset)
                detail += (
                    f"，当前法兰 [{live_f[0]:.3f},{live_f[1]:.3f},{live_f[2]:.3f}]"
                    f" -> 目标法兰 [{goal_flange[0]:.3f},{goal_flange[1]:.3f},{goal_flange[2]:.3f}]"
                )
            detail += "）"
        return (
            f"机械臂连续 {state.stuck_for_s:.1f} s 无明显位移进展{detail}"
            "（可能被关节限位、奇异位形、自碰撞检测或底层保护拦截）"
        )
    return ""


def _tapered_linear_speed(pos_err: float, max_speed: float, config: Config) -> float:
    if config.slow_distance_m <= 1e-6 or pos_err >= config.slow_distance_m:
        return max_speed
    frac = max(0.0, pos_err / config.slow_distance_m)
    return max(min(config.min_linear_speed_m_s, max_speed), max_speed * frac)


def _lowest_tool_z(tcp_pose: tuple[float, ...], profile: EEFProfile) -> float:
    """Estimate the lowest world-Z point of the hand/gripper (palm center, lower
    envelope edge, and extended fingertips) so table-edge clearance checks protect
    the actual fingertips rather than only the wrist or palm center."""
    z_tcp = float(tcp_pose[2])
    R_tcp = quat_to_matrix(tcp_pose[3:7])
    z_axis_z = float(R_tcp[2, 2])
    tip_z = z_tcp + z_axis_z * max(0.0, float(profile.finger_length_m))
    # Lower edge of palm/pinky sits ~envelope_radius below TCP when palm is horizontal
    palm_lower_z = z_tcp - max(0.0, float(profile.envelope_radius_m))
    tip_lower_z = tip_z - 0.5 * max(0.0, float(profile.envelope_radius_m))
    return min(z_tcp, tip_z, palm_lower_z, tip_lower_z)


def _pose_reached(
    live_tcp: tuple[float, ...],
    goal_tcp: tuple[float, ...],
    profile: EEFProfile,
    config: Config,
    *,
    mode: str = "",
    stuck_for_s: float = 0.0,
) -> tuple[bool, float, float]:
    pos_err, rot_err = pose_distance(live_tcp, goal_tcp)
    # Normal arrival uses the crisp `config.pos_tolerance_m` (15 mm) so full insert depth
    # is achieved whenever the arm can reach it. If close-range `align_and_insert` stalls
    # for >= 1.2 s under humanoid gravity droop while already within 22 mm / 6.9 deg,
    # accept arrival cleanly instead of timing out at 5 s and skipping `grasp`.
    droop_settled = mode == MODE_ALIGN_INSERT and stuck_for_s >= 1.2
    pos_tol = max(config.pos_tolerance_m, 0.022) if droop_settled else config.pos_tolerance_m
    rot_tol = max(config.rot_tolerance_rad, 0.12) if droop_settled else config.rot_tolerance_rad
    rot_ok = (profile.orientation_mode == "position_only") or (rot_err <= rot_tol)
    return (pos_err <= pos_tol and rot_ok), pos_err, rot_err


def _drive_toward_goal(
    *,
    state: State,
    live_tcp: tuple[float, ...],
    goal_tcp: tuple[float, ...],
    status: str,
    reason: str,
    max_linear_speed: float,
    config: Config,
    dt: float,
    allow_arrival: bool = True,
    target_pos_base: tuple[float, float, float] | None = None,
    approach_dir: tuple[float, float, float] | None = None,
    scene: SceneSnapshot | None = None,
    check_obstacles: bool = False,
) -> Decision:
    # Convert goal TCP -> flange and verify safety BEFORE moving a millimetre.
    goal_flange = tcp_to_flange(goal_tcp, state.profile.tcp_offset)
    is_contact = state.mode == MODE_ALIGN_INSERT or (
        state.mode == MODE_PLACE and state.place_stage == "descend"
    )
    violation = _check_pose_safety(
        goal_tcp,
        goal_flange,
        state.profile,
        config,
        arm=state.arm,
        allow_table_z_recovery_from=live_tcp,
        scene=scene,
        check_obstacles=check_obstacles,
        contact_zone=is_contact,
    )
    if violation:
        state.failed_reason = violation
        state.phase = FAILED
        return Decision(
            flange_pose=None,
            status=FAILED,
            reason=violation,
            tcp_pose_goal=goal_tcp,
            target_pos_base=target_pos_base,
        )

    reached, pos_err, rot_err = _pose_reached(
        live_tcp,
        goal_tcp,
        state.profile,
        config,
        mode=state.mode,
        stuck_for_s=state.stuck_for_s,
    )
    if reached and allow_arrival:
        state.settled_for_s += dt
        if state.settled_for_s >= config.settle_s:
            state.arrived = True
            state.phase = ARRIVED
            handoff_dict = None
            if state.mode == MODE_APPROACH and target_pos_base is not None and approach_dir is not None:
                snap = HandoffSnapshot(
                    target=state.target,
                    frame=state.frame,
                    target_position_base=target_pos_base,
                    target_extent_m=state.tracker.extent_m,
                    tcp_pose_base=live_tcp,
                    flange_pose_base=tcp_to_flange(live_tcp, state.profile.tcp_offset),
                    approach_dir_base=approach_dir,
                    standoff_m=state.profile.standoff_m,
                    recommended_insert_m=state.profile.insert_depth_m,
                    profile_name=state.profile.name,
                    arm=state.arm,
                    approach_mode=state.resolved_approach_mode or state.profile.approach_mode,
                    approach_tilt_rad=(
                        float(state.resolved_approach_tilt_rad)
                        if state.resolved_approach_tilt_rad is not None
                        else float(state.profile.approach_tilt_rad)
                    ),
                    object_geometry=(
                        state.tracker.geometry_3d.to_dict()
                        if state.tracker.geometry_3d is not None
                        else None
                    ),
                )
                state.last_handoff = snap
                handoff_dict = snap.to_dict()
            # Emit one final exact settle frame so downstream settles cleanly,
            # then subsequent ticks return values=None.
            return Decision(
                flange_pose=goal_flange,
                status=ARRIVED,
                reason=f"已到位（位置误差 {pos_err * 1000:.1f} mm，姿态误差 {math.degrees(rot_err):.1f}°）",
                tcp_pose_goal=goal_tcp,
                target_pos_base=target_pos_base,
                position_error_m=round(pos_err, 5),
                rotation_error_rad=round(rot_err, 5),
                handoff=handoff_dict,
            )
        # Still settling: hold goal smoothly
        state.cmd_tcp_pose = goal_tcp
        return Decision(
            flange_pose=goal_flange,
            status=status,
            reason=f"到位稳定确认中（{state.settled_for_s:.2f}/{config.settle_s:.2f}s）",
            tcp_pose_goal=goal_tcp,
            target_pos_base=target_pos_base,
            position_error_m=round(pos_err, 5),
            rotation_error_rad=round(rot_err, 5),
        )

    state.settled_for_s = 0.0
    stuck = _check_stuck(
        state,
        live_tcp,
        config,
        dt,
        pos_err=pos_err,
        rot_err=rot_err,
        goal_flange=goal_flange,
    )
    if stuck:
        state.failed_reason = stuck
        state.phase = FAILED
        return Decision(
            flange_pose=None,
            status=FAILED,
            reason=stuck,
            tcp_pose_goal=goal_tcp,
            target_pos_base=target_pos_base,
            position_error_m=round(pos_err, 5),
            rotation_error_rad=round(rot_err, 5),
        )

    # Check arrival & drive smoothly toward goal.
    # For large-range APPROACH / TRANSIT motions, interpolate in FLANGE space with
    # angular progress synchronized to linear progress: on humanoid arms starting
    # straight down at their sides, rotating a 10 cm TCP offset 90° faster than
    # translation pulls the wrist flange backward behind the shoulder (-X) and traps
    # CLIK in an elbow-behind-back branch. For precision INSERTING / RETREATING,
    # keep strict linear TCP-space stepping so fingertips travel straight along +Z.
    live_flange = tcp_to_flange(live_tcp, state.profile.tcp_offset)
    if state.mode == MODE_APPROACH:
        raw_anchor_flange = (
            tcp_to_flange(state.cmd_tcp_pose, state.profile.tcp_offset)
            if state.cmd_tcp_pose is not None
            else None
        )
        anchor_flange = _reanchor_pose(raw_anchor_flange, live_flange, config)
        flange_err_p, flange_err_r = pose_distance(anchor_flange, goal_flange)
        speed = _tapered_linear_speed(max(pos_err, flange_err_p), max_linear_speed, config)
        step_lin = max(1e-4, speed * max(dt, 1e-3))
        step_ang = max(1e-4, config.max_angular_speed_rad_s * max(dt, 1e-3))
        if flange_err_p > 0.02:
            steps_lin = flange_err_p / step_lin
            step_ang = min(step_ang, max(0.015, flange_err_r / max(1.0, steps_lin)))
        next_flange = step_pose_toward(
            anchor_flange,
            goal_flange,
            max_linear_step_m=step_lin,
            max_angular_step_rad=step_ang,
        )
        next_tcp = flange_to_tcp(next_flange, state.profile.tcp_offset)
    else:
        anchor = _sync_command_anchor(state, live_tcp, config)
        speed = _tapered_linear_speed(pos_err, max_linear_speed, config)
        step_lin = max(1e-4, speed * max(dt, 1e-3))
        step_ang = max(1e-4, config.max_angular_speed_rad_s * max(dt, 1e-3))
        next_tcp = step_pose_toward(
            anchor,
            goal_tcp,
            max_linear_step_m=step_lin,
            max_angular_step_rad=step_ang,
        )
        next_flange = tcp_to_flange(next_tcp, state.profile.tcp_offset)
    step_violation = _check_pose_safety(
        next_tcp,
        next_flange,
        state.profile,
        config,
        arm=state.arm,
        allow_table_z_recovery_from=live_tcp,
        scene=scene,
        check_obstacles=check_obstacles,
        contact_zone=is_contact,
    )
    if step_violation:
        state.failed_reason = step_violation
        state.phase = FAILED
        return Decision(
            flange_pose=None,
            status=FAILED,
            reason=step_violation,
            tcp_pose_goal=goal_tcp,
            target_pos_base=target_pos_base,
        )

    state.cmd_tcp_pose = next_tcp
    state.phase = status
    return Decision(
        flange_pose=next_flange,
        status=status,
        reason=reason,
        tcp_pose_goal=goal_tcp,
        target_pos_base=target_pos_base,
        position_error_m=round(pos_err, 5),
        rotation_error_rad=round(rot_err, 5),
    )


def _adjust_upright_target_pos(
    target_pos: np.ndarray,
    geom: ObjectGeometry3D | None,
    scene: SceneSnapshot | None,
) -> np.ndarray:
    """Pull overhead-biased upper-shoulder depth down to true 3D mid-body on upright objects.

    Floored at +7.5 cm above the detected tabletop so short upright bottles/cups are
    grasped near their lower-mid centre of mass while `align_and_insert`'s horizontal
    level-insert & fingertip clearance guard protects the tabletop.
    """
    if (
        scene is not None
        and scene.table is not None
        and geom is not None
        and not geom.lying_flat
        and geom.height_above_table_m is not None
        and geom.height_above_table_m >= 0.08
    ):
        waist_z = max(
            float(scene.table.z_m) + 0.075,
            float(scene.table.z_m) + 0.48 * float(geom.height_above_table_m),
        )
        if float(target_pos[2]) > waist_z:
            return np.array(
                [float(target_pos[0]), float(target_pos[1]), waist_z],
                dtype=np.float64,
            )
    return target_pos


def compute_place_poses(
    live_tcp: tuple[float, ...],
    *,
    held: HeldPayload,
    relation: str,
    offset_xyz: tuple[float, float, float],
    release_clearance_m: float,
    profile: EEFProfile,
    config: Config,
    arm: str = "",
    scene: SceneSnapshot | None = None,
    dest_pos: tuple[float, float, float] | np.ndarray | None = None,
    dest_extent_2d: tuple[float, float] | None = None,
    dest_geom_3d: ObjectGeometry3D | None = None,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None, dict[str, Any] | None, str]:
    """Compute safe `(hover_tcp, release_tcp, summary, error)` for `MODE_PLACE`.

    Generalizes across dexterous hands, parallel grippers, and suction cups by
    solving for the held object's center (`obj_in_tcp`) and bottom support plane
    (`bottom_offset_z`) rather than assuming the object sits at TCP origin.
    """
    rel = str(relation or "on").strip().lower()
    if rel not in PLACE_RELATIONS:
        return None, None, None, f"不支持的 place relation={relation!r}（可选：{', '.join(PLACE_RELATIONS)}）"

    table_z: float | None = None
    if scene is not None and scene.table is not None:
        table_z = float(scene.table.z_m)
    elif config.explicit_min_table_z and not config.table_z_floor_unconfigured:
        table_z = float(config.min_table_z_m)

    if dest_pos is None and rel != "table":
        return None, None, None, f"relation={rel!r} 需要目标物体坐标"
    if table_z is None and rel in ("table", "left_of", "right_of", "front_of"):
        return None, None, None, "缺少桌面高度信息（深度桌面未就绪且未配置 min_table_z_m），拒绝放置"

    R_live = quat_to_matrix(live_tcp[3:7])
    live_obj = np.array(live_tcp[:3], dtype=np.float64) + R_live @ np.array(held.obj_in_tcp, dtype=np.float64)
    held_w, held_d = float(held.extents_xy[0]), float(held.extents_xy[1])
    held_rad = max(0.5 * max(held_w, held_d), float(profile.envelope_radius_m))

    dest_dx, dest_dy, dest_h, dest_top_z = 0.08, 0.08, 0.04, (table_z or float(live_tcp[2]))
    if dest_pos is not None:
        dp = np.asarray(dest_pos, dtype=np.float64)
        if dest_geom_3d is not None:
            dest_dx = max(0.02, float(dest_geom_3d.extents_3d[0]))
            dest_dy = max(0.02, float(dest_geom_3d.extents_3d[1]))
            dest_h = max(
                0.005,
                float(
                    dest_geom_3d.height_above_table_m
                    if dest_geom_3d.height_above_table_m is not None
                    else dest_geom_3d.extents_3d[2]
                ),
            )
            if table_z is not None and dest_geom_3d.height_above_table_m is not None:
                dest_top_z = table_z + float(dest_geom_3d.height_above_table_m)
            else:
                dest_top_z = max(float(dp[2]) + 0.45 * dest_h, (table_z + 0.005) if table_z is not None else float(dp[2]))
        elif dest_extent_2d is not None:
            w2 = max(0.02, float(dest_extent_2d[0]))
            dest_dx = dest_dy = w2
            dest_h = max(0.005, float(dest_extent_2d[1]))
            dest_top_z = max(float(dp[2]) + 0.45 * dest_h, (table_z + 0.005) if table_z is not None else float(dp[2]))
        else:
            dest_top_z = max(float(dp[2]) + 0.02, (table_z + 0.005) if table_z is not None else float(dp[2]))

        if rel in ("on", "into") and min(held_w, held_d) > max(dest_dx, dest_dy) + 0.04:
            return (
                None,
                None,
                None,
                f"目标放置面过小（目标宽 {max(dest_dx, dest_dy) * 100:.1f} cm < "
                f"持物底宽 {min(held_w, held_d) * 100:.1f} cm），拒绝放置",
            )

    if rel == "table" and dest_pos is None:
        land_x = float(live_obj[0])
        land_y = float(live_obj[1])
        support_z = float(table_z)  # type: ignore[arg-type]
    elif rel == "table" and dest_pos is not None:
        dp = np.asarray(dest_pos, dtype=np.float64)
        land_x = float(dp[0])
        land_y = float(dp[1])
        support_z = float(table_z)  # type: ignore[arg-type]
    elif rel == "on":
        dp = np.asarray(dest_pos, dtype=np.float64)
        land_x = float(dp[0])
        land_y = float(dp[1])
        support_z = float(dest_top_z)
    elif rel == "into":
        dp = np.asarray(dest_pos, dtype=np.float64)
        land_x = float(dp[0])
        land_y = float(dp[1])
        # Lower gently inside wide containers; release right at rim for narrow ones
        # so fingers/jaws never smash into container walls.
        inner_span = min(dest_dx, dest_dy)
        if inner_span >= 2.0 * held_rad + 0.03 and dest_h >= 0.05:
            support_z = float(dest_top_z) - min(0.035, 0.35 * dest_h)
        else:
            support_z = float(dest_top_z)
    else:
        dp = np.asarray(dest_pos, dtype=np.float64)
        shift_x = 0.5 * dest_dx + held_rad + 0.04
        shift_y = 0.5 * dest_dy + held_rad + 0.04
        if rel == "left_of":
            land_x, land_y = float(dp[0]), float(dp[1]) + shift_y
        elif rel == "right_of":
            land_x, land_y = float(dp[0]), float(dp[1]) - shift_y
        else:  # front_of (-X towards robot)
            land_x, land_y = float(dp[0]) - shift_x, float(dp[1])
        support_z = float(table_z)  # type: ignore[arg-type]

    land_x += float(offset_xyz[0])
    land_y += float(offset_xyz[1])
    support_z += float(offset_xyz[2])

    # Preserve upright held orientation; for elongated boxes placed on/into elongated
    # trays, apply a bounded horizontal yaw alignment (<= 40 deg) to match major axes.
    R_place = R_live
    if (
        rel in ("on", "into")
        and held.elongation >= 1.45
        and held.major_axis_xy is not None
        and dest_geom_3d is not None
        and dest_geom_3d.elongation >= 1.45
        and dest_geom_3d.verticality < 0.45
    ):
        dhx, dhy = float(dest_geom_3d.major_axis_base[0]), float(dest_geom_3d.major_axis_base[1])
        # Project held major axis from TCP frame (or base XY fallback) into world XY
        held_world = R_live @ np.array([held.major_axis_xy[0], held.major_axis_xy[1], 0.0], dtype=np.float64)
        hhx, hhy = float(held_world[0]), float(held_world[1])
        if math.hypot(hhx, hhy) < 1e-4:
            hhx, hhy = float(held.major_axis_xy[0]), float(held.major_axis_xy[1])
        if math.hypot(dhx, dhy) > 1e-4 and math.hypot(hhx, hhy) > 1e-4:
            ang_held = math.atan2(hhy, hhx)
            ang_dest = math.atan2(dhy, dhx)
            dyaw = (ang_dest - ang_held + math.pi / 2.0) % math.pi - math.pi / 2.0
            dyaw = max(-math.radians(40.0), min(math.radians(40.0), dyaw))
            if abs(dyaw) > math.radians(5.0):
                R_place = axis_angle_to_matrix(np.array([0.0, 0.0, 1.0], dtype=np.float64), dyaw) @ R_live

    place_quat = matrix_to_quat(R_place)
    obj_world_off = R_place @ np.array(held.obj_in_tcp, dtype=np.float64)
    tcp_x = land_x - float(obj_world_off[0])
    tcp_y = land_y - float(obj_world_off[1])
    clear_m = max(0.0, min(0.10, float(release_clearance_m)))
    tcp_z = support_z + float(held.bottom_offset_z) + clear_m

    # Ensure hand TCP and protruding fingertips respect the tabletop safety margin
    # (contact-zone 5 mm floor + 0.65x closed-finger overhang, matching `align_and_insert`).
    probe_tcp = (tcp_x, tcp_y, tcp_z, *place_quat)
    overhang_z = max(0.0, tcp_z - _min_clearance_z(probe_tcp, profile, finger_scale=0.65))
    eff_margin = min(config.table_margin_m, 0.005)
    floor_z = (
        (float(table_z) + eff_margin + overhang_z)
        if table_z is not None
        else (float(config.min_table_z_m) + overhang_z)
    )
    tcp_z = max(tcp_z, floor_z)

    release_tcp = (tcp_x, tcp_y, tcp_z, *place_quat)
    release_flange = tcp_to_flange(release_tcp, profile.tcp_offset)
    rel_err = _check_pose_safety(
        release_tcp,
        release_flange,
        profile,
        config,
        arm=arm,
        scene=scene,
        check_obstacles=False,
        contact_zone=True,
    )
    if rel_err:
        return None, None, None, f"放置落点不可达或不安全：{rel_err}"

    # Hover point directly above release point (clears tabletop / container rim before descending).
    flange_above_tcp = max(0.0, release_flange[2] - release_tcp[2])
    max_safe_tcp_z = config.workspace_upper[2] - flange_above_tcp - 0.03
    hover_clear = 0.10 if rel == "into" else 0.08
    hover_tcp: tuple[float, ...] | None = None
    for cand_clear in (hover_clear, 0.06, 0.04, 0.02, 0.0):
        cand_z = min(max_safe_tcp_z, max(float(live_tcp[2]) if cand_clear == hover_clear else tcp_z + cand_clear, tcp_z + cand_clear))
        cand_z = max(cand_z, tcp_z)
        cand_tcp = (tcp_x, tcp_y, cand_z, *place_quat)
        cand_fl = tcp_to_flange(cand_tcp, profile.tcp_offset)
        if not _check_pose_safety(
            cand_tcp, cand_fl, profile, config, arm=arm, scene=scene, check_obstacles=False
        ):
            hover_tcp = cand_tcp
            break
    if hover_tcp is None:
        hover_tcp = release_tcp

    summary = {
        "relation": rel,
        "landing_object_base": [round(land_x, 4), round(land_y, 4), round(support_z, 4)],
        "hover_tcp_base": [round(float(v), 4) for v in hover_tcp[:3]],
        "release_tcp_base": [round(float(v), 4) for v in release_tcp[:3]],
        "held_payload": held.to_dict(),
    }
    return hover_tcp, release_tcp, summary, ""


def step(
    *,
    candidates_3d: list[Observation3D] | None,
    live_flange_pose: tuple[float, ...] | None,
    has_extrinsics: bool,
    config: Config,
    state: State,
    dt: float,
    scene: SceneSnapshot | None = None,
) -> Decision:
    """Execute one control tick and return a `Decision`."""
    dt = max(1e-4, float(dt))

    if state.mode == MODE_IDLE:
        return Decision(flange_pose=None, status=IDLE, reason="待命")
    if state.arrived:
        return Decision(flange_pose=None, status=ARRIVED, reason="已完成")
    if state.failed_reason:
        return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)

    # Live flange pose is mandatory for EVERY motion mode (never move blind).
    if live_flange_pose is None:
        return Decision(
            flange_pose=None,
            status=BLIND,
            reason="缺少当前机械臂末端位姿反馈（请连接 ik 的 state/eef 端口）",
        )

    live_flange = validate_pose7(live_flange_pose)
    live_tcp = flange_to_tcp(live_flange, state.profile.tcp_offset)

    # ── Mode 1: RETREAT (pure geometric lift / axial back-off, vision not required) ──
    if state.mode == MODE_RETREAT:
        if state.goal_tcp_pose is None:
            try:
                state.goal_tcp_pose = compute_retreat_tcp_pose(
                    live_tcp,
                    distance_m=state.retreat_distance_m,
                    direction=state.retreat_direction,
                )
            except ValueError as exc:
                state.failed_reason = str(exc)
                state.phase = FAILED
                return Decision(flange_pose=None, status=FAILED, reason=str(exc))
        # Note: RETREAT keeps `check_obstacles=False` inside `armnavi` so the newly grasped
        # object (and its residual depth cluster at the hand) does not deadlock post-grasp
        # vertical lift; environment obstacle + table checks remain enforced downstream by
        # `ik` against the live `scene` payload (which already excludes the target clear radius).
        return _drive_toward_goal(
            state=state,
            live_tcp=live_tcp,
            goal_tcp=state.goal_tcp_pose,
            status=RETREATING,
            reason=f"沿 {state.retreat_direction} 方向回退 {state.retreat_distance_m:.2f} m",
            max_linear_speed=config.retreat_speed_m_s,
            config=config,
            dt=dt,
            allow_arrival=True,
            scene=scene,
            check_obstacles=False,
        )

    # ── Mode 2: ALIGN_AND_INSERT (fine TCP offset + axial insert along +Z_tcp) ──
    if state.mode == MODE_ALIGN_INSERT:
        if config.table_z_floor_unconfigured:
            if not config.auto_table_avoidance:
                state.failed_reason = (
                    "上身/非地面坐标系未配置桌面高度 min_table_z_m，且已关闭深度自动桌面检测，"
                    "无防撞桌保护，拒绝执行精对准插入"
                )
                state.phase = FAILED
                return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)
            if config.require_table_surface and (scene is None or scene.table is None):
                return Decision(
                    flange_pose=None,
                    status=BLIND,
                    reason="未配置固定桌面高度且当前无有效深度桌面估计，静默保持以防撞桌",
                )
        # Optional one-shot lateral visual refinement before computing final insert pose
        # (only when fresh confirmed target exists; blind-zone absence gracefully skips refinement).
        if state.goal_tcp_pose is None:
            base_tcp = live_tcp
            if (
                state.refine_visual
                and has_extrinsics
                and candidates_3d is not None
                and state.last_handoff is not None
            ):
                state.tracker.update(candidates_3d, dt)
                if state.tracker.is_live_confirmed and state.tracker.position is not None:
                    # Apply the same upright tabletop waist-Z adjustment and finger-side
                    # outer-edge clearance as `approach` so visual refinement neither yanks
                    # the hand back up to the bottle cap nor pulls straight fingers back
                    # into the object's outer corner!
                    ref_pos = _adjust_upright_target_pos(
                        state.tracker.position, state.tracker.geometry_3d, scene
                    )
                    R_tcp = quat_to_matrix(base_tcp[3:7])
                    z_axis = R_tcp[:, 2]
                    eff_ins_mode = state.resolved_approach_mode or state.profile.approach_mode
                    _, edge_lat = _object_edge_adjustments(
                        ref_pos,
                        z_axis,
                        (base_tcp[3], base_tcp[4], base_tcp[5], base_tcp[6]),
                        state.profile,
                        approach_mode=eff_ins_mode,
                        geometry_3d=state.tracker.geometry_3d,
                    )
                    ref_pos_eff = ref_pos + edge_lat
                    # Refine lateral offset perpendicular to +Z_tcp toward latest edge-cleared target
                    diff = ref_pos_eff - np.array(base_tcp[:3], dtype=np.float64)
                    lateral = diff - float(np.dot(diff, z_axis)) * z_axis
                    # Clamp refinement to a safe 4 cm neighbourhood so a bad detection cannot yank the arm
                    lat_norm = float(np.linalg.norm(lateral))
                    if lat_norm > 0.04:
                        lateral = lateral * (0.04 / lat_norm)
                    base_tcp = (
                        base_tcp[0] + float(lateral[0]),
                        base_tcp[1] + float(lateral[1]),
                        base_tcp[2] + float(lateral[2]),
                        *base_tcp[3:7],
                    )
            goal_ins = compute_insert_tcp_pose(
                base_tcp,
                insert_depth_m=state.insert_depth_m,
                offset_tcp=state.insert_offset_tcp,
                rot_tcp=state.insert_rot_tcp,
            )
            # For horizontal/side approaches (`approach_mode != 'top_down'`), keep the
            # axial insertion level (`dz >= 0`) instead of plunging downward along the
            # 10 deg approach tilt into the tabletop, and ensure the lowest fingertip/pinky
            # stays cleanly above the detected tabletop throughout insertion.
            if state.profile.approach_mode != "top_down":
                ins_z = max(float(goal_ins[2]), float(base_tcp[2]))
                if scene is not None and scene.table is not None:
                    probe_ins = (goal_ins[0], goal_ins[1], ins_z, *goal_ins[3:7])
                    low_z = _lowest_tool_z(probe_ins, state.profile)
                    min_low_z = scene.table.z_m + config.table_margin_m + 0.025
                    if low_z < min_low_z:
                        ins_z = min(config.workspace_upper[2] - 0.03, ins_z + (min_low_z - low_z))
                goal_ins = (goal_ins[0], goal_ins[1], ins_z, *goal_ins[3:7])
            state.goal_tcp_pose = goal_ins
        return _drive_toward_goal(
            state=state,
            live_tcp=live_tcp,
            goal_tcp=state.goal_tcp_pose,
            status=INSERTING,
            reason=f"精对准并沿 +Z_tcp 推进 {state.insert_depth_m * 1000:.0f} mm",
            max_linear_speed=config.insert_speed_m_s,
            config=config,
            dt=dt,
            allow_arrival=True,
            target_pos_base=state.last_target_base,
            scene=scene,
            check_obstacles=False,
        )

    # ── Mode 2b: PLACE (lock destination -> hover transit -> vertical descend) ──
    if state.mode == MODE_PLACE:
        # Relations that land directly on the tabletop (`table`, `left_of`, `right_of`,
        # `front_of`) ALWAYS require a valid detected tabletop plane or an explicit
        # operator/driver `min_table_z_m` / `table_z_m` — never fall back to the default
        # `base_link` 0.02 m ground floor. `on` / `into` use the destination object's own
        # 3D top height and only require a tabletop plane when `require_table_surface=True`.
        needs_table_surface = (
            state.place_relation in ("table", "left_of", "right_of", "front_of")
            and not config.explicit_min_table_z
        )
        if config.table_z_floor_unconfigured and not config.auto_table_avoidance:
            state.failed_reason = (
                "上身/非地面坐标系未配置桌面高度 min_table_z_m，且已关闭深度自动桌面检测，"
                "无防撞桌保护，拒绝执行放置"
            )
            state.phase = FAILED
            return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)
        if needs_table_surface or (config.table_z_floor_unconfigured and config.require_table_surface):
            if not config.auto_table_avoidance:
                state.failed_reason = (
                    "缺少桌面高度信息（深度桌面自动检测已关闭且未显式配置 min_table_z_m），拒绝执行放置"
                )
                state.phase = FAILED
                return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)
            if scene is None or scene.table is None:
                state.acquiring_for_s += dt
                if state.acquiring_for_s >= config.acquire_timeout_s:
                    state.failed_reason = (
                        f"未显式配置桌面高度 min_table_z_m，且在 {config.acquire_timeout_s:g} s 内"
                        "未能通过深度图检测到有效桌面平面，拒绝放置"
                    )
                    state.phase = FAILED
                    return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)
                return Decision(
                    flange_pose=None,
                    status=BLIND,
                    reason="未配置固定桌面高度且深度图尚未检测到有效桌面平面，静默等待桌面估计",
                )

        held = state.place_held_payload or HeldPayload(arm=state.arm)

        # Stage 0: Lock destination 3D coordinates BEFORE moving the arm over it
        # (so arm/held-object self-occlusion during transit never blinds placement).
        if not state.place_stage:
            dest_pos: tuple[float, float, float] | None = None
            dest_ext: tuple[float, float] | None = None
            dest_geom: ObjectGeometry3D | None = None
            needs_visual = bool(state.target) or state.place_relation != "table"
            if needs_visual:
                if not has_extrinsics:
                    state.failed_reason = "缺少有效的相机手眼外参，拒绝按视觉目标放置"
                    state.phase = FAILED
                    return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)
                if candidates_3d is None:
                    return Decision(
                        flange_pose=None,
                        status=BLIND,
                        reason="视觉检测或深度观测过期/缺失，静默等待确认放置目标",
                    )
                state.tracker.update(candidates_3d, dt)
                if not state.tracker.is_live_confirmed or state.tracker.position is None:
                    state.acquiring_for_s += dt
                    if state.acquiring_for_s >= config.acquire_timeout_s:
                        state.failed_reason = (
                            f"在 {config.acquire_timeout_s:g} s 内未能稳定确认放置目标 {state.target!r} 的 3D 位置"
                        )
                        state.phase = FAILED
                        return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)
                    state.phase = ACQUIRING
                    return Decision(
                        flange_pose=None,
                        status=ACQUIRING,
                        reason=f"正在多帧确认放置目标 {state.target!r}（{state.tracker.state}）",
                    )
                pos_arr = state.tracker.position
                dest_pos = (float(pos_arr[0]), float(pos_arr[1]), float(pos_arr[2]))
                dest_ext = state.tracker.extent_m
                dest_geom = state.tracker.geometry_3d

            hover_tcp, release_tcp, summary, err = compute_place_poses(
                live_tcp,
                held=held,
                relation=state.place_relation,
                offset_xyz=state.place_offset_xyz,
                release_clearance_m=state.place_release_clearance_m,
                profile=state.profile,
                config=config,
                arm=state.arm,
                scene=scene,
                dest_pos=dest_pos,
                dest_extent_2d=dest_ext,
                dest_geom_3d=dest_geom,
            )
            if err or hover_tcp is None or release_tcp is None:
                state.failed_reason = err or "无法计算安全放置位姿"
                state.phase = FAILED
                return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)

            state.place_hover_tcp = hover_tcp
            state.goal_tcp_pose = release_tcp
            state.place_summary = summary
            land = (summary or {}).get("landing_object_base")
            if isinstance(land, list) and len(land) == 3:
                # Represent the landed object's 3D center (strictly >= 5 cm above support_z)
                # so SceneEstimator._detect_table's `pts_z <= target_z - 2.5 cm` filter never
                # discards the supporting tabletop itself when placing on/beside a table!
                center_z = float(land[2]) + max(0.05, 0.5 * float(held.height_m))
                state.last_target_base = (float(land[0]), float(land[1]), center_z)
            state.last_approach_tcp = release_tcp
            state.place_stage = "hover"
            state.settled_for_s = 0.0
            state.stuck_for_s = 0.0
            state.stuck_anchor_pose = None

        assert state.place_hover_tcp is not None and state.goal_tcp_pose is not None

        # Stage 1: Hover transit — first lift vertically if below hover Z so the dangling
        # held object clears tabletop clutter, then translate horizontally (with obstacle bypass).
        if state.place_stage == "hover":
            hover_tcp = state.place_hover_tcp
            horiz_dist = math.hypot(hover_tcp[0] - live_tcp[0], hover_tcp[1] - live_tcp[1])
            hover_dist, hover_rot = pose_distance(live_tcp, hover_tcp)
            rot_ready = (state.profile.orientation_mode == "position_only") or (
                hover_rot <= max(0.15, config.rot_tolerance_rad * 2.0)
            )
            if hover_dist <= max(0.025, config.pos_tolerance_m * 1.5) and rot_ready:
                state.place_stage = "descend"
                state.bypass_waypoints = ()
                state.bypass_tcp = None
                state.bypass_reason = ""
                state.settled_for_s = 0.0
                state.stuck_for_s = 0.0
                state.stuck_anchor_pose = None
            else:
                if live_tcp[2] < hover_tcp[2] - 0.03 and horiz_dist > 0.05:
                    lift_goal = (live_tcp[0], live_tcp[1], hover_tcp[2], *live_tcp[3:7])
                    # Deliberately keep `check_obstacles=False` during the pure vertical
                    # lift at current XY so residual depth points on the held object do not
                    # deadlock lifting clear before horizontal transit obstacle avoidance runs.
                    return _drive_toward_goal(
                        state=state,
                        live_tcp=live_tcp,
                        goal_tcp=lift_goal,
                        status=TRANSIT,
                        reason=f"持物先垂直抬升至安全平移高度 z={hover_tcp[2]:.2f} m",
                        max_linear_speed=config.max_linear_speed_m_s,
                        config=config,
                        dt=dt,
                        allow_arrival=False,
                        target_pos_base=state.last_target_base,
                        scene=scene,
                        check_obstacles=False,
                    )
                # Active 1/2-corner obstacle bypass expanded by carried payload footprint
                if config.obstacle_avoidance and scene is not None and scene.obstacles:
                    p_live = np.array(live_tcp[:3], dtype=np.float64)
                    p_goal = np.array(hover_tcp[:3], dtype=np.float64)
                    carried_r = max(
                        _hand_clearance_radius(state.profile, config),
                        0.5 * max(held.extents_xy) + config.obstacle_margin_m,
                    )
                    blocking = _segment_blocking_obstacle(p_live, p_goal, scene, carried_r)
                    if state.bypass_waypoints:
                        if blocking is None:
                            state.bypass_waypoints = ()
                            state.bypass_tcp = None
                            state.bypass_reason = ""
                        else:
                            while state.bypass_waypoints:
                                p_bp = np.array(state.bypass_waypoints[0][:3], dtype=np.float64)
                                if float(np.linalg.norm(p_live - p_bp)) <= 0.055:
                                    state.bypass_waypoints = state.bypass_waypoints[1:]
                                else:
                                    break
                            state.bypass_tcp = state.bypass_waypoints[0] if state.bypass_waypoints else None
                            if state.bypass_tcp is not None:
                                return _drive_toward_goal(
                                    state=state,
                                    live_tcp=live_tcp,
                                    goal_tcp=state.bypass_tcp,
                                    status=TRANSIT,
                                    reason=state.bypass_reason or "持物绕行环境障碍物中",
                                    max_linear_speed=config.max_linear_speed_m_s,
                                    config=config,
                                    dt=dt,
                                    allow_arrival=False,
                                    target_pos_base=state.last_target_base,
                                    scene=scene,
                                    check_obstacles=True,
                                )
                            state.bypass_reason = ""
                    if blocking is not None and float(np.linalg.norm(p_live - p_goal)) > 0.06:
                        wp_chain, wp_reason = _plan_obstacle_bypass(
                            live_tcp=live_tcp,
                            goal_tcp=hover_tcp,
                            blocking=blocking,
                            scene=scene,
                            profile=state.profile,
                            config=config,
                            arm=state.arm,
                            clearance_r_override=carried_r,
                        )
                        if wp_chain:
                            state.bypass_waypoints = wp_chain
                            state.bypass_tcp = wp_chain[0]
                            state.bypass_reason = wp_reason
                            return _drive_toward_goal(
                                state=state,
                                live_tcp=live_tcp,
                                goal_tcp=wp_chain[0],
                                status=TRANSIT,
                                reason=wp_reason,
                                max_linear_speed=config.max_linear_speed_m_s,
                                config=config,
                                dt=dt,
                                allow_arrival=False,
                                target_pos_base=state.last_target_base,
                                scene=scene,
                                check_obstacles=True,
                            )
                return _drive_toward_goal(
                    state=state,
                    live_tcp=live_tcp,
                    goal_tcp=hover_tcp,
                    status=TRANSIT,
                    reason=f"持物平移至落点正上方悬停位 ({hover_tcp[0]:.2f}, {hover_tcp[1]:.2f}, {hover_tcp[2]:.2f})",
                    max_linear_speed=config.max_linear_speed_m_s,
                    config=config,
                    dt=dt,
                    allow_arrival=False,
                    target_pos_base=state.last_target_base,
                    scene=scene,
                    check_obstacles=True,
                )

        # Stage 2: Smooth vertical descent onto target support surface
        dec = _drive_toward_goal(
            state=state,
            live_tcp=live_tcp,
            goal_tcp=state.goal_tcp_pose,
            status=PLACING,
            reason=f"垂直缓降至放置位（relation={state.place_relation}）",
            max_linear_speed=config.insert_speed_m_s,
            config=config,
            dt=dt,
            allow_arrival=True,
            target_pos_base=state.last_target_base,
            scene=scene,
            check_obstacles=False,
        )
        if dec.status == ARRIVED and state.place_summary is not None:
            dec.handoff = dict(state.place_summary)
        return dec

    # ── Mode 3: APPROACH (visual 3D tracking -> safe transit -> TCP standoff pre-grasp) ──
    if not has_extrinsics:
        state.failed_reason = "缺少有效的相机手眼外参，拒绝视觉抵近（请声明 camera_info.extrinsics 或配置 camera_extrinsics）"
        state.phase = FAILED
        return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)

    if config.table_z_floor_unconfigured and not config.auto_table_avoidance:
        state.failed_reason = (
            "上身/非地面坐标系未配置桌面高度 min_table_z_m（或下游 table_z_m），"
            "且已关闭深度自动桌面检测（auto_table_avoidance=false），无防撞桌保护，拒绝抵近"
        )
        state.phase = FAILED
        return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)

    # When strict tabletop mode (`require_table_surface=True`) is enabled on non-ground
    # frames without explicit `min_table_z_m`, fail closed until a tabletop plane is detected.
    # When `require_table_surface=False` (default, supporting mid-air handover / shelf /
    # table-free scenes), proceed under the ground/workspace hard floor `min_table_z_m` +
    # corridor 3D depth obstacles + `pre_lift` safety clearance.
    if (
        config.table_z_floor_unconfigured
        and config.auto_table_avoidance
        and config.require_table_surface
        and (scene is None or scene.table is None)
    ):
        state.acquiring_for_s += dt
        if state.acquiring_for_s >= config.acquire_timeout_s:
            state.failed_reason = (
                f"上身/非地面坐标系未显式配置桌面高度 min_table_z_m，且在 {config.acquire_timeout_s:g} s 内"
                "未能通过深度图检测到有效桌面平面，无防撞桌保护，拒绝抵近（请确认桌面在深度视野内或配置 min_table_z_m）"
            )
            state.phase = FAILED
            return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)
        return Decision(
            flange_pose=None,
            status=BLIND,
            reason="未配置固定桌面高度且深度图尚未检测到有效桌面平面，静默等待桌面估计",
        )

    if candidates_3d is None:
        return Decision(
            flange_pose=None,
            status=BLIND,
            reason="视觉检测或深度观测过期/缺失，静默保持",
        )

    state.tracker.update(candidates_3d, dt)

    # Refresh close-range terminal lock ONLY when the TCP is genuinely inside the
    # close eye-to-hand arm-occlusion zone (`standoff + 10 cm`, cleared beyond `+14 cm`),
    # so moving a table or object at mid-range never coasts blindly to a stale spot.
    if state.tracker.is_live_confirmed and state.tracker.position is not None:
        tcp_to_target = float(
            np.linalg.norm(np.array(live_tcp[:3], dtype=np.float64) - state.tracker.position)
        )
        if tcp_to_target <= float(state.profile.standoff_m) + 0.10:
            state.terminal_lock_pos = (
                float(state.tracker.position[0]),
                float(state.tracker.position[1]),
                float(state.tracker.position[2]),
            )
            state.terminal_lock_extent = state.tracker.extent_m
        elif tcp_to_target > float(state.profile.standoff_m) + 0.14:
            state.terminal_lock_pos = None
            state.terminal_lock_extent = None

    using_terminal_lock = False
    if not state.tracker.is_drivable:
        if state.terminal_lock_pos is not None:
            # Arm has entered close range and occluded the eye-to-hand camera view;
            # keep driving to the confirmed static target using live FK feedback.
            target_pos = np.array(state.terminal_lock_pos, dtype=np.float64)
            if state.tracker.extent_m is None and state.terminal_lock_extent is not None:
                state.tracker.extent_m = state.terminal_lock_extent
            using_terminal_lock = True
        else:
            state.acquiring_for_s += dt
            if state.tracker.state == LOST:
                state.failed_reason = f"目标 {state.target!r} 丢失超过 {config.max_coast_s:g} s"
                state.phase = FAILED
                return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)
            if state.acquiring_for_s >= config.acquire_timeout_s:
                state.failed_reason = f"在 {config.acquire_timeout_s:g} s 内未稳定确认目标 {state.target!r}"
                state.phase = FAILED
                return Decision(flange_pose=None, status=FAILED, reason=state.failed_reason)
            state.phase = ACQUIRING
            return Decision(
                flange_pose=None,
                status=ACQUIRING,
                reason=f"正在等待稳定确认目标 {state.target!r}（tracker={state.tracker.state}）",
            )
    else:
        assert state.tracker.position is not None
        target_pos = state.tracker.position

    target_pos = _adjust_upright_target_pos(target_pos, state.tracker.geometry_3d, scene)

    target_tuple = (float(target_pos[0]), float(target_pos[1]), float(target_pos[2]))
    eff_mode: str | None = None
    eff_dir: tuple[float, float, float] | None = None
    eff_tilt: float | None = None
    closing_hint: tuple[float, float, float] | None = None
    if state.auto_approach_mode:
        rec_mode, rec_dir, rec_tilt, closing_hint = select_best_approach(
            target_pos,
            live_tcp,
            state.profile,
            config,
            arm=state.arm,
            extent_m=state.tracker.extent_m,
            geometry_3d=state.tracker.geometry_3d,
            scene=scene,
            prev_mode=state.resolved_approach_mode,
            prev_dir=state.resolved_approach_dir,
        )
        same_dir = (
            (rec_dir is None and state.resolved_approach_dir is None)
            or (
                rec_dir is not None
                and state.resolved_approach_dir is not None
                and sum(a * b for a, b in zip(rec_dir, state.resolved_approach_dir)) >= 0.995
            )
        )
        if not state.resolved_approach_mode:
            state.resolved_approach_mode = rec_mode
            state.resolved_approach_dir = rec_dir
            state.resolved_approach_tilt_rad = rec_tilt
            state._auto_mode_flip_streak = 0
        elif (
            rec_mode == state.resolved_approach_mode
            and same_dir
            and abs(rec_tilt - float(state.resolved_approach_tilt_rad or 0.0)) < 1e-3
        ):
            state._auto_mode_flip_streak = 0
        elif state.tracker.is_live_confirmed:
            state._auto_mode_flip_streak += 1
            if state._auto_mode_flip_streak >= _AUTO_MODE_FLIP_FRAMES:
                state.resolved_approach_mode = rec_mode
                state.resolved_approach_dir = rec_dir
                state.resolved_approach_tilt_rad = rec_tilt
                state._auto_mode_flip_streak = 0
        eff_mode = state.resolved_approach_mode
        eff_dir = state.resolved_approach_dir
        eff_tilt = state.resolved_approach_tilt_rad
    approach_tcp, approach_dir = compute_approach_tcp_pose(
        target_pos,
        live_tcp,
        state.profile,
        config,
        arm=state.arm,
        approach_mode_override=eff_mode,
        approach_dir_override=eff_dir,
        approach_tilt_override=eff_tilt,
        closing_axis_hint=closing_hint,
        geometry_3d=state.tracker.geometry_3d,
    )
    # Deadband anti-jitter: suppress sub-centimetre depth noise on stationary targets
    # while tracking real object motion immediately without lag.
    if (
        state.last_approach_tcp is not None
        and state.last_approach_dir is not None
        and config.goal_deadband_m > 0.0
    ):
        dp_goal, dr_goal = pose_distance(state.last_approach_tcp, approach_tcp)
        if dp_goal < config.goal_deadband_m and dr_goal < config.goal_deadband_rad:
            approach_tcp = state.last_approach_tcp
            approach_dir = state.last_approach_dir
    state.last_target_base = target_tuple
    state.last_approach_tcp = approach_tcp
    state.last_approach_dir = approach_dir

    # Pre-lift stage for side-mounted humanoid arms starting well below the target/table
    # (e.g. hanging straight down beside a table at z=-0.55 m while the target sits on a
    # tabletop at z=-0.10 m): instead of driving a diagonal straight up through the underside
    # of the table, first abduct slightly to the shoulder side (staying behind the measured
    # table front edge when available) and lift above target/table height, then glide forward.
    horiz_dist = math.hypot(approach_tcp[0] - live_tcp[0], approach_tcp[1] - live_tcp[1])
    approach_flange = tcp_to_flange(approach_tcp, state.profile.tcp_offset)
    # Fail closed BEFORE lifting the arm if the final standoff pose itself is unreachable
    # or violates workspace/table bounds (avoids lifting the arm for seconds only to abort).
    final_violation = _check_pose_safety(
        approach_tcp,
        approach_flange,
        state.profile,
        config,
        arm=state.arm,
        allow_table_z_recovery_from=live_tcp,
        scene=scene,
        check_obstacles=False,
    )
    if final_violation:
        state.failed_reason = final_violation
        state.phase = FAILED
        return Decision(
            flange_pose=None,
            status=FAILED,
            reason=final_violation,
            tcp_pose_goal=approach_tcp,
            target_pos_base=target_tuple,
        )
    tbl = scene.table if (config.auto_table_avoidance and scene is not None) else None
    if not state.pre_lift_done:
        if state.pre_lift_flange is None:
            sh, max_reach = arm_reach_spec(config, state.arm)
            # Only pre-lift when a REAL tabletop is detected ahead of the robot and
            # the hanging arm starts below tabletop height. Do NOT rely on `tbl.front_x_m`
            # being small: on standing humanoids, the head camera's bottom FOV / chest
            # occlusion hides the near 20-45 cm strip of a belly-close table.
            table_blocks_rise = (
                tbl is not None
                and live_flange_pose[2] < (tbl.z_m + 0.04)
            )
            if (
                max_reach > 1e-6
                and abs(sh[1]) > 0.08
                and table_blocks_rise
                and horiz_dist > 0.16
                and approach_flange[0] > sh[0] + 0.14
            ):
                side_sign = 1.0 if sh[1] >= 0.0 else -1.0
                # Pure coronal side-abduction lift (zero forward X protrusion!) around
                # the shoulder-roll axis `(sh[0], 0.5*(sh[1]+live_flange[1]), sh[2])`.
                # Rotating the resting arm purely sideways keeps the entire arm + 20 cm
                # fingertips at `x <= 0.07 m` (strictly behind any belly-close occluded
                # table edge!) until both wrist AND fingertips sit cleanly above the
                # tabletop, and lets `StreamTracker` transition smoothly to `approach`
                # with 0 collisions and 0 elbow singularity traps.
                piv = np.array(
                    [float(sh[0]), 0.5 * (float(sh[1]) + float(live_flange_pose[1])), float(sh[2])],
                    dtype=np.float64,
                )
                v0 = np.array(
                    [0.0, float(live_flange_pose[1]) - piv[1], float(live_flange_pose[2]) - piv[2]],
                    dtype=np.float64,
                )
                hand_len = math.sqrt(
                    state.profile.tcp_offset[0] ** 2
                    + state.profile.tcp_offset[1] ** 2
                    + state.profile.tcp_offset[2] ** 2
                ) + max(0.0, float(state.profile.finger_length_m))
                req_flange_z = tbl.z_m + max(0.22, hand_len + 0.05)
                req_tip_z = tbl.z_m + config.table_margin_m + 0.105
                best_th = math.radians(78.0)
                if float(np.linalg.norm(v0)) > 0.15:
                    for deg in range(48, 80):
                        th = math.radians(deg)
                        p_th = piv + axis_angle_to_matrix((1.0, 0.0, 0.0), side_sign * th) @ v0
                        z_tip = float(p_th[2]) - hand_len * max(0.0, math.cos(th))
                        if float(p_th[2]) >= req_flange_z and z_tip >= req_tip_z:
                            best_th = th
                            break
                    R_roll = axis_angle_to_matrix((1.0, 0.0, 0.0), side_sign * best_th)
                    p_lift = piv + R_roll @ v0
                    R0 = quat_to_matrix(live_flange_pose[3:7])
                    lift_quat = matrix_to_quat(R_roll @ R0)
                    lift_x, lift_y, lift_z = float(p_lift[0]), float(p_lift[1]), float(p_lift[2])
                else:
                    lift_x = float(sh[0]) + 0.02
                    lift_y = float(sh[1]) + side_sign * (0.45 * max_reach)
                    lift_z = min(config.workspace_upper[2] - 0.05, req_flange_z)
                    lift_quat = live_flange_pose[3:7]

                # Keep inside workspace box & spherical reach envelope
                dv = np.array([lift_x - sh[0], lift_y - sh[1], lift_z - sh[2]], dtype=np.float64)
                dnorm = float(np.linalg.norm(dv))
                if dnorm > 0.96 * max_reach:
                    dv = dv * (0.96 * max_reach / dnorm)
                    lift_x = float(sh[0] + dv[0])
                    lift_y = float(sh[1] + dv[1])
                    lift_z = float(sh[2] + dv[2])
                lift_x = max(config.workspace_lower[0] + 0.02, min(config.workspace_upper[0] - 0.02, lift_x))
                lift_y = max(config.workspace_lower[1] + 0.02, min(config.workspace_upper[1] - 0.02, lift_y))
                lift_z = max(config.workspace_lower[2] + 0.02, min(config.workspace_upper[2] - 0.02, lift_z))
                cand_flange = (lift_x, lift_y, lift_z, *lift_quat)
                cand_tcp = flange_to_tcp(cand_flange, state.profile.tcp_offset)
                if not _check_pose_safety(
                    cand_tcp,
                    cand_flange,
                    state.profile,
                    config,
                    arm=state.arm,
                    allow_table_z_recovery_from=live_tcp,
                    scene=scene,
                    check_obstacles=False,
                ):
                    state.pre_lift_flange = cand_flange
                else:
                    state.pre_lift_done = True
            else:
                state.pre_lift_done = True

        if not state.pre_lift_done and state.pre_lift_flange is not None:
            # Never exit pre_lift while ANY fingertip/pinky edge is still below or near
            # tabletop height — prevents fingertips from hooking under occluded table edges!
            tips_clear_table = (
                tbl is None
                or _lowest_tool_z(live_tcp, state.profile) >= (tbl.z_m + config.table_margin_m + 0.04)
            )
            if live_flange_pose[2] >= state.pre_lift_flange[2] - 0.025 and tips_clear_table:
                state.pre_lift_done = True
                state.pre_lift_flange = None
                state.transit_done = True
            else:
                pre_tcp = flange_to_tcp(state.pre_lift_flange, state.profile.tcp_offset)
                return _drive_toward_goal(
                    state=state,
                    live_tcp=live_tcp,
                    goal_tcp=pre_tcp,
                    status=TRANSIT,
                    reason=(
                        f"在身侧零前探侧展抬臂越过桌面高度（z={state.pre_lift_flange[2]:.2f} m，桌高 {tbl.z_m:.2f} m）再前伸"
                        if tbl is not None
                        else f"先在身侧抬臂越过桌面高度（z={state.pre_lift_flange[2]:.2f} m）再前伸"
                    ),
                    max_linear_speed=config.max_linear_speed_m_s,
                    config=config,
                    dt=dt,
                    allow_arrival=False,
                    target_pos_base=target_tuple,
                    approach_dir=approach_dir,
                    scene=scene,
                    check_obstacles=False,
                )

    # Compute safe transit height ONCE upon entering transit so lifting does not
    # ratchet `transit_z_m` upward on every tick.
    if not state.transit_done and state.transit_z_m is None:
        if horiz_dist <= config.transit_trigger_xy_m:
            state.transit_done = True
        elif (
            state.profile.approach_mode != "top_down"
            and live_tcp[2] <= approach_tcp[2] + config.transit_z_tol_m
        ):
            # Side / front / direct approaches starting below target height (e.g. humanoid
            # arms resting at their sides) rise smoothly directly toward `approach_tcp`
            # rather than over-lifting above the target and folding the elbow into the upper arm.
            state.transit_done = True
        else:
            approach_flange = tcp_to_flange(approach_tcp, state.profile.tcp_offset)
            flange_above_tcp = max(0.0, approach_flange[2] - approach_tcp[2])
            max_safe_tcp_z = config.workspace_upper[2] - flange_above_tcp - 0.03
            clearance = config.transit_clearance_m if state.profile.approach_mode == "top_down" else 0.0
            desired_transit_z = min(
                max_safe_tcp_z,
                max(live_tcp[2], approach_tcp[2]) + clearance,
            )
            candidate_lift = (live_tcp[0], live_tcp[1], desired_transit_z, *approach_tcp[3:7])
            candidate_over = (approach_tcp[0], approach_tcp[1], desired_transit_z, *approach_tcp[3:7])
            if (
                _check_pose_safety(
                    candidate_lift,
                    tcp_to_flange(candidate_lift, state.profile.tcp_offset),
                    state.profile,
                    config,
                    arm=state.arm,
                    scene=scene,
                    check_obstacles=True,
                )
                or _check_pose_safety(
                    candidate_over,
                    tcp_to_flange(candidate_over, state.profile.tcp_offset),
                    state.profile,
                    config,
                    arm=state.arm,
                    scene=scene,
                    check_obstacles=True,
                )
            ):
                desired_transit_z = max(live_tcp[2], approach_tcp[2])
            state.transit_z_m = desired_transit_z

    if not state.transit_done and state.transit_z_m is not None:
        if horiz_dist <= config.transit_exit_xy_m:
            state.transit_done = True
            state.transit_z_m = None
        else:
            # Stage 1a (top_down): lift vertically keeping current orientation first so
            # a downward-pointing gripper clears tabletop clutter before translating in XY.
            # For side/front/direct approaches (e.g. humanoid dexterous hand rising from
            # a relaxed side posture), locking a downward rest wrist while lifting in place
            # jams wrist pitch; smoothly raise & orient directly toward the transit waypoint.
            pure_vertical_lift = (
                state.profile.approach_mode == "top_down"
                and live_tcp[2] < state.transit_z_m - config.transit_z_tol_m
            )
            if pure_vertical_lift:
                transit_goal = (
                    live_tcp[0],
                    live_tcp[1],
                    state.transit_z_m,
                    *live_tcp[3:7],
                )
                transit_reason = f"先保持姿态抬升至安全过渡高度 z={state.transit_z_m:.2f} m"
            else:
                transit_goal = (
                    approach_tcp[0],
                    approach_tcp[1],
                    state.transit_z_m,
                    *approach_tcp[3:7],
                )
                transit_reason = f"沿安全过渡高度 z={state.transit_z_m:.2f} m 平移并调整抓取姿态"
            # If an environment obstacle blocks horizontal transit, hand off to the
            # active 1/2-corner bypass planner right below instead of translating blindly.
            transit_blocked = (
                not pure_vertical_lift
                and config.obstacle_avoidance
                and scene is not None
                and bool(scene.obstacles)
                and _segment_blocking_obstacle(
                    np.array(live_tcp[:3], dtype=np.float64),
                    np.array(transit_goal[:3], dtype=np.float64),
                    scene,
                    _hand_clearance_radius(state.profile, config),
                )
                is not None
            )
            if transit_blocked:
                state.transit_done = True
                state.transit_z_m = None
            else:
                return _drive_toward_goal(
                    state=state,
                    live_tcp=live_tcp,
                    goal_tcp=transit_goal,
                    status=TRANSIT,
                    reason=transit_reason,
                    max_linear_speed=config.max_linear_speed_m_s,
                    config=config,
                    dt=dt,
                    allow_arrival=False,
                    target_pos_base=target_tuple,
                    approach_dir=approach_dir,
                    scene=scene,
                    check_obstacles=True,
                )

    # Active obstacle bypass: when a non-target obstacle blocks `live -> approach_tcp`,
    # lock a safe over-top or lateral detour polyline (1 or 2 corners) until cleared.
    if config.obstacle_avoidance and scene is not None and scene.obstacles:
        p_live = np.array(live_tcp[:3], dtype=np.float64)
        p_goal = np.array(approach_tcp[:3], dtype=np.float64)
        clearance_r = _hand_clearance_radius(state.profile, config)
        blocking = _segment_blocking_obstacle(p_live, p_goal, scene, clearance_r)
        # Keep `bypass_waypoints` synced if an external caller populated `bypass_tcp` directly.
        if not state.bypass_waypoints and state.bypass_tcp is not None:
            state.bypass_waypoints = (state.bypass_tcp,)
        if state.bypass_waypoints:
            if blocking is None:
                state.bypass_waypoints = ()
                state.bypass_tcp = None
                state.bypass_reason = ""
            else:
                # Advance through queued corners as each is reached so a 2-corner arch
                # (`p0 -> wp1 -> wp2 -> p1`) executes the exact validated polyline.
                while state.bypass_waypoints:
                    p_bp = np.array(state.bypass_waypoints[0][:3], dtype=np.float64)
                    if float(np.linalg.norm(p_live - p_bp)) <= 0.055:
                        state.bypass_waypoints = state.bypass_waypoints[1:]
                    else:
                        break
                state.bypass_tcp = state.bypass_waypoints[0] if state.bypass_waypoints else None
                if state.bypass_tcp is not None:
                    return _drive_toward_goal(
                        state=state,
                        live_tcp=live_tcp,
                        goal_tcp=state.bypass_tcp,
                        status=TRANSIT,
                        reason=state.bypass_reason or "绕行环境障碍物中",
                        max_linear_speed=config.max_linear_speed_m_s,
                        config=config,
                        dt=dt,
                        allow_arrival=False,
                        target_pos_base=target_tuple,
                        approach_dir=approach_dir,
                        scene=scene,
                        check_obstacles=True,
                    )
                state.bypass_reason = ""
        if blocking is not None and float(np.linalg.norm(p_live - p_goal)) > 0.06:
            wp_chain, wp_reason = _plan_obstacle_bypass(
                live_tcp=live_tcp,
                goal_tcp=approach_tcp,
                blocking=blocking,
                scene=scene,
                profile=state.profile,
                config=config,
                arm=state.arm,
            )
            if not wp_chain:
                state.failed_reason = (
                    f"前方障碍物 {blocking.label!r} 阻挡抵近路径且无安全无碰绕行航点（已安全停止）"
                )
                state.phase = FAILED
                return Decision(
                    flange_pose=None,
                    status=FAILED,
                    reason=state.failed_reason,
                    tcp_pose_goal=approach_tcp,
                    target_pos_base=target_tuple,
                )
            state.bypass_waypoints = wp_chain
            state.bypass_tcp = wp_chain[0]
            state.bypass_reason = wp_reason
            return _drive_toward_goal(
                state=state,
                live_tcp=live_tcp,
                goal_tcp=state.bypass_tcp,
                status=TRANSIT,
                reason=wp_reason,
                max_linear_speed=config.max_linear_speed_m_s,
                config=config,
                dt=dt,
                allow_arrival=False,
                target_pos_base=target_tuple,
                approach_dir=approach_dir,
                scene=scene,
                check_obstacles=True,
            )

    # Arrival requires a live confirmed observation, OR a close-range terminal lock
    # captured after live confirmation right before the robot's own arm occluded the view.
    terminal_occluded = using_terminal_lock or (
        (not state.tracker.is_live_confirmed) and state.terminal_lock_pos is not None
    )
    allow_arrival = state.tracker.is_live_confirmed or terminal_occluded
    if state.tracker.is_live_confirmed:
        status_note = f"视觉伺服抵近 {state.target}（profile={state.profile.name}, standoff={state.profile.standoff_m:.2f}m）"
    elif terminal_occluded:
        status_note = f"近距手臂自遮挡，已锁定确认 3D 目标完成抵近（standoff={state.profile.standoff_m:.2f}m）"
    else:
        status_note = f"目标短暂遮挡滑行中（{state.tracker.state}），保持缓慢抵近"
    return _drive_toward_goal(
        state=state,
        live_tcp=live_tcp,
        goal_tcp=approach_tcp,
        status=APPROACHING,
        reason=status_note,
        max_linear_speed=config.max_linear_speed_m_s,
        config=config,
        dt=dt,
        allow_arrival=allow_arrival,
        target_pos_base=target_tuple,
        approach_dir=approach_dir,
        scene=scene,
        check_obstacles=True,
    )
