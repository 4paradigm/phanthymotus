"""Data structures, status constants, and hardware-limit adoption for navi policy."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from . import coordination as coordination_mod, reactive
from .camera import half_fov as _resolve_half_fov
from .camera import half_vfov as _resolve_half_vfov
from .track import Tracker

# Status values. `arrived` and `stuck` are terminal for one `navigate_to`;
# the rest are things that happen on the way.
APPROACHING = "approaching"
ALIGNING = "aligning"
AVOIDING = "avoiding"
SEARCHING = "searching"
ARRIVED = "arrived"
STUCK = "stuck"
BLIND = "blind"          # no usable observation — distinct from "nothing seen"
FAILED = "failed"        # terminal, and the caller is owed this answer
IDLE = "idle"
WAITING_FOR_DEPTH_MOUNT = "反应式避障：等待深度的配对外参"

# A distance schedule, not online plant identification. Bounds are fixed so a
# stalled chassis cannot learn an ever-larger command or a new speed floor.
ADAPTIVE_FWD_MAX_SCALE = 3.0
ADAPTIVE_FWD_SCALE_RATE = 2.0  # maximum scale change per second
ADAPTIVE_FWD_MAX_DT = 0.2     # a long scheduling gap must not jump the gain


@dataclass
class Config:
    """Everything an operator can turn. Defaults are for a walking humanoid.

    The three distances are **not** independent, and the relation between them
    is the one thing to preserve when tuning:

        obstacle_stop_m  <  stop_distance_m  <  slow_distance_m

    The target is itself an obstacle — it appears in the same depth bands — so
    if `obstacle_stop_m` ever reaches `stop_distance_m` the robot is stopped by
    the very thing it is walking towards, and never arrives.

    They are also measured **from the camera**, not from the front of the robot.
    On a walking humanoid the torso and a swinging leg are both ahead of the
    lens, which is why `obstacle_stop_m` is not as small as the geometry alone
    would suggest.

    Still unvalidated on hardware — see docs/visual-navigation.md.
    """

    stop_distance_m: float = 0.8
    # Arrival may finish this far before the nominal camera-to-target distance.
    # Five centimetres is the generic camera-depth tolerance. Live
    # target/heading requirements still apply; this is not a tolerance for
    # stale or predicted observations. Callers may request zero per action.
    stop_tolerance_m: float = 0.05
    # Estimated (pending real-robot calibration): XY arrival radius for
    # saved-map place navigation, matching typical RTAB-Map localization
    # jitter (~0.1-0.2 m) so the base settles without hunting.
    place_arrival_tolerance_m: float = 0.20
    slow_distance_m: float = 1.0
    obstacle_stop_m: float = 0.6
    reactive_hold_s: float = .8
    reactive_rear_m: float | None = None
    reactive_intrinsics: tuple | None = None
    reactive_vertical_intrinsics: tuple | None = None
    reactive_unregistered_depth: bool = False
    # After the track stays lost past reacquire_grace_s, relax position/width
    # gates and confirm the highest-scoring person candidate via normal
    # confirm_hits continuity.
    reacquire_grace_s: float = 1.5
    # Alignment tolerance for *arriving*.
    #
    # `bearing` is a normalised lateral offset, not an angle: the same sideways
    # step barely moves the frame at 5 m and swings it several tolerances wide
    # at 0.7 m.
    arrive_align_tol: float = 0.30
    # Physical angular cap (~11.5 deg) on arrival alignment so wide-FOV cameras
    # (where 0.30 * half_fov_rad can exceed 17 deg) still turn to face the target.
    arrive_align_max_rad: float = 0.20
    # How long to keep trying to align, once inside the stop distance, before
    # accepting arrival anyway. Spinning for ever in front of the target is a
    # far worse outcome than facing it a little off: the position is what
    # arriving means, the heading is a courtesy.
    arrive_patience_s: float = 3.0
    k_yaw: float = 0.6
    k_pitch: float = 0.6
    k_fwd: float = 0.6
    adaptive_k_fwd: bool = False
    # Optional effective P derived from the downstream Driver's declared yaw
    # response.  Navi never measures or persists a robot-specific plant model;
    # the component that owns the hardware owns that declaration.
    response_yaw_gain: float | None = None
    vx_max: float = 1.0
    vx_min: float = 0.0
    vy_max: float = 1.0
    wy_max: float = 0.0
    wz_max: float = 1.5
    turn_radius_m: float | None = None
    allow_reverse_escape: bool = True
    reverse_escape_speed: float = 0.12
    reverse_escape_max_m: float = 0.35
    reverse_escape_wait_s: float = 1.5
    reverse_escape_clear_m: float = 0.55
    rotate_yaw_tol: float = 0.12
    rotate_yaw_release: float = 0.06
    pitch_align_tol: float = 0.12
    pitch_align_release: float = 0.06
    # Estimated (pending real-robot calibration): hysteresis margin before
    # switching to a nearer target during rotate_to search.
    rotate_switch_margin_m: float = 0.35
    rotate_switch_hits: int = 3
    rotate_assoc_gate: float = 0.50
    head_search_sweep_rad: float = 1.25
    head_search_rate: float = 0.90
    # Optional secondary head actuator (`head_cmd` -> `head_servo`) for
    # coordinated head-base navigation. Disabled (0.0) when unwired.
    head_wy_max: float = 0.0
    head_wz_max: float = 0.0
    head_floor_wy: float = 0.0
    head_floor_wz: float = 0.0
    head_approach_yaw_rad: float = 0.26   # ~15 deg during normal approach
    head_avoid_yaw_rad: float = 0.42      # ~24 deg during obstacle avoidance
    head_obstacle_pitch_down_rad: float = 0.65  # ~37.2 deg total camera pitch-down for near-field obstacles
    head_forward_max_yaw_rad: float = 0.61      # ~35 deg max yaw for forward corridor coverage
    head_forward_max_pitch_down_rad: float = 0.91  # ~52 deg max pitch-down for forward corridor coverage
    # Estimated (pending real-robot calibration): widened head yaw cap (~66 deg),
    # reduced off-axis forward speed cap, and 360-deg LiDAR freshness limit
    # (~6 scans at 10 Hz) when verified LiDAR guards the chassis.
    head_lidar_max_yaw_rad: float = 1.15
    head_lidar_offaxis_vx_max: float = 0.20
    max_lidar_age_ms: int = 1000
    head_k_yaw: float = 0.85
    head_k_pitch: float = 0.45
    head_k_pitch_rad: float = 0.80
    head_yaw_deadband_rad: float = 0.04
    head_pitch_deadband_rad: float = 0.04
    half_vfov_rad: float = 0.666
    # The one place a normalised bearing becomes an angle.
    #
    # `position[0]` from vop is a fraction of the image half-width, **not** a
    # heading — which is why `align_tol` and friends are all in those same
    # normalised units and must stay that way.
    #
    # **A fallback, not the answer.** The camera declares this now
    # (`motus.camera/1`, see `_adopt_camera`); this value is what gets used when
    # nothing upstream says. It is deliberately on the *small* side, because the
    # two failure directions are not symmetric — see `_adopt_camera`.
    #
    # Two consumers, and the second is the one that bites. Splitting the approach
    # velocity between vx and vy needs a real angle, and being 20% out there only
    # makes the arc slightly wide because the yaw loop closes it anyway. But the
    # avoidance corridor is metric, so every tick it converts a half-width back
    # into a column range using this — and being 1.6x out there made the corridor
    # wider than any door.
    half_fov_rad: float = 0.888
    # Sidestep while approaching, and to get out from in front of an obstacle.
    # Turn it off for a base with no lateral degree of freedom — the descriptor
    # pinning vy to zero does that on its own, but this says so in one place.
    use_lateral: bool = True
    # Driver limits fit this rate to the executable bidirectional yaw envelope.
    search_rate: float = 0.6
    # Backstop only. The sweep below is what normally ends a search, because it
    # is behavioural — "I have turned all the way round and it is not here" —
    # whereas a clock says nothing about what the robot did with the time.
    search_timeout_s: float = 30.0
    # **How long the card may go without commanding any motion before the task
    # is declared failed.** This replaces a per-phase wall-clock timeout, and
    # the difference matters: a robot walking steadily towards something far
    # away must never fail for taking a while, while a robot that has emitted
    # nothing for ten seconds has plainly stopped making progress whatever the
    # reason — blind, occluded, refused downstream, deciding nothing.
    #
    # Turning counts as motion. Publishing an all-zero twist does not.
    idle_timeout_s: float = 10.0
    # Upper bound on staying in AVOIDING without translational progress (e.g.
    # repeatedly pivoting in place at a dead-end or blocked doorway).
    blocked_timeout_s: float = 12.0
    # Upper bound on waiting for a static front obstacle to clear while the
    # target is lost (prevents indefinite deadlock when wedged in a dead-end).
    front_hold_timeout_s: float = 20.0
    # After holding stationary for a static front obstacle while the target is
    # lost, allow an in-place escape pivot toward the more open side if turning
    # clearance holds with extra safety padding. None disables escape pivoting.
    front_hold_escape_s: float | None = 2.5
    search_sweep_rad: float = 6.4        # a bit over one full turn
    lost_frames: int = 10
    max_obs_age_ms: int = 500
    max_depth_age_ms: int | None = None
    max_feedback_gap_ms: int = 300
    stuck_window_s: float = 3.0
    stuck_speed_ratio: float = 0.2
    # Confidence needed to **start** following something. Below this a
    # detection may still sustain a track that already exists — see
    # `sustain_confidence`.
    min_confidence: float = 0.35

    # ── the space the robot occupies (see depth.corridor) ────────────────
    # Half the robot's width, in metres, **as the chassis declares it** — the
    # `footprint` block of its descriptor, read by `adopt_limits`. The default
    # here is deliberately wider than any humanoid in this project: a robot that
    # does not say how wide it is must be assumed to be wide, because the error
    # that hurts is believing it is narrow.
    half_width_m: float = 0.35
    # Added to the declared half-width before anything is checked. The footprint
    # a chassis declares is its **static envelope with the arms at rest**, and
    # what hits a doorframe is a swinging arm and a leg mid-stride. This is the
    # difference between "the box the robot is" and "the space to keep clear".
    clearance_margin_m: float = 0.15
    # How much of the corridor has to carry a real depth reading before its
    # clearance is believed. Below `coverage_min` the card stops going forward
    # and says so.
    #
    # **Unknown is not free.** A depth map has holes, and the things that make
    # them — chair legs, table edges, glass — are exactly the things that catch
    # a shoulder. Without this a corridor full of holes reads as an empty one,
    # because every invalid pixel drops silently out of the minimum.
    coverage_min: float = 0.25

    # ── tracking (see track.py) ──────────────────────────────────────────
    # A detection this dim may not create a track, but it may keep one alive if
    # it lands inside the gate. Partial occlusion is exactly what makes a
    # detector lose confidence, so throwing this band away throws away the
    # frames the occlusion produced. ByteTrack's second association.
    #
    # It is only useful to the extent vop publishes that band at all. vop's own
    # `confidence` defaults to 0.3, so the usable low band today is just
    # [0.30, 0.35) — narrow but not empty. Widening it means lowering vop's
    # threshold, which inflates the whole detection stream (vop has no
    # `max_objects` cap and the payload reaches LLM context whole), so that is
    # a measurement to take on hardware rather than a default to change here.
    sustain_confidence: float = 0.15
    # Three of the last five frames before a track may move the robot. The old
    # behaviour was one frame to start and ten to give up — an asymmetry
    # pointing the wrong way, since starting is the direction that moves a
    # robot. (ByteTrack's default is two; this is deliberately stricter,
    # because a wrong start here walks a humanoid at somebody.)
    confirm_hits: int = 3
    confirm_window: int = 5
    # How long a confirmed track may be driven from prediction alone. A person
    # walking across in front of the robot is under a second; past that the
    # extrapolation is a guess, and OC-SORT measured how fast that guess rots —
    # ten frames of coasting can accumulate an error the size of the object.
    max_coast_s: float = 1.2
    # Association gate, as a chi-square on 2 DOF. 9.21 is the 99% contour:
    # generous, because there is only one track and the cost of dropping it is
    # a spurious search.
    gate_chi2: float = 9.21
    # Added to the cost when a candidate's hue disagrees with the track's. A
    # tie-break, never a rejection — see `_gate_cost`.
    hue_mismatch_cost: float = 4.0
    # What the *target* might do that the constant-velocity model does not
    # cover. Our own motion is not in here: it is known, not guessed.
    target_accel_std: float = 1.5      # m/s^2
    range_std_m: float = 0.15
    bearing_std_rad: float = 0.05
    # Measurement noise multiplier when depth had no reading for the object and
    # the track's own range had to stand in. Stops a bearing-only update from
    # asserting a distance it never measured.
    bearingless_std_factor: float = 6.0
    initial_speed_std: float = 1.0     # m/s, before any velocity is observed
    # Physical bound on what the *target* can be doing. See `_clamp_speed` —
    # this is what stops a detection that jumped across the frame from being
    # read as an object moving at 8 m/s.
    max_target_speed: float = 2.5      # m/s
    # How much less the tracker's predict step is trusted when our own motion
    # is the command we sent rather than a measurement. See track._predict.
    commanded_ego_noise_factor: float = 4.0
    # Where to put a target the depth source has never measured, so that it can
    # be tracked in bearing at all. Never used as a distance by the policy —
    # `track.range_known` stays false and `distance` stays None, which is what
    # keeps an assumed number out of the arrival test.
    assumed_range_m: float = 3.0

    # Filled in at start from the downstream descriptor's `min_magnitude` — the
    # robot's own deadband, per axis, in its own units. Left at 0 there is no
    # deadband to work around and every axis is plain proportional control,
    # which is the correct behaviour for a wheeled base.
    #
    # Not operator-editable: it is a reading of the hardware, and a hand-typed
    # copy is a copy that goes stale. See `adopt_limits`.
    floor_vx: float = 0.0
    floor_vy: float = 0.0
    floor_wy: float = 0.0
    floor_wz: float = 0.0
    # **The yaw floor while the robot is already translating**, which on a
    # legged robot is a different number entirely: a gait cycle that is running
    # can be steered a little per step, one that has to be started cannot.
    # Measured on r1_sz — standing, nothing under 1.0 rad/s moves it at all;
    # walking, a commanded 0.05 rad/s is visible. Twenty times smaller.
    #
    # Lifting every yaw command to the standing floor mid-approach overshoots a
    # small correction twenty-fold, reverses, and overshoots again. That is what
    # "the robot weaves left and right on its way to a target it is already
    # facing" turned out to be.
    floor_wz_moving: float = 0.0

    def __post_init__(self):
        for key in ("response_yaw_gain",):
            value = getattr(self, key)
            if value is None:
                continue
            if isinstance(value, bool):
                raise ValueError(f"{key} must be a finite nonnegative number")
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{key} must be a finite nonnegative number") from error
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative number")
            setattr(self, key, value)
        for flag in ("adaptive_k_fwd",):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"{flag} must be a boolean")
        for key, adaptive, maximum in (("k_fwd", self.adaptive_k_fwd, ADAPTIVE_FWD_MAX_SCALE),
                                       ("k_yaw", False, 1.0)):
            if isinstance(getattr(self, key), bool):
                raise ValueError(f"{key} must be finite and nonnegative")
            try:
                base_gain = float(getattr(self, key))
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{key} must be finite and nonnegative") from error
            if not math.isfinite(base_gain) or base_gain < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
            if adaptive and not math.isfinite(base_gain * maximum):
                raise ValueError(f"adaptive {key} and its maximum must be finite and nonnegative")
            setattr(self, key, base_gain)
        for key in ("stop_distance_m", "stop_tolerance_m", "place_arrival_tolerance_m"):
            value = getattr(self, key)
            if isinstance(value, bool):
                raise ValueError(f"{key} must be a finite nonnegative number")
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{key} must be a finite nonnegative number") from error
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative number")
            setattr(self, key, value)
        if not math.isfinite(self.arrival_distance_m):
            raise ValueError("stop_distance_m + stop_tolerance_m must be finite")

    @property
    def arrival_distance_m(self):
        """Maximum camera-to-target range that satisfies the distance test."""
        return self.stop_distance_m + self.stop_tolerance_m


@dataclass
class HeadSearch:
    # The base holds during both sweeps and the return to neutral.
    phase: str = "ready"
    first_side: float = 1.0
    yaw: float = 0.0
    last_rate: float = 0.0
    elapsed: float = 0.0
    had_feedback: bool = False

    @property
    def active(self) -> bool:
        return self.phase in ("first", "second", "center")


@dataclass
class State:
    """What the policy remembers between ticks. Owned by the card, passed in."""

    target: str = ""
    # What the corridor read on the last tick. Kept so the debug overlay can
    # draw the number the decision was made from, rather than measuring the
    # depth map a second time and risking a picture that disagrees with the
    # behaviour it is supposed to explain.
    last_clearance: float = None
    last_coverage: float = 1.0
    tracker: Tracker = field(default_factory=Tracker)
    reactive: reactive.Avoidance = field(default_factory=reactive.Avoidance)
    recovery_stop_ms: int | None = None
    unpaired_front_stop_ms: int | None = None
    unpaired_target_stop_ms: int | None = None
    # What we last asked the chassis to do. Stands in for odometry when none is
    # wired: with a deadband the robot either does roughly the commanded speed
    # or nothing at all, so the command is a serviceable proxy — much better
    # than assuming we are stationary while turning at 1 rad/s.
    commanded: tuple = (0.0, 0.0, 0.0)
    missing_frames: int = 0
    last_seen_side: float = 1.0          # +1 target was right, -1 it was left
    searching_for_s: float = 0.0
    searched_rad: float = 0.0
    commanded_vx: float = 0.0
    adaptive_fwd_scale: float = 1.0
    moving_for_s: float = 0.0
    close_for_s: float = 0.0
    idle_for_s: float = 0.0
    blocked_for_s: float = 0.0
    front_hold_for_s: float = 0.0
    front_hold_escape_side: int = 0
    last_odom_vx: float | None = None
    arrived: bool = False
    pending_stop: Decision | None = None
    # Rotation-only follow mode (`rotate_to`): drives wy (if available) and wz
    # with vx=vy=vz=wx=0.
    mode: str = "navigate"
    rotate_continuous: bool = True
    rotate_search: bool = False
    rotate_actuator: str = "auto"
    rotate_yaw_active: bool = False
    rotate_pitch_active: bool = False
    rotate_hits: int = 0
    rotate_coast_s: float = 0.0
    rotate_bearing: float | None = None
    rotate_pitch: float | None = None
    rotate_dist: float | None = None
    rotate_switch_count: int = 0
    rotate_challenger: tuple | None = None
    rotate_frame: dict | None = None
    rotate_best_error: float = math.inf
    rotate_stalled_s: float = 0.0
    rotate_deadline: float | None = None
    rotate_search_leg_rad: float = 0.0
    rotate_search_dir: float = 0.0
    # Coordinated head-base search state (`head_cmd` secondary output).
    head_search: HeadSearch = field(default_factory=HeadSearch)
    head_obstacle_look: bool = False
    head_avoid_stall_s: float = 0.0
    head_avoid_peek_phase: str = ""
    head_avoid_peek_dir: float = 1.0
    startup_ground_checked: bool = False
    startup_ground_s: float = 0.0
    lidar_cover_hold_s: float = 0.0
    reverse_stuck_s: float = 0.0
    reverse_escape_m: float = 0.0
    reverse_escaping: bool = False
    reverse_cooldown_s: float = 0.0
    # Set once, read forever after: failure is terminal for one navigate_to.
    failed_reason: str = ""
    notes: list = field(default_factory=list)


@dataclass
class MapWaypoint:
    distance_m: float
    yaw_error_rad: float
    at_goal: bool


@dataclass
class Decision:
    """One tick's answer. `values` is None when nothing should be published."""

    values: list | None
    status: str
    reason: str = ""
    distance_m: float | None = None
    bearing: float | None = None
    pitch: float | None = None
    k_fwd_effective: float | None = None
    k_yaw_effective: float | None = None
    observed_front_hold: bool = False
    checked_pivot_wz: float = 0.
    checked_alt_vy: float = 0.
    static_reverse_candidate: bool = False
    place_body_points: np.ndarray | None = None
    # rotate_to decides both outlets from one observation and one target lock.
    head_values: list | None = None

    @property
    def publishes(self) -> bool:
        return self.values is not None


@dataclass
class HeadDecision:
    """One tick's coordinated head command (`head_cmd` -> `head_servo`)."""

    values: list | None
    mode: str
    reason: str = ""
    cam_yaw_rad: float | None = None
    cam_pitch_rad: float | None = None
    desired_yaw_rad: float | None = None

    @property
    def publishes(self) -> bool:
        return self.values is not None


def deadband_for(limits, translating):
    """Use the chassis's moving floors only when the command translates."""
    if translating:
        moving = limits.get("min_magnitude_moving")
        if moving:
            return moving
    return limits.get("min_magnitude")


def apply_deadband(values, min_magnitude) -> list:
    """Lift each axis out of the robot's deadband, or drop it to zero.

    Some robots do nothing at all below a threshold — a legged base has to
    assemble a whole gait cycle, so there may be no "creep slowly" regime.
    Below its threshold the SDK may accept the command while the robot stands
    still, so a policy emitting a smooth ramp towards zero can spend its entire
    life commanding motion and producing none.

    The threshold is the robot's, declared in its descriptor, so this function
    takes it as data rather than knowing any robot's numbers.

    Anything at or above half the threshold is snapped **up**: the policy asked
    for motion and this is the slowest motion available, so rounding down would
    silently discard the request. Below half it is snapped to zero, which is at
    least honest — and the caller can see it did, because the value is 0.

    The cost is coarse control near zero. That is inherent to the robot, not
    something a smoother policy can fix.
    """
    if not min_magnitude:
        return list(values)
    out = []
    for value, floor in zip(values, list(min_magnitude) + [0.0] * len(values)):
        if not floor or value == 0.0:
            out.append(value)
        elif abs(value) >= floor:
            out.append(value)
        elif abs(value) >= floor / 2.0:
            out.append(floor if value > 0 else -floor)
        else:
            out.append(0.0)
    return out


def _twist(vx: float, vy: float, wz: float) -> list:
    """A body twist in `motus.control/1` order: [vx, vy, vz, wx, wy, wz].

    All three are required. They used to be two, and a default on the middle one
    would let the old two-argument calls keep compiling with the yaw rate landing
    on the lateral axis — a robot that strafes when told to turn, from a diff
    that looks harmless.

    `vy` is left of forward, matching every other body frame in this project.
    It is used, not pinned: a base that cannot strafe says so by pinning the
    axis in its descriptor, and `adopt_limits` reads that and sets `vy_max` to
    zero. The policy does not need to know which kind of robot it is on.
    """
    return [vx, vy, 0.0, 0.0, 0.0, wz]


_rotate_twist = coordination_mod._rotate_twist
_clamp = coordination_mod._clamp


# Ceilings are raised to this multiple of the floor when they sit below it.
# 1.5 rather than 1.0 because equality leaves a single commandable speed, which
# is a switch, not a controller — the point is to have somewhere to be
# proportional in.
_CEILING_HEADROOM = 1.5

_STALE_DEPTH_RAMP_START_MS = 750.0
_STALE_DEPTH_RAMP_END_MS = 1500.0
_STALE_DEPTH_MIN_VX = 0.15


def _stale_depth_speed_cap(depth_age_ms, vx_max: float) -> float:
    """Linearly taper the forward speed cap to 0.15 m/s over depth age 750->1500 ms."""
    floor_vx = min(vx_max, _STALE_DEPTH_MIN_VX)
    if (isinstance(depth_age_ms, bool)
            or not isinstance(depth_age_ms, (int, float))
            or not math.isfinite(depth_age_ms)):
        return floor_vx
    span = _STALE_DEPTH_RAMP_END_MS - _STALE_DEPTH_RAMP_START_MS
    frac = min(1.0, max(0.0, (float(depth_age_ms) - _STALE_DEPTH_RAMP_START_MS) / span))
    return vx_max - frac * max(0.0, vx_max - floor_vx)


def _adopt_footprint(config: Config, descriptor: dict) -> list[str]:
    """Take the robot's own width from its descriptor, or stay wide.

    Same move as `min_magnitude`: the chassis knows its dimensions and the
    policy must not hard-code them. A missing declaration is not a reason to
    guess narrow — the corridor simply stays at the conservative default and
    says so, because every failure mode of this number is one-sided. Believing
    the robot is wider than it is costs some unnecessary slowing; believing it
    is narrower puts a shoulder into a doorframe.
    """
    footprint = (descriptor or {}).get("footprint") or {}
    declared = footprint.get("half_width")
    if not isinstance(declared, (int, float)) or declared <= 0:
        if descriptor:
            return [f"下游底盘没有声明 footprint —— 避障走廊按保守的 "
                    f"±{config.half_width_m:g} m 算，可能比实际车宽保守很多"]
        return []
    config.half_width_m = float(declared)
    turn_r = footprint.get("turn_radius_m")
    if (isinstance(turn_r, (int, float)) and not isinstance(turn_r, bool)
            and math.isfinite(turn_r) and float(turn_r) >= config.half_width_m):
        config.turn_radius_m = float(turn_r)
    notes: list[str] = []
    def _pos_dim(value) -> float | None:
        if (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and float(value) > 0.):
            return float(value)
        return None

    half_length = _pos_dim(footprint.get("half_length"))
    if half_length is None:
        # Driver contract (`motus.control/1` footprint) documents `front` / `rear`
        # overhangs; use the conservative symmetric envelope `max(front, rear)` so
        # neither overhang is under-estimated in swept-corner checks.
        overhangs = [v for v in (_pos_dim(footprint.get("front")), _pos_dim(footprint.get("rear"))) if v is not None]
        if overhangs:
            half_length = max(overhangs)
    if half_length is not None:
        config.reactive_rear_m = 2. * half_length
    else:
        notes.append(
            f"底盘 footprint 未声明 half_length 或 front/rear —— 地点导航与后悬扫掠检查按保守 "
            f"half_length=1.5*half_width（±{1.5 * config.half_width_m:g} m）回退，建议底盘显式声明实测车长"
        )
    if footprint.get("source") == "estimate":
        notes.append(f"底盘的 footprint 标注为 estimate（±{declared:g} m），"
                     "不是量出来的，避障余量按此理解")
    return notes


def _adopt_camera(config: Config, declaration: dict) -> list[str]:
    """Take the horizontal field of view from the camera that produced the depth.

    Same move as `_adopt_footprint` and `min_magnitude`: the thing that knows
    declares it, the policy adopts it at start, and anything it had to change or
    assume goes into `info().degraded`. Camera parameters were the last quantity
    here that a human had to copy by hand, and copying it wrong is what made the
    robot refuse doorways.

    **Unlike the footprint, this number's failure modes are not symmetric, and
    neither is safe.** Understate the field of view and the corridor comes out
    too wide, so the robot refuses gaps it fits through — stuck, but nothing is
    hit. Overstate it and the corridor comes out too narrow, so an obstacle
    beside the path is filed as being outside it and a shoulder goes into a
    doorframe. Stuck is recoverable and a collision is not, so a missing
    declaration keeps the conservative fallback rather than guessing wide — and
    says so, because on r1_sz "the robot keeps turning away at the door" was
    diagnosed as a tracking problem first, twice.
    """
    notes: list[str] = []
    if not isinstance(declaration, dict) or not declaration:
        return [f"没拿到相机的 camera_info —— 避障走廊按 half_fov_rad="
                f"{config.half_fov_rad:g} 的保守值算。如果机器人在门口反复转向或"
                f"绕开明明走得过的缝，先检查相机卡片有没有声明 camera_info"]

    angle, source = _resolve_half_fov(declaration)
    if angle is None:
        return [f"相机的 camera_info 里读不到可用的视场角（{source}）—— 走廊按保守的"
                f" half_fov_rad={config.half_fov_rad:g} 算。用 tools/measure_fov.py"
                f" 量一次，填到**那颗镜头的驱动声明**里，不要填到这张卡片上"]

    previous = config.half_fov_rad
    config.half_fov_rad = angle
    vangle, _ = _resolve_half_vfov(declaration)
    if vangle is not None:
        config.half_vfov_rad = vangle
    # Report the adoption whenever it moved the number enough to change a
    # decision. Silence would repeat the original mistake from the other side:
    # an operator who set this by hand is owed the news that the camera
    # overruled them, rather than a card that quietly ignores the setting.
    if abs(angle - previous) > 0.02:
        notes.append(
            f"相机声明的水平半视场角是 {angle:.3f} rad（{source}），已采纳 —— "
            f"卡片配置里的 {previous:.3f} 不再生效。走廊宽度按这个数算，"
            f"两者相差 {abs(angle - previous) / max(previous, 1e-6) * 100:.0f}%")
    if source in ("unknown", "unspecified"):
        notes.append("相机没说这个视场角是量出来的还是猜的（source 缺失）")
    return notes


def adopt_limits(config: Config, descriptor: dict) -> list[str]:
    """Fit the policy's ceilings to the robot that will execute them.

    Returns human-readable notes about anything it had to change, for the card
    to surface in `info().degraded`. Silence would be wrong here: an operator
    who set `vx_max: 0.2` is owed the news that this robot cannot go that slowly,
    rather than a robot that ignores the setting.

    Two directions are handled:

    * **Up, off the deadband.** A ceiling below the Driver-declared floor makes
      the policy's entire output range unexecutable and every nonzero command
      snap to that floor.
    * **Down, into the descriptor's limits.** A ceiling above `limits.upper` is
      a command `ControlSink` rejects, at the full command rate, for the whole
      run.
    """
    notes: list[str] = []
    notes.extend(_adopt_footprint(config, descriptor))
    max_age = ((descriptor or {}).get("rate") or {}).get("max_obs_age_ms")
    if (isinstance(max_age, (int, float)) and not isinstance(max_age, bool)
            and math.isfinite(max_age) and max_age > 0
            and max_age < config.max_obs_age_ms):
        config.max_obs_age_ms = max_age
        notes.append(f"观测有效期已按下游准入上限收紧到 {max_age:g}ms")
    limits = (descriptor or {}).get("limits") or {}
    floors = list(limits.get("min_magnitude") or [])
    lower = list(limits.get("lower") or [])
    upper = list(limits.get("upper") or [])

    # Hardware can disable lateral motion; it cannot override an explicit
    # operator choice to avoid strafing.
    try:
        config.use_lateral = config.use_lateral and not (
            float(lower[1]) == 0.0 and float(upper[1]) == 0.0)
    except (IndexError, TypeError, ValueError):
        pass

    def at(row, index):
        try:
            return abs(float(row[index]))
        except (IndexError, TypeError, ValueError):
            return None

    def signed_at(row, index):
        try:
            return float(row[index])
        except (IndexError, TypeError, ValueError):
            return None

    try:
        low_vx = float(lower[0])
        if math.isfinite(low_vx) and low_vx < 0.0:
            config.vx_min = low_vx
    except (IndexError, TypeError, ValueError):
        pass

    # The three twist axes this policy drives, by their index in the six-wide
    # vector. vz/wx/wy are not here because nothing here produces them.
    for index, name, ceiling_attr, floor_attr in (
            (0, "vx", "vx_max", "floor_vx"),
            (1, "vy", "vy_max", "floor_vy"),
            (5, "wz", "wz_max", "floor_wz")):
        floor = at(floors, index) or 0.0
        setattr(config, floor_attr, floor)
        if index == 5:
            # The moving floor is optional: a chassis that does not declare one
            # keeps the standing floor everywhere, which is the old behaviour
            # and errs towards commanding too much rather than too little.
            moving = at(list(limits.get("min_magnitude_moving") or []), 5)
            config.floor_wz_moving = floor if moving is None else moving
            if moving is not None and moving < floor:
                notes.append(
                    f"行进中偏航下限 {moving:g} 远低于站立时的 {floor:g}，"
                    f"走动时按前者做比例控制")

        # An axis the robot does not have. Pinned lower == upper == 0 is how a
        # descriptor says so, and the policy has to stop asking for it — not
        # because the sink would reject it (it would, loudly) but because the
        # decomposition should put that speed on an axis that exists.
        bound = at(upper, index)
        if bound is not None and at(lower, index) == 0.0 and bound == 0.0:
            if getattr(config, ceiling_attr) > 0:
                notes.append(f"下游底盘没有 {name} 这个自由度，已停用该轴")
            setattr(config, ceiling_attr, 0.0)
            if index == 5 and config.search_rate != 0.0:
                config.search_rate = 0.0
                notes.append("下游底盘没有 wz 这个自由度，已停用搜索转身")
            continue

        ceiling = float(getattr(config, ceiling_attr))
        if floor and ceiling < floor * _CEILING_HEADROOM:
            raised = floor * _CEILING_HEADROOM
            if bound is not None:
                raised = min(raised, bound)
            if raised > ceiling:
                setattr(config, ceiling_attr, raised)
                notes.append(
                    f"{name}_max {ceiling:g} 低于机器人的最小可执行量 {floor:g}，"
                    f"已提到 {raised:g} —— 否则该轴只有「0 或 {floor:g}」两个值，"
                    f"表现为顿挫")
        if bound is not None and float(getattr(config, ceiling_attr)) > bound:
            notes.append(f"{name}_max 超过下游允许的 {bound:g}，已压回")
            setattr(config, ceiling_attr, bound)

        # Searching is a yaw-only motion, but it does not go through
        # ``wz_max``: it deliberately uses a fixed rate so a lost target does
        # not make the robot creep around its own deadband.  It is still a
        # chassis command and alternates signs while sweeping, so its usable
        # magnitude is the smaller of the positive and negative yaw bounds.
        # Without this separate clamp, normal steering may negotiate correctly
        # while a fixed-rate search is rejected at every tick.
        if index == 5:
            yaw_lower = signed_at(lower, index)
            yaw_upper = signed_at(upper, index)
            if yaw_lower is not None and yaw_upper is not None:
                search_cap = max(0.0, min(yaw_upper, -yaw_lower))
            elif yaw_upper is not None:
                search_cap = max(0.0, yaw_upper)
            elif yaw_lower is not None:
                search_cap = max(0.0, -yaw_lower)
            else:
                search_cap = None
            # Negotiate the actual executable rate here, so sweep accounting
            # agrees with the command after deadband lifting. Zero stays off.
            candidate = config.search_rate
            if candidate > 0:
                candidate = max(candidate, floor)
            if search_cap is not None:
                candidate = min(candidate, search_cap)
            if (floor and search_cap is not None
                    and search_cap + 1e-9 < floor):
                if config.search_rate != 0.0:
                    notes.append(
                        f"search_rate 的双向上限 {search_cap:g} 低于偏航最小"
                        f"可执行量 {floor:g}，已停用搜索转身")
                config.search_rate = 0.0
            elif candidate != config.search_rate:
                notes.append(f"search_rate 已按下游死区和双向上限调整为 {candidate:g}")
                config.search_rate = candidate

    # Pitch angular velocity (wy, index 4): disabled by default (wy_max=0.0)
    # for planar chassis, and automatically enabled when a downstream head/pan-tilt
    # actuator opens wy in its descriptor.
    wy_floor = at(floors, 4) or 0.0
    wy_lower = at(lower, 4)
    wy_upper = at(upper, 4)
    wy_bound = (min(wy_lower, wy_upper)
                if wy_lower is not None and wy_upper is not None
                else (wy_upper if wy_upper is not None else wy_lower))
    if wy_bound is not None and wy_bound > 0.0:
        config.floor_wy = wy_floor
        if config.wy_max <= 0.0:
            config.wy_max = wy_bound
        else:
            if wy_floor and config.wy_max < wy_floor * _CEILING_HEADROOM:
                raised = min(wy_floor * _CEILING_HEADROOM, wy_bound)
                if raised > config.wy_max:
                    config.wy_max = raised
                    notes.append(
                        f"wy_max 低于下游最小可执行量 {wy_floor:g}，已提到 {raised:g}")
            if config.wy_max > wy_bound:
                notes.append(f"wy_max 超过下游允许的 {wy_bound:g}，已压回")
                config.wy_max = wy_bound
    else:
        config.wy_max = 0.0
        config.floor_wy = 0.0

    return notes


def adopt_head_limits(config: Config, descriptor: dict) -> list[str]:
    """Adopt angular-velocity bounds for an optional secondary `head_servo`."""
    notes: list[str] = []
    if not isinstance(descriptor, dict) or not descriptor:
        config.head_wy_max = 0.0
        config.head_wz_max = 0.0
        config.head_floor_wy = 0.0
        config.head_floor_wz = 0.0
        return notes

    limits = descriptor.get("limits") or {}
    lower = list(limits.get("lower") or [])
    upper = list(limits.get("upper") or [])
    floors = list(limits.get("min_magnitude") or [])

    def _bound(idx: int) -> float:
        vals = []
        for row in (lower, upper):
            try:
                vals.append(abs(float(row[idx])))
            except (IndexError, TypeError, ValueError):
                pass
        return min(vals) if vals else 0.0

    def _floor(idx: int) -> float:
        try:
            return abs(float(floors[idx]))
        except (IndexError, TypeError, ValueError):
            return 0.0

    config.head_wy_max = _bound(4)
    config.head_wz_max = _bound(5)
    config.head_floor_wy = _floor(4)
    config.head_floor_wz = _floor(5)
    if config.head_wz_max <= 0.0 and config.head_wy_max <= 0.0:
        notes.append("头部协调输出下游未开放 wy/wz 自由度，已停用头部协调")
    return notes


def adopt_response(config: Config, descriptor: dict) -> list[str]:
    """Adopt the Driver-owned yaw response declaration, when present.

    ``response.wz`` describes the plant behind the velocity interface.  Navi
    uses it to choose an effective proportional gain, but does not calibrate,
    persist, or identify that plant itself. Missing data keeps the generic
    configured fixed P controller.
    """
    response = (descriptor or {}).get("response") or {}
    yaw = response.get("wz") if isinstance(response, dict) else None
    config.response_yaw_gain = None
    if yaw is None:
        return []
    if not isinstance(yaw, dict):
        return [f"下游 response.wz 声明无效，已使用配置 k_yaw={config.k_yaw:g}"]
    try:
        source = yaw["source"]
        numeric = (yaw["gain"], yaw["delay_s"], yaw["settling_s"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return [f"下游 response.wz 声明无效，已使用配置 k_yaw={config.k_yaw:g}"]
    if (not isinstance(source, str)
            or any(isinstance(value, bool)
                   or not isinstance(value, (int, float)) for value in numeric)):
        return [f"下游 response.wz 声明无效，已使用配置 k_yaw={config.k_yaw:g}"]
    source = source.strip().lower()
    gain, delay_s, settling_s = map(float, numeric)
    if (source not in {"measured", "vendor-spec", "estimate"}
            or not all(math.isfinite(value) for value in (gain, delay_s, settling_s))
            or gain <= 0 or delay_s < 0 or settling_s < 0):
        return [f"下游 response.wz 声明无效，已使用配置 k_yaw={config.k_yaw:g}"]

    effective_gain = max(0.5, min(2.5, gain))
    penalty = 1.0 + 0.2 * delay_s + 0.1 * settling_s
    config.response_yaw_gain = max(
        0.2, min(1.2, (config.k_yaw / effective_gain) / penalty))
    return [f"已采用下游 response.wz：转向P={config.response_yaw_gain:.3f}"
            f"（source={source}, gain={gain:g}, delay={delay_s:g}s, "
            f"settling={settling_s:g}s）"]

