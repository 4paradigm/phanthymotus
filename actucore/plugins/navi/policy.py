"""The control law: one observation in, one body twist out.

Every decision this card makes is here, as a pure function over plain data. No
ROS, no publisher, no clock of its own — `plugin.py` is this plus a timer and a
topic. That split is what makes "what does it do when the target disappears
behind a person while an obstacle is on the left" a test rather than an
afternoon on a robot.

── the shape of the behaviour ───────────────────────────────────────────────

Reactive visual servoing, and nothing more. There is no map, no global path,
and no memory of where the target was a minute ago. It will not get around a
U-shaped obstacle, and it is not supposed to: `path_planner.py` in the go2
bundle is the other approach, and conflating the two gives something that is
bad at both.

  1. pick the target out of what vop reports
  2. travel towards it      vx and vy, decomposed along its bearing
  3. turn to face it        wz from the same bearing, at the same time
  4. slow and sidestep for obstacles the depth bands report
  5. stop within `stop_distance_m + stop_tolerance_m`, and say so

── all three axes move together, and that is the whole point ────────────────

Steps 2 and 3 run on the same tick. The first version of this file ran them in
sequence — `vx = 0` until the target was roughly centred — and a base that can
translate sideways has no reason to do that: the approach velocity is simply
decomposed along the target's bearing (`half_fov_rad`), so the robot walks the
straight line to the thing while turning to face it. What that removes is the
stop-turn-go gait, which on r1_sz read as a lurch at every bearing correction.

── the robot cannot move slowly, and that shapes everything above ───────────

A legged base may have to assemble a whole gait cycle, so below its declared
minimum magnitude it does not move at all even though the SDK accepted the
command. A proportional law then cannot make a small correction *slowly*; it
can only make it *briefly*. Every axis is therefore a switch with hysteresis
(`Gate`) whose magnitude, once on, is lifted to the Driver-declared floor
(`_lift`).

Two consequences that are not obvious and were both bugs here:

* **A ceiling below the floor makes an axis bang-bang.** `wz_max` was 0.8 against
  a 1.0 rad/s floor, so every turn command in the robot's entire reachable range
  snapped to either 0 or 1.0 — a 10 Hz square wave, which is what "顿挫" was.
  `adopt_limits` now raises the ceilings off the floor at start.
* **Proportional control dies in the last stretch.** `k_fwd * (d - stop)` falls
  under the floor 0.67 m before arriving, so the robot stopped short of a target
  it could see and then failed on the idle timeout. The forward gate holds the
  floor speed until the stop distance is genuinely reached.

── the safety property that matters more than any of the above ──────────────

**When in doubt, emit nothing.** Stale observation, unreadable depth, target
lost for too long, stuck, arrived — all of them return `values=None`, and the
card then publishes nothing at all. The driver's watchdog brings the chassis to
a stop within `watchdog_ms`.

That is a deliberate choice against the alternative, which is to emit an
explicit zero. Emitting zero would also stop the robot, but it would keep the
watchdog fed, so a policy that silently died would leave a robot that believes
it is being driven. Silence is the one signal a broken upstream cannot fake.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import depth as depth_mod, lidar as lidar_mod, reactive
from .camera import half_fov as _resolve_half_fov
from .camera import half_vfov as _resolve_half_vfov
from .track import TENTATIVE, Tracker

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
    reverse_escape_max_m: float = 0.25
    reverse_escape_wait_s: float = 1.5
    reverse_escape_clear_m: float = 0.55
    rotate_yaw_tol: float = 0.12
    rotate_yaw_release: float = 0.06
    pitch_align_tol: float = 0.12
    pitch_align_release: float = 0.06
    rotate_switch_margin_m: float = 0.35
    rotate_switch_hits: int = 3
    rotate_assoc_gate: float = 0.50
    head_search_sweep_rad: float = 1.25
    head_search_rate: float = 0.70
    # Optional secondary head actuator (`head_cmd` -> `head_servo`) for
    # coordinated head-base navigation. Disabled (0.0) when unwired.
    head_wy_max: float = 0.0
    head_wz_max: float = 0.0
    head_floor_wy: float = 0.0
    head_floor_wz: float = 0.0
    head_approach_yaw_rad: float = 0.26   # ~15 deg during normal approach
    head_avoid_yaw_rad: float = 0.42      # ~24 deg during obstacle avoidance
    head_obstacle_pitch_down_rad: float = 0.75  # ~43 deg total camera pitch-down for near-field obstacles
    head_forward_max_yaw_rad: float = 0.61      # ~35 deg max yaw for forward corridor coverage
    head_forward_max_pitch_down_rad: float = 0.91  # ~52 deg max pitch-down for forward corridor coverage
    head_lidar_max_yaw_rad: float = 1.15        # ~66 deg max yaw when fresh 360-deg LiDAR guards chassis
    head_lidar_offaxis_vx_max: float = 0.20     # m/s cap when head is >35 deg off-axis on LiDAR guard
    max_lidar_age_ms: int = 600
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
        for key in ("stop_distance_m", "stop_tolerance_m"):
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
    reverse_stuck_s: float = 0.0
    reverse_escape_m: float = 0.0
    reverse_escaping: bool = False
    # Set once, read forever after: failure is terminal for one navigate_to.
    failed_reason: str = ""
    notes: list = field(default_factory=list)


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


def _rotate_twist(wy: float, wz: float) -> list:
    """A rotation-only twist in `motus.control/1` order: [0, 0, 0, 0, wy, wz]."""
    return [0.0, 0.0, 0.0, 0.0, wy, wz]


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


# Ceilings are raised to this multiple of the floor when they sit below it.
# 1.5 rather than 1.0 because equality leaves a single commandable speed, which
# is a switch, not a controller — the point is to have somewhere to be
# proportional in.
_CEILING_HEADROOM = 1.5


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
    if footprint.get("source") == "estimate":
        return [f"底盘的 footprint 标注为 estimate（±{declared:g} m），"
                "不是量出来的，避障余量按此理解"]
    return []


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


def select_target(objects, name: str, config: Config):
    """The detection to chase, or None.

    Exact name first, then substring, so `navigate_to("chair")` finds
    `"office chair"` without `navigate_to("air")` finding it too. Among equals,
    the most confident; among equally confident, the most central — which keeps
    the choice stable frame to frame when two of the same thing are in view.
    """
    wanted = (name or "").strip().lower()
    if not wanted:
        return None

    candidates = [o for o in (objects or [])
                  if float(o.get("confidence") or 0) >= config.min_confidence]
    # A key from `list_visible_objects` (`chair#azure`) beats a bare name. It is
    # the only thing in that list that separates two chairs of different
    # colours, so letting the caller pick one and then matching on the name
    # alone throws away the distinction that was just made for them.
    keyed = [o for o in candidates if object_key(o).lower() == wanted]
    if keyed:
        pool = keyed
    else:
        exact = [o for o in candidates if str(o.get("name", "")).lower() == wanted]
        pool = exact or [o for o in candidates
                         if wanted in str(o.get("name", "")).lower()]
    if not pool:
        return None
    return max(pool, key=lambda o: (round(float(o.get("confidence") or 0), 2),
                                    -abs(_bearing(o))))


def _bearing(obj) -> float:
    position = obj.get("position") or [0.0, 0.0]
    return float(position[0]) if position else 0.0


def _pitch_offset(obj) -> float:
    """Normalised vertical offset in [-1, 1], down-positive (matches vop)."""
    position = obj.get("position") or [0.0, 0.0]
    return float(position[1]) if len(position) > 1 else 0.0


def _rotate_aim_point(obj) -> tuple[float, float]:
    """Return normalised `(bearing, pitch)` aim point in [-1, 1].

    For `person` with a valid `bbox_norm`, aim at horizontal centre and 25%
    down from the top edge (face / upper-chest region) rather than box centre
    (waist/hips), which is both more natural for head tracking and immune to
    lower-body occlusion jitter. Other classes use the geometric centre.
    """
    bbox = obj.get("bbox_norm")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            x1 = y1 = x2 = y2 = -1.0
        if 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0:
            name = str(obj.get("name") or "").strip().lower()
            v_ratio = 0.25 if name == "person" else 0.5
            aim_x = (x1 + x2) - 1.0
            aim_y = 2.0 * (y1 + v_ratio * (y2 - y1)) - 1.0
            return _clamp(aim_x, 1.0), _clamp(aim_y, 1.0)
    return _clamp(_bearing(obj), 1.0), _clamp(_pitch_offset(obj), 1.0)


def _rotate_candidate_distance(obj, depth, config: Config) -> float | None:
    if depth is None:
        return None
    name = str(obj.get("name") or "").strip().lower()
    if name == "person":
        dist = person_torso_distance(obj, depth)
        if dist is not None:
            return dist
    return target_distance(obj, depth, config)


def _select_rotate_target(objects, name: str, depth, config: Config, state: State, *, new_frame):
    """Pick the best matching target for rotation-only following.

    Returns `(obj, distance_m)`:
    - When depth is available, acquisition prefers the **nearest** matching
      target, and a locked track switches to a nearer target only after it
      stays closer by `rotate_switch_margin_m` for `rotate_switch_hits` frames.
    - Without depth, acquisition falls back to confidence + centrality, and
      locked tracking maintains image-plane continuity.
    """
    wanted = (name or "").strip().lower()
    if not wanted:
        return None, None
    locked = (state.rotate_hits >= config.confirm_hits
              and state.rotate_bearing is not None)
    min_conf = config.sustain_confidence if locked else config.min_confidence
    candidates = [o for o in (objects or [])
                  if float(o.get("confidence") or 0) >= min_conf]
    keyed = [o for o in candidates if object_key(o).lower() == wanted]
    if keyed:
        pool = keyed
    else:
        exact = [o for o in candidates if str(o.get("name", "")).lower() == wanted]
        pool = exact or [o for o in candidates
                         if wanted in str(o.get("name", "")).lower()]
    if not pool:
        state.rotate_switch_count = 0
        return None, None

    dists = {id(o): _rotate_candidate_distance(o, depth, config) for o in pool}
    with_dist = [o for o in pool if dists[id(o)] is not None]

    if not locked:
        state.rotate_switch_count = 0
        if with_dist:
            best = min(with_dist, key=lambda o: (
                dists[id(o)],
                -round(float(o.get("confidence") or 0), 2),
                abs(_bearing(o)),
            ))
            return best, dists[id(best)]
        best = max(pool, key=lambda o: (round(float(o.get("confidence") or 0), 2),
                                        -abs(_bearing(o))))
        return best, None

    prev_b = state.rotate_bearing or 0.0
    prev_p = state.rotate_pitch or 0.0
    current = min(pool, key=lambda o: (
        math.hypot(_rotate_aim_point(o)[0] - prev_b,
                   _rotate_aim_point(o)[1] - prev_p),
        -round(float(o.get("confidence") or 0), 2),
    ))
    cur_jump = math.hypot(_rotate_aim_point(current)[0] - prev_b,
                          _rotate_aim_point(current)[1] - prev_p)
    cur_dist = dists[id(current)]
    depth_jump = (
        cur_dist is not None
        and state.rotate_dist is not None
        and abs(cur_dist - state.rotate_dist) > max(0.60, config.rotate_switch_margin_m * 2.0)
    )
    if (cur_jump > config.rotate_assoc_gate and depth_jump) or (
            len(pool) >= 2 and cur_jump > 0.65):
        state.rotate_switch_count = 0
        return None, None

    if with_dist:
        nearest = min(with_dist, key=lambda o: dists[id(o)])
        near_dist = dists[id(nearest)]
        if (nearest is not current and cur_dist is not None
                and near_dist < cur_dist - config.rotate_switch_margin_m):
            if new_frame:
                aim = _rotate_aim_point(nearest)
                challenger = state.rotate_challenger
                if challenger is not None and state.rotate_switch_count:
                    old_key, old_aim = challenger
                    closest = min(pool, key=lambda o: math.dist(_rotate_aim_point(o), old_aim))
                    if closest is not nearest or object_key(nearest) != old_key:
                        state.rotate_switch_count = 0
                state.rotate_switch_count += 1
                state.rotate_challenger = (object_key(nearest), aim)
            if state.rotate_switch_count >= config.rotate_switch_hits:
                state.rotate_switch_count = 0
                return nearest, near_dist
        else:
            state.rotate_switch_count = 0
    else:
        state.rotate_switch_count = 0
    return current, cur_dist


def _hysteresis(error: float, active: bool, engage: float, release: float) -> bool:
    """Two-threshold deadband hysteresis to prevent chatter around center."""
    mag = abs(error)
    if active:
        return mag > release
    return mag > engage


def _decide_rotate(detections, depth, odom, config: Config, state: State,
                   dt: float) -> Decision:
    """Rotation-only target following (`rotate_to`).

    Drives `wz` (horizontal yaw, left-positive) and, when the downstream
    actuator opens `wy`, also `wy` (vertical pitch, down-positive). Linear
    axes `vx`, `vy`, `vz` and roll `wx` are always zero.
    """
    head_only = state.rotate_actuator == "head" and (
        config.head_wz_max > 0.0 or config.head_wy_max > 0.0)
    split_pitch = state.rotate_actuator == "auto" and config.head_wy_max > 0.0
    steer = config
    if head_only or split_pitch:
        steer = replace(config, wy_max=config.head_wy_max, floor_wy=config.head_floor_wy,
                        k_pitch=config.k_pitch if head_only else config.head_k_pitch)
        if head_only:
            steer.wz_max = config.head_wz_max
            steer.floor_wz = config.head_floor_wz
            steer.response_yaw_gain = None
    turn = _rotate_alignment(detections, depth, odom, steer, state, dt,
                             head_search=head_only or config.wy_max > 0.0)
    if head_only:
        turn.head_values = turn.values
        turn.values = _rotate_twist(0.0, 0.0)
    elif split_pitch and turn.values is not None:
        turn.head_values = _rotate_twist(turn.values[4], 0.0)
        turn.values[4] = 0.0
    return turn


def _rotate_alignment(detections, depth, odom, config, state, dt, *, head_search):
    stop = _rotate_twist(0.0, 0.0)
    if detections is None:
        braking = any(state.commanded) or state.rotate_yaw_active or state.rotate_pitch_active
        state.rotate_hits = 0
        state.rotate_switch_count = 0
        state.rotate_frame = None
        state.rotate_best_error = math.inf
        state.rotate_stalled_s = 0.0
        state.rotate_yaw_active = state.rotate_pitch_active = False
        return Decision(stop if braking else None, BLIND, "等待视觉检测结果")

    previous = state.rotate_frame
    new_frame = detections is not previous
    if new_frame and previous is not None:
        stamp = detections.get("capture_stamp_ns") or detections.get("timestamp")
        last_stamp = previous.get("capture_stamp_ns") or previous.get("timestamp")
        new_frame = stamp is None or stamp != last_stamp
    state.rotate_frame = detections

    obj, distance = _select_rotate_target(
        detections.get("objects"), state.target,
        None if config.reactive_unregistered_depth else depth, config, state, new_frame=new_frame)
    if obj is not None:
        bearing, pitch_err = _rotate_aim_point(obj)
        if new_frame:
            state.rotate_hits = min(state.rotate_hits + 1, config.confirm_hits + 1)
        state.rotate_coast_s = 0.0
        state.searching_for_s = 0.0
        state.searched_rad = 0.0
        state.rotate_search_leg_rad = 0.0
        state.rotate_search_dir = 0.0
        state.rotate_bearing = bearing
        state.rotate_pitch = pitch_err
        state.rotate_dist = distance
        state.last_seen_side = 1.0 if bearing >= 0.0 else -1.0

        if state.rotate_hits < config.confirm_hits:
            return Decision(
                stop, ALIGNING,
                f"确认目标中 ({state.rotate_hits}/{config.confirm_hits})",
                distance_m=distance, bearing=bearing, pitch=pitch_err)

        wz = 0.0
        yaw_ok = True
        if config.wz_max > 0.0:
            state.rotate_yaw_active = _hysteresis(
                bearing, state.rotate_yaw_active,
                engage=config.rotate_yaw_tol, release=config.rotate_yaw_release)
            if state.rotate_yaw_active:
                yaw_gain = (config.response_yaw_gain
                            if config.response_yaw_gain is not None
                            else config.k_yaw)
                raw_wz = -yaw_gain * bearing
                wz = _clamp(raw_wz, config.wz_max)
                if config.floor_wz > 0.0 and 0.0 < abs(wz) < config.floor_wz:
                    wz = math.copysign(min(config.floor_wz, config.wz_max), wz)
            yaw_ok = (not state.rotate_yaw_active) and (
                abs(bearing) <= config.rotate_yaw_tol)

        wy = 0.0
        pitch_ok = True
        if config.wy_max > 0.0:
            state.rotate_pitch_active = _hysteresis(
                pitch_err, state.rotate_pitch_active,
                engage=config.pitch_align_tol, release=config.pitch_align_release)
            if state.rotate_pitch_active:
                raw_wy = config.k_pitch * pitch_err
                wy = _clamp(raw_wy, config.wy_max)
                if config.floor_wy > 0.0 and 0.0 < abs(wy) < config.floor_wy:
                    wy = math.copysign(min(config.floor_wy, config.wy_max), wy)
            pitch_ok = (not state.rotate_pitch_active) and (
                abs(pitch_err) <= config.pitch_align_tol)

        if yaw_ok and pitch_ok:
            if not state.rotate_continuous:
                state.arrived = True
                return Decision(stop, ARRIVED, "已对准目标",
                                distance_m=distance, bearing=bearing, pitch=pitch_err)
            return Decision(stop, ALIGNING, "已对准目标，保持跟随",
                            distance_m=distance, bearing=bearing, pitch=pitch_err)

        if wz and not head_search and _rotate_turn_blocked(depth, config, state):
            return Decision(_rotate_twist(wy, 0.0), AVOIDING, "原地转向净空不足",
                            distance_m=distance, bearing=bearing, pitch=pitch_err)
        if not state.rotate_continuous:
            error = math.hypot(0.0 if yaw_ok else bearing, 0.0 if pitch_ok else pitch_err)
            # Accumulate small improvements; debounce noise using the existing release bands.
            improvement = .25 * min(config.rotate_yaw_release, config.pitch_align_release)
            if new_frame and error < state.rotate_best_error - improvement:
                state.rotate_best_error = error
                state.rotate_stalled_s = 0.0
            else:
                state.rotate_stalled_s += max(0.0, dt)
            if state.rotate_stalled_s >= config.idle_timeout_s:
                state.failed_reason = f"目标对准误差已连续 {config.idle_timeout_s:g} 秒没有改善"
                return Decision(stop, FAILED, state.failed_reason,
                                distance_m=distance, bearing=bearing, pitch=pitch_err)
        return Decision(
            _rotate_twist(wy, wz), ALIGNING,
            f"旋转跟随目标 (bearing={bearing:+.2f}, pitch={pitch_err:+.2f})",
            distance_m=distance, bearing=bearing, pitch=pitch_err)

    # Target not seen in this frame.
    if state.rotate_hits >= config.confirm_hits and state.rotate_coast_s < config.max_coast_s:
        state.rotate_coast_s += max(0.0, dt)
        return Decision(stop, ALIGNING, "目标短暂丢失，保持当前朝向",
                        bearing=state.rotate_bearing, pitch=state.rotate_pitch)

    # Lost lock -> active search (ping-pong head scan or 360-deg chassis turn).
    state.rotate_hits = 0
    state.rotate_dist = None
    state.rotate_switch_count = 0
    state.rotate_best_error = math.inf
    state.rotate_stalled_s = 0.0
    state.rotate_yaw_active = False
    state.rotate_pitch_active = False
    if state.rotate_search and config.wz_max > 0.0:
        if not head_search and _rotate_turn_blocked(depth, config, state):
            return Decision(stop, AVOIDING, "原地转向净空不足")
        step_dt = max(0.0, dt)
        state.searching_for_s += step_dt
        if head_search:
            # Head / pan-tilt actuator with physical yaw limits: ping-pong scan.
            rate = min(config.head_search_rate, config.wz_max)
            if state.rotate_search_dir == 0.0:
                state.rotate_search_dir = -state.last_seen_side
            wz = state.rotate_search_dir * rate
            delta = abs(wz) * step_dt
            state.rotate_search_leg_rad += delta
            state.searched_rad += delta
            if state.rotate_search_leg_rad >= config.head_search_sweep_rad:
                state.rotate_search_dir = -state.rotate_search_dir
                state.rotate_search_leg_rad = 0.0
            if not state.rotate_continuous and (
                    state.searched_rad >= config.head_search_sweep_rad * 2.5
                    or state.searching_for_s >= config.search_timeout_s):
                state.failed_reason = f"左右转头搜索未找到目标 {state.target!r}"
                return Decision(stop, FAILED, state.failed_reason)
            return Decision(_rotate_twist(0.0, wz), SEARCHING, "左右转头搜索目标")

        if config.search_rate > 0.0:
            # Planar chassis (`loco_servo`): continuous 360-degree in-place turn.
            wz = -state.last_seen_side * min(config.search_rate, config.wz_max)
            measured = _measured_yaw_rate(odom)
            rate = state.commanded[2] if measured is None else measured
            state.searched_rad = max(0.0, state.searched_rad + math.copysign(1.0, wz) * rate * step_dt)
            if not state.rotate_continuous:
                if state.searched_rad >= config.search_sweep_rad:
                    source = "实测" if measured is not None else "指令估算"
                    state.failed_reason = f"旋转搜索一圈（{source}）未找到目标 {state.target!r}"
                elif state.searching_for_s >= config.search_timeout_s:
                    state.failed_reason = f"搜索超时，未完成一圈：{state.target!r}"
                if state.failed_reason:
                    return Decision(stop, FAILED, state.failed_reason)
            return Decision(_rotate_twist(0.0, wz), SEARCHING, "原地转身搜索目标")

    return Decision(stop, SEARCHING, "等待目标出现在视野中")


def _camera_yaw_pitch(depth) -> tuple[float | None, float | None]:
    """Extract live camera `(yaw_left_rad, pitch_down_rad)` in `base_link` from `body_from_optical`."""
    mount = (depth or {}).get("body_from_optical")
    if mount is None:
        return None, None
    try:
        vx = float(mount[0, 2])
        vy = float(mount[1, 2])
        vz = float(mount[2, 2])
    except (IndexError, TypeError, ValueError):
        return None, None
    if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
        return None, None
    horiz = math.hypot(vx, vy)
    if horiz < 1e-6 and abs(vz) < 1e-6:
        return None, None
    cam_yaw = math.atan2(vy, vx)
    cam_pitch_down = math.atan2(-vz, horiz)
    return cam_yaw, cam_pitch_down


def _camera_covers_forward(mount, config: Config, *, lidar_fresh: bool = False) -> bool:
    """Whether the camera still covers the forward obstacle corridor.

    Without head coordination, preserves the original `mount[0, 2] >= 0.75`
    check. With head coordination active, separates yaw coverage from
    pitch-down inspection so pitching down to ~43-48 deg for low near-field
    obstacles while yawed ~24 deg does not trip a false forward-blind stop.
    When fresh 360-deg LiDAR is fused, unlocks wider head yaw (`head_lidar_max_yaw_rad`).
    """
    if config.head_wy_max <= 0.0 and config.head_wz_max <= 0.0:
        return float(mount[0, 2]) >= 0.75
    cam_yaw, cam_pitch = _camera_yaw_pitch({"body_from_optical": mount})
    if cam_yaw is None or cam_pitch is None:
        return False
    max_yaw = config.head_lidar_max_yaw_rad if lidar_fresh else config.head_forward_max_yaw_rad
    return (
        float(mount[0, 2]) > 0.0
        and abs(cam_yaw) <= max_yaw
        and -0.15 <= cam_pitch <= config.head_forward_max_pitch_down_rad
    )


def _scan_head(state, cam_yaw, cam_pitch, config, dt):
    scan = state.head_search
    dt = max(0.0, dt)
    scan.elapsed += dt
    if cam_yaw is not None:
        scan.yaw = cam_yaw
        scan.had_feedback = True
    elif not scan.had_feedback:
        # A summary-only camera has no FK. Integrate the previous head command,
        # including the return leg, in the same signed frame as live feedback.
        scan.yaw += scan.last_rate * dt

    limit = min(1.2, config.head_search_sweep_rad)
    tolerance = config.head_yaw_deadband_rad
    if scan.phase in ("first", "second"):
        side = scan.first_side if scan.phase == "first" else -scan.first_side
        if scan.elapsed >= config.search_timeout_s or (scan.had_feedback and cam_yaw is None):
            scan.phase = "center"
        elif side * scan.yaw >= limit - tolerance:
            scan.phase = "second" if scan.phase == "first" else "center"
        if scan.phase == "center":
            scan.elapsed = 0.0

    if scan.phase == "center":
        error = -scan.yaw
        feedback_ok = cam_yaw is not None or not scan.had_feedback
        if feedback_ok and abs(error) <= tolerance:
            scan.phase = "body"
            scan.last_rate = 0.0
            return HeadDecision(_rotate_twist(0., 0.), "recenter", "头部已回正", cam_yaw, cam_pitch, 0.)
        if scan.elapsed >= config.search_timeout_s:
            state.failed_reason = "头部未能回正，已停止搜索"
            return HeadDecision(_rotate_twist(0., 0.), FAILED, state.failed_reason, cam_yaw, cam_pitch)
        mode, reason = "recenter", "等待头部回正后交由底盘搜索"
    else:
        side = scan.first_side if scan.phase == "first" else -scan.first_side
        error = side * limit - scan.yaw
        mode, reason = "scan", "头部优先左右扫视寻找目标"

    speed = min(config.head_search_rate, config.head_wz_max)
    rate = _clamp(config.head_k_yaw * error, speed)
    if rate and config.head_floor_wz:
        rate = math.copysign(min(speed, max(abs(rate), config.head_floor_wz)), rate)
    # With interrupted FK we cannot tell whether we have crossed neutral.
    scan.last_rate = 0.0 if scan.had_feedback and cam_yaw is None else rate
    return HeadDecision(_rotate_twist(0., scan.last_rate), mode, reason, cam_yaw, cam_pitch)


def head_command(*, decision: Decision, detections, depth, config: Config,
                 state: State, dt: float, odom=None) -> HeadDecision:
    """Compute coordinated head angular velocity `[0, 0, 0, 0, wy, wz]` alongside base navigation.

    Unifies three behaviours under one body-frame representation:
    1. `SEARCHING`: head scans left/right first (faster & safer than spinning
       the chassis); once one full sweep finishes without finding the target,
       head recenters to `0` while the chassis takes over the 360-degree turn.
    2. Off-envelope recovery (`|cam_yaw| > head_avoid_yaw_rad` or `BLIND`):
       recenter `cam_yaw -> 0` so the camera regains forward-corridor coverage
       while the chassis turns toward the target (VOR handoff).
    3. `APPROACHING` / `AVOIDING` / `ALIGNING`: constrained active gaze — tracks
       the target in `base_link` clamped to `±head_avoid_yaw_rad` (~24 deg)
       during obstacle avoidance and `±head_approach_yaw_rad` (~15 deg) during
       normal approach, keeping the target in view without violating the
       forward-corridor `mount[0, 2] >= 0.75` safety check.
    """
    if config.head_wz_max <= 0.0 and config.head_wy_max <= 0.0:
        return HeadDecision(None, "idle", "未连接头部协调执行器")

    stop = _rotate_twist(0.0, 0.0)
    cam_yaw, cam_pitch = _camera_yaw_pitch(depth)

    if decision.status in (IDLE, ARRIVED, FAILED) or not state.target:
        return HeadDecision(stop, "idle", "无活动导航任务", cam_yaw, cam_pitch)

    # Explicit `rotate_to` while both base and head_servo are wired.
    if state.mode == "rotate":
        if state.rotate_actuator == "head":
            return HeadDecision(decision.head_values, decision.status, decision.reason,
                                cam_yaw, cam_pitch)
        wz = 0.0
        if cam_yaw is not None and config.head_wz_max > 0.0 and abs(cam_yaw) > config.head_yaw_deadband_rad:
            wz = _clamp(-config.head_k_yaw * cam_yaw, config.head_wz_max)
        wy = decision.head_values[4] if decision.head_values is not None else 0.0
        reason = ("底盘旋转时头部保持正前" if state.rotate_actuator == "base"
                  else "底盘旋转时头部保持正前并微调俯仰")
        mode = "recenter" if wz and not wy else "gaze"
        return HeadDecision(_rotate_twist(wy, wz), mode, reason, cam_yaw, cam_pitch, 0.0)

    if state.head_search.active:
        return _scan_head(state, cam_yaw, cam_pitch, config, dt)

    if decision.status == SEARCHING:
        # Whenever the chassis is spinning to search (including reactive's
        # blind-reacquire and expanded search), recenter the head to 0 so it
        # never counter-rotates against the searching chassis.
        state.head_obstacle_look = False
        wz = 0.0
        if cam_yaw is not None and abs(cam_yaw) > config.head_yaw_deadband_rad:
            wz = _clamp(-config.head_k_yaw * cam_yaw, config.head_wz_max)
        return HeadDecision(_rotate_twist(0., wz), "recenter", "底盘搜索时头部保持正前",
                            cam_yaw, cam_pitch, 0.)

    if cam_yaw is None:
        return HeadDecision(stop, "hold", "缺少 body_mount 外参，保持头部不动")

    lidar_covers_front = lidar_mod.covers_forward(
        depth, half_width=_keepout_m(config), stop_m=config.obstacle_stop_m)
    max_avoid_yaw = (
        min(config.head_lidar_max_yaw_rad - 0.10, 0.78)
        if lidar_covers_front else config.head_avoid_yaw_rad
    )

    # Outside forward safety envelope or blind: recenter head toward 0 so
    # forward corridor coverage is restored while chassis turns to face target.
    # Leave a ~8 deg overshoot buffer past max_avoid_yaw so active gaze near
    # the boundary settles smoothly instead of snapping back to 0 deg.
    pitch_out = (cam_pitch is not None
                 and (cam_pitch > config.head_forward_max_pitch_down_rad - 0.04
                      or cam_pitch < -0.10))
    recenter_yaw_limit = (min(config.head_lidar_max_yaw_rad - 0.05, max_avoid_yaw + 0.14)
                          if lidar_covers_front else max_avoid_yaw + 0.08)
    if abs(cam_yaw) > recenter_yaw_limit or pitch_out or decision.status == BLIND:
        wz = 0.0
        if config.head_wz_max > 0.0 and abs(cam_yaw) > config.head_yaw_deadband_rad:
            wz = _clamp(-config.head_k_yaw * cam_yaw, config.head_wz_max)
        wy = 0.0
        if pitch_out and config.head_wy_max > 0.0 and cam_pitch is not None:
            wy = _clamp(config.head_k_pitch_rad * (0.52 - cam_pitch), config.head_wy_max)
        return HeadDecision(_rotate_twist(wy, wz), "recenter",
                            "头部回正以恢复车身前方视野", cam_yaw, cam_pitch, 0.0)

    # Constrained active gaze within forward-corridor safety envelope.
    target_dist = decision.distance_m
    if target_dist is None and state.tracker.track is not None and state.tracker.track.range_known:
        target_dist = state.tracker.track.range_m
    in_arrival_zone = (
        decision.status != AVOIDING
        and target_dist is not None
        and target_dist <= config.arrival_distance_m + 0.40
    )
    # Head-leads-base active gaze within forward-corridor safety envelope:
    # head locks onto the target first (wider when 360-deg LiDAR guards front),
    # and VOR feedforward (-0.85 * base_wz) smoothly unwinds cam_yaw -> 0 as
    # the chassis turns to align with the head.
    approach_envelope = (min(max_avoid_yaw, 0.55)
                         if lidar_covers_front else config.head_approach_yaw_rad)
    envelope = (0.0 if in_arrival_zone
                else max_avoid_yaw if decision.status == AVOIDING
                else approach_envelope)
    target_yaw_body = 0.0
    aim_y = None
    objects = (detections or {}).get("objects") or []
    if state.tracker.track is None:
        live_obj = select_target(objects, state.target, config)
    else:
        matched = state.tracker.matched_object
        live_obj = matched if any(o is matched for o in objects) else None
    if live_obj is not None:
        aim_x, aim_y = _rotate_aim_point(live_obj)
        # aim_x > 0 is right of image center; cam_yaw > 0 is left in base_link.
        target_yaw_body = cam_yaw - aim_x * config.half_fov_rad
    elif state.tracker.track is not None:
        # Tracker bearing is right-positive in base_link -> negate for left-positive yaw.
        target_yaw_body = -state.tracker.track.bearing_rad

    desired_yaw = _clamp(target_yaw_body, envelope)
    yaw_err = desired_yaw - cam_yaw
    # VOR feedforward: only counteract chassis rotation when actively tracking
    # a live visual target at a non-zero gaze angle. Prefer measured odom yaw
    # rate over the un-ramped base command, and never let VOR push the head
    # away from a sizeable tracking error or outside the allowed envelope.
    measured_wz = _measured_yaw_rate(odom)
    cmd_wz = float(decision.values[5]) if decision.values else 0.0
    vor_wz = 0.0
    if live_obj is not None and abs(desired_yaw) > 0.05:
        if measured_wz is not None:
            vor_wz = 0.85 * measured_wz
        else:
            vor_wz = 0.60 * cmd_wz
    wz = 0.0
    if config.head_wz_max > 0.0 and (
            abs(yaw_err) > config.head_yaw_deadband_rad or abs(vor_wz) > 0.05):
        p_wz = config.head_k_yaw * yaw_err
        raw_wz = p_wz - vor_wz
        if abs(yaw_err) > 0.15 and raw_wz * yaw_err < 0.0:
            raw_wz = 0.0
        # Never let VOR feedforward push the head outside its allowed envelope.
        if (cam_yaw >= envelope - 0.02 and raw_wz > 0.0) or (
                cam_yaw <= -envelope + 0.02 and raw_wz < 0.0):
            raw_wz = p_wz
        if abs(raw_wz) > 0.02:
            wz = _clamp(raw_wz, config.head_wz_max)
            if config.head_floor_wz > 0.0 and 0.0 < abs(wz) < config.head_floor_wz:
                wz = math.copysign(min(config.head_floor_wz, config.head_wz_max), wz)

    # Pitch policy with dual-threshold hysteresis:
    # When fresh 360-deg LiDAR already guards the chassis, Tianyi's default
    # 29.35 deg camera tilt already sees forward obstacles; avoid forcing a
    # 43 deg pitch-down on every AVOIDING frame (which pushes standing people
    # out of the top of the frame and causes rapid nodding). Only pitch down
    # under LiDAR guard if depth coverage collapses (< 0.25).
    enter_clear_m = min(config.slow_distance_m, config.obstacle_stop_m + 0.35)
    exit_clear_m = config.obstacle_stop_m + 0.55
    close_to_visible_target = (
        live_obj is not None
        and target_dist is not None
        and target_dist <= config.arrival_distance_m + 0.35
    )
    if in_arrival_zone or close_to_visible_target:
        state.head_obstacle_look = False
    elif lidar_covers_front:
        if state.last_coverage < 0.25:
            state.head_obstacle_look = True
        elif state.last_coverage >= 0.40:
            state.head_obstacle_look = False
    elif state.head_obstacle_look:
        if (decision.status != AVOIDING
                and (state.last_clearance is None or state.last_clearance > exit_clear_m)
                and state.last_coverage >= 0.45):
            state.head_obstacle_look = False
    else:
        if (decision.status == AVOIDING
                or (state.last_clearance is not None and state.last_clearance < enter_clear_m)
                or state.last_coverage < 0.35):
            state.head_obstacle_look = True
    need_obstacle_look = state.head_obstacle_look
    wy = 0.0
    if need_obstacle_look and cam_pitch is not None and config.head_wy_max > 0.0:
        pitch_err = config.head_obstacle_pitch_down_rad - cam_pitch
        # Do not pitch further down if doing so would push a visible target out
        # of the top edge of the image.
        if aim_y is not None and aim_y < -0.60 and pitch_err > 0.0:
            pitch_err = 0.0
        if abs(pitch_err) > config.head_pitch_deadband_rad:
            wy = _clamp(config.head_k_pitch_rad * pitch_err, config.head_wy_max)
            if config.head_floor_wy > 0.0 and 0.0 < abs(wy) < config.head_floor_wy:
                wy = math.copysign(min(config.head_floor_wy, config.head_wy_max), wy)
        return HeadDecision(
            _rotate_twist(wy, wz), "obstacle_look",
            f"低头看近场障碍并安全角内注视目标 (yaw={cam_yaw:+.2f}->{desired_yaw:+.2f}, pitch={cam_pitch:+.2f})",
            cam_yaw, cam_pitch, desired_yaw,
        )

    if aim_y is not None and config.head_wy_max > 0.0 and abs(aim_y) > config.pitch_align_tol:
        wy = _clamp(config.head_k_pitch * aim_y, config.head_wy_max)
        if (cam_pitch is not None
                and cam_pitch > config.head_forward_max_pitch_down_rad - 0.08
                and wy > 0.0):
            wy = 0.0

    return HeadDecision(
        _rotate_twist(wy, wz), "gaze",
        f"安全角内注视目标 (cam_yaw={cam_yaw:+.2f}->{desired_yaw:+.2f})",
        cam_yaw, cam_pitch, desired_yaw,
    )


def _arrive_aligned(bearing: float, angle: float, config: Config) -> bool:
    return (abs(bearing) <= config.arrive_align_tol
            and abs(angle) <= config.arrive_align_max_rad)


def person_torso_distance(obj, depth) -> float | None:
    """Sample the central upper body; a foreground box can hide the legs."""
    box = (obj or {}).get("bbox_norm")
    if not box or (depth or {}).get("map") is None:
        return None
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    torso_box = (left + .25 * width, top + .20 * height,
                 right - .25 * width, top + .50 * height)
    torso = depth_mod.sample_box(depth["map"], torso_box)
    if torso is None:
        return None
    # If foreground depth bleeds into the upper torso (strongly bimodal 20%-50%
    # band), prefer the 50%-75% lower-body band only when it agrees with the
    # upper-torso p75 (same human surface, never a far background wall).
    torso_far = depth_mod.sample_box(depth["map"], torso_box, percentile=75)
    if torso_far is not None and torso_far > torso and not depth_mod._same_surface(torso, torso_far):
        lower = depth_mod.sample_box(depth["map"], (left + .25 * width, top + .50 * height,
                                                    right - .25 * width, top + .75 * height))
        if lower is not None and depth_mod._same_surface(torso_far, lower):
            return lower
    near = depth_mod.sample_box(depth["map"], box)
    # Retain the nearer surface of a slanted person for close approach.
    return min(torso, near) if near is not None and depth_mod._same_surface(torso, near) else torso


def target_distance(obj, depth, config: Config) -> float | None:
    """How far the chosen object is, by whatever the depth source allows.

    `bbox` is much better than a centre point — it samples the whole object
    rather than one patch that may land on a gap — so it is used when vop
    publishes it. Both paths return None rather than a guess.
    """
    if depth is None:
        return None
    from . import depth as depth_mod

    if depth.get("map") is not None:
        bbox = obj.get("bbox_norm")
        if bbox:
            return depth_mod.sample_box(depth["map"], bbox)
        return depth_mod.sample_point(depth["map"], obj.get("position") or [0, 0])
    # Summary-only: the best available is the band the target sits in, which is
    # the nearest obstacle there and not the target itself. Usable for "am I
    # about to arrive", misleading for anything finer.
    bands = depth.get("bands") or {}
    return bands.get(_band_of(_bearing(obj)))


def _band_of(bearing: float) -> str:
    if bearing < -1 / 3:
        return "left"
    if bearing > 1 / 3:
        return "right"
    return "center"


def step(*, detections, depth, odom, config: Config, state: State,
         dt: float, control_limits=None) -> Decision:
    decision = decide_command(detections=detections, depth=depth, odom=odom, config=config,
                              state=state, dt=dt, control_limits=control_limits)
    return account_command(decision, state, config, dt)


def decide_command(*, detections, depth, odom, config: Config, state: State,
                   dt: float, control_limits=None) -> Decision:
    limits = control_limits
    forward_floor = config.floor_vx
    if limits:
        # Braking is an upper bound. A positive vx below the moving floor
        # must become zero before the controller selects a yaw for this gait.
        moving = deadband_for(limits, translating=True)
        if moving:
            forward_floor = max(forward_floor, moving[0] or 0.)
    prior_stop_ms = state.recovery_stop_ms
    decision = _decide(detections, depth, odom, config, state, dt, forward_floor)
    escaping_hold = (state.front_hold_escape_side != 0 and decision.values is not None
                     and abs(decision.values[5]) > 1e-6)
    if (prior_stop_ms is not None and state.recovery_stop_ms is not None
            and not escaping_hold
            and decision.status not in (ARRIVED, FAILED, IDLE)):
        # The publisher retries the first brake until it succeeds. Missing
        # depth or a missing mount cannot release it or renew a zero packet.
        frame_ms = depth.get("paired_source_ms", depth.get("source_ms")) if depth else None
        confirmed = frame_ms == state.recovery_stop_ms and state.recovery_stop_ms > prior_stop_ms
        decision = Decision(None, AVOIDING, "反应式避障：等待新的正前净空", observed_front_hold=confirmed)
    if decision.status != SEARCHING:
        state.tracker.search_hint = None
    if limits and decision.publishes:
        vx, vy = decision.values[:2]
        decision.values = apply_deadband(decision.values, deadband_for(limits, vx or vy))
    return decision


def account_command(decision: Decision, state: State, config: Config, dt: float) -> Decision:
    decision = _account_idle(decision, state, config, dt)
    if (decision.values is None or decision.values[0] <= 0
            or decision.status in (ARRIVED, FAILED, IDLE, BLIND, SEARCHING, ALIGNING)):
        # Do not carry an increased approach gain through a hold, search or
        # blocked corridor and release it as a jump on the next approach.
        state.adaptive_fwd_scale = 1.0
    # Remember what we asked for, so the tracker can compensate for our own
    # motion on the next tick even with no odometry wired.
    if decision.values is not None:
        state.commanded = (decision.values[0], decision.values[1],
                           decision.values[5])
    else:
        state.commanded = (0.0, 0.0, 0.0)
    return decision


def _forward_gain(config: Config, state: State, distance, live: bool,
                  within: bool, dt: float) -> float:
    """Bounded distance-based gain scheduling for a live forward approach.

    The nominal distance error and all later avoidance/speed limits are
    untouched. Closer targets use up to three times the configured P gain,
    approached at a bounded rate; no observation or motor bias is calibrated.
    """
    if (not config.adaptive_k_fwd or not live or distance is None or within
            or config.k_fwd == 0):
        state.adaptive_fwd_scale = 1.0
        return config.k_fwd
    window = max(0.1, config.slow_distance_m - config.stop_distance_m)
    error = max(0.0, distance - config.stop_distance_m)
    # This rational schedule keeps the settled, unsaturated P speed monotone
    # in distance error: approaching the target does not increase that speed.
    target = ADAPTIVE_FWD_MAX_SCALE / (
        1.0 + (ADAPTIVE_FWD_MAX_SCALE - 1.0) * min(1.0, error / window))
    previous = max(1.0, min(ADAPTIVE_FWD_MAX_SCALE, state.adaptive_fwd_scale))
    elapsed = min(ADAPTIVE_FWD_MAX_DT, max(0.0, dt)) if math.isfinite(dt) else 0.0
    change = ADAPTIVE_FWD_SCALE_RATE * elapsed
    state.adaptive_fwd_scale = max(previous - change, min(previous + change, target))
    return config.k_fwd * state.adaptive_fwd_scale


def _measured_yaw_rate(odom):
    """Actual angular feedback for ego-motion tracking.

    Freshness is enforced by the card before this observation reaches policy.
    JSON booleans, missing axes and non-finite readings are not measurements.
    """
    value = (odom or {}).get("wz")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except (ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _ego_twist(odom, state: State):
    """Our own motion, for the tracker's predict step. Returns (twist, measured).

    Measured if odometry is wired, commanded otherwise. **Per axis**, because
    `motus.odom/1` reports an unmeasured axis as `None` rather than 0 — a robot
    that reports yaw rate but not lateral speed should have its yaw believed and
    only its `vy` guessed.

    `measured` is true only when **every** axis came from odometry. A partly
    guessed twist is a guessed twist as far as the filter's confidence goes, and
    erring towards "guessed" only makes it trust its own predictions less.
    """
    commanded = state.commanded
    if not odom:
        return commanded, False
    out, measured = [], True
    for index, name in enumerate(("vx", "vy", "wz")):
        value = _measured_yaw_rate(odom) if name == "wz" else odom.get(name)
        if value is None:
            measured = False
            out.append(commanded[index])
        else:
            out.append(float(value))
    return tuple(out), measured


def _open_escape_side(points, rear: float, fallback_side: float) -> int:
    """Pick the more open lateral side (+1 left, -1 right) for a bounded escape pivot."""
    pf, pr = points.T
    in_view = pf >= -rear
    left_pts = pf[in_view & (pr < 0.)]
    right_pts = pf[in_view & (pr > 0.)]
    left_open = float(np.percentile(left_pts, 25)) if left_pts.size else 0.
    right_open = float(np.percentile(right_pts, 25)) if right_pts.size else 0.
    if left_open > right_open + .05:
        return 1
    if right_open > left_open + .05:
        return -1
    return -1 if fallback_side > 0 else 1


def _try_front_hold_escape(config, state, points, rear, stop_line, front_clear, held_s,
                           *, pivot_floor=None):
    """Return a slow in-place escape yaw rate when stalled behind a safe-margin front obstacle."""
    floor_m = reactive.pivot_safety_floor(stop_line) if pivot_floor is None else float(pivot_floor)
    if (config.front_hold_escape_s is None or held_s < config.front_hold_escape_s
            or front_clear is None or front_clear < floor_m - 1e-4):
        return None
    yaw_limit = min(config.search_rate, config.wz_max)
    near = state.reactive.near_points
    if near is not None and len(near):
        escape_points = (np.vstack((points, near[:, :2]))
                         if points is not None and len(points) else near[:, :2])
    else:
        escape_points = points
    if (yaw_limit < config.floor_wz or escape_points is None or not len(escape_points)
            or not reactive.turning_clear(escape_points, state.reactive.near_front, front=0., rear=rear,
                                          half_width=config.half_width_m,
                                          padding=.10 * config.half_width_m + .08,
                                          turn_radius=config.turn_radius_m)):
        return None
    if state.front_hold_escape_side == 0:
        state.front_hold_escape_side = _open_escape_side(escape_points, rear, state.last_seen_side)
    rate = min(yaw_limit, max(config.floor_wz, .45))
    return state.front_hold_escape_side * rate


def _rotate_turn_blocked(depth, config: Config, state: State) -> bool:
    """Veto a chassis pivot on measured obstacles in its swept footprint."""
    depth = depth or {}
    rear = config.reactive_rear_m or 2. * config.half_width_m
    points = lidar_mod.nose_points(depth, rear)
    stop_line = config.obstacle_stop_m
    depth_map = depth.get("paired_map", depth.get("map"))
    if depth_map is None:
        camera = reactive.obstacles_from_bands(depth.get("bands"), config.half_fov_rad)
    else:
        mount = depth.get("body_from_optical")
        body = None
        if (mount is not None and config.reactive_intrinsics is not None
                and config.reactive_vertical_intrinsics is not None):
            body = (mount, config.reactive_vertical_intrinsics)
        # A moving camera with no paired mount cannot place its returns in
        # the chassis frame. Independent LiDAR returns can still veto a turn.
        if body is None and depth.get("body_mount_required"):
            camera = np.empty((0, 2), dtype=float)
        else:
            camera = depth_mod.obstacle_columns(
                depth_map, config.half_fov_rad, config.reactive_intrinsics, body=body)
            delta = depth.get("planar_delta")
            if delta is not None and any(delta):
                camera = reactive.register_depth(camera, delta)
            if body is not None:
                camera[:, 0] -= rear / 2.
                stop_line = max(0., stop_line + mount[0, 3] - rear / 2.)
    if len(camera):
        points = np.vstack((points, camera))
    near = state.reactive.near_points
    if len(near):
        points = np.vstack((points, near[:, :2]))
    if not len(points):
        return False
    forward, right = points.T
    in_front = (forward >= 0.) & (np.abs(right) <= _keepout_m(config))
    return (np.any(forward[in_front] < reactive.pivot_safety_floor(stop_line))
            or not reactive.turning_clear(points, state.reactive.near_front,
                                          front=0., rear=rear, half_width=config.half_width_m,
                                          padding=.10 * config.half_width_m))


def _recovery_brake(depth, config, state, points, use_body, stop_line, stamp):
    """Latch only a near frontal surface during a stationary recovery manoeuvre."""
    held = state.recovery_stop_ms
    limit = stop_line + (.03 if held is not None else 0.)
    front_clear = None
    if use_body:
        forward, right = points.T
        in_front = forward[(forward >= 0.) & (abs(right) <= _keepout_m(config))]
        clearance = float(in_front.min()) if in_front.size else None
        front_clear = clearance
        blocked = clearance is not None and clearance <= limit
    else:
        blocked = (depth.get("map") is not None
                   and depth_mod.front_obstructed(depth["map"], limit, _keepout_m(config),
                                                  config.half_fov_rad, config.reactive_intrinsics))
        if points is not None and len(points):
            forward, right = points.T
            in_front = forward[(forward >= 0.) & (abs(right) <= _keepout_m(config))]
            if in_front.size:
                front_clear = float(in_front.min())
                if front_clear <= limit:
                    blocked = True
        clearance = _clearance(depth, config)[0] if held is not None and not blocked else None
    if blocked:
        state.recovery_stop_ms = max(stamp, held or 0)
        target_live = state.tracker.track is not None and state.tracker.track.observed
        rear = config.reactive_rear_m or 2. * config.half_width_m
        if held is not None and not target_live and state.idle_for_s < 1.0:
            wz = _try_front_hold_escape(config, state, points, rear, stop_line,
                                        front_clear, state.front_hold_for_s)
            if wz is not None:
                return Decision(_twist(0., 0., wz), AVOIDING,
                                "反应式避障：前障持续受阻，朝开阔侧原地脱困",
                                observed_front_hold=(stamp > held))
        return Decision(_twist(0., 0., 0.), AVOIDING, "反应式避障：重捕时正前近障，停车")
    if held is not None:
        if clearance is None or clearance <= limit or (held != 0 and stamp <= held):
            return Decision(None, AVOIDING, "反应式避障：等待新的正前净空")
        state.recovery_stop_ms = None
        if state.front_hold_escape_side != 0:
            state.reactive.target_heading = None
            state.reactive.remaining = 0.
            state.reactive.side = 0
            # last_seen_side is right-positive (+1 right -> wz < 0), opposite to
            # left-positive front_hold_escape_side (+1 left -> wz > 0).
            state.last_seen_side = float(-state.front_hold_escape_side)
        state.front_hold_escape_side = 0
    return None


def _backproject_box_to_depth(box, motion, range_m: float, config: Config):
    """Map a current-frame normalized bbox back to an ego-registered depth frame."""
    x1, y1, x2, y2 = box
    if not (0. <= x1 < x2 <= 1. and 0. <= y1 < y2 <= 1.):
        return None
    forward, left, yaw = motion
    c, s = math.cos(yaw), math.sin(yaw)
    z = max(0.5, float(range_m))
    intr = config.reactive_intrinsics
    half_tan = math.tan(config.half_fov_rad)

    def map_x(xn: float) -> float | None:
        t_now = (xn * intr[0] - 0.5 - intr[2]) / intr[1] if intr is not None else (2. * xn - 1.) * half_tan
        f_old = c * z + s * (z * t_now) + forward
        if f_old <= 0.1:
            return None
        r_old = -s * z + c * (z * t_now) - left
        t_old = r_old / f_old
        if intr is not None:
            return (t_old * intr[1] + intr[2] + 0.5) / intr[0]
        return 0.5 + 0.5 * t_old / max(1e-6, half_tan)

    old_x1, old_x2 = map_x(x1), map_x(x2)
    if old_x1 is None or old_x2 is None:
        return None
    lo, hi = max(0., min(old_x1, old_x2)), min(1., max(old_x1, old_x2))
    if hi - lo < 1e-3:
        return None
    return (lo, y1, hi, y2)


def _coasted_person_mask(obstacles: np.ndarray, track, config: Config, rear: float, use_body: bool):
    """Mask a briefly coasted/reacquiring person from steering obstacles without masking walls or foreground blockers."""
    pf = float(track.position[0]) - (rear / 2. if use_body else 0.)
    pr = -float(track.position[1])
    if pf <= 0. or not len(obstacles):
        return None
    f, r = obstacles.T
    near = max(0., pf - config.stop_distance_m)
    far = pf + max(config.stop_tolerance_m, 0.35)
    at_goal = (f >= near) & (f <= far)
    inside = at_goal & (np.abs(r - pr) <= 0.35)
    if not inside.any():
        return None
    adjacent = (at_goal[1:] & at_goal[:-1]
                & depth_mod._same_surface(f[1:], f[:-1])
                & (np.abs(r[1:] - r[:-1]) <= 0.12))
    group = np.cumsum(np.r_[False, ~adjacent])
    support = np.bincount(group, weights=inside)
    span = np.bincount(group)
    associated = 2 * support > span
    mask = at_goal & associated[group]
    return mask if mask.any() else None


def _reactive_decision(detections, depth, config, state, track, ego, dt, forward_floor, odom):
    stop = _twist(0., 0., 0.)
    rear = config.reactive_rear_m or 2. * config.half_width_m
    avoid = state.reactive
    depth_map = (depth or {}).get("map")
    bands = (depth or {}).get("bands") or {}
    has_bands = any(isinstance(v, (int, float)) and math.isfinite(v) and v > 0. for v in bands.values())
    if depth_map is None and not has_bands:
        # Silence leaves the existing packet's original deadline in place.
        return Decision(None, BLIND, "反应式避障：等待有效深度")
    bands_only = depth_map is None
    mount = None if bands_only else depth.get("body_from_optical")
    use_body = (not bands_only and mount is not None
                and config.reactive_intrinsics is not None
                and config.reactive_vertical_intrinsics is not None)
    waiting_for_mount = not bands_only and not use_body and (depth.get("body_mount_required") or avoid.body_projection)
    paired_map = depth.get("paired_map", depth_map)
    source_ms = depth.get("source_ms") or depth.get("received_ms", 0)
    paired_ms = depth.get("paired_source_ms", -1) if "paired_map" in depth else source_ms
    restart_margin = .03 if avoid.front_blocked or state.unpaired_front_stop_ms is not None else 0.
    available = track is not None and track.range_known and track.since_obs_s <= config.max_coast_s
    live = available and track.observed and not state.tracker.bearing_only_on_reused_depth
    target_obj = state.tracker.matched_object if live else None
    if (config.head_wz_max > 0.0 and config.head_search_rate > 0.0
            and config.head_search_sweep_rad > config.head_yaw_deadband_rad):
        scan = state.head_search
        objects = (detections or {}).get("objects")
        if scan.active:
            spotted = available or (objects is not None and select_target(objects, state.target, config) is not None)
            if spotted:
                # Target spotted during head scan: if current camera pose is
                # already within forward-coverage envelope (e.g. LiDAR guard),
                # hand off immediately to head-leads-base tracking instead of
                # turning the head away to 0 deg and losing the person again.
                lidar_ok = use_body and lidar_mod.covers_forward(
                    depth, half_width=_keepout_m(config), stop_m=config.obstacle_stop_m)
                if use_body and lidar_ok and _camera_covers_forward(mount, config, lidar_fresh=True):
                    state.head_search = HeadSearch()
                elif scan.phase != "center":
                    scan.phase = "center"
                    scan.elapsed = 0.0
                    return Decision(stop, SEARCHING, "等待头部扫视并回正")
                else:
                    return Decision(stop, SEARCHING, "等待头部扫视并回正")
            else:
                if scan.phase != "center" and objects is None:
                    scan.phase = "center"
                    scan.elapsed = 0.0
                return Decision(stop, SEARCHING, "等待头部扫视并回正")
        if live and scan.phase == "body":
            state.head_search = HeadSearch()
        if scan.phase == "ready" and not available and isinstance(objects, list):
            # Let a committed detour finish before interrupting the base.
            detour_complete = (avoid.remaining <= 0. and avoid.target_heading is not None
                               and (state.searching_for_s > 0. or
                                    abs(avoid.target_heading) <= reactive.return_tolerance(config.floor_wz)))
            seeking = (avoid.target_heading is None and (avoid.remaining <= 0. or avoid.target_room <= 0.))
            if (seeking or detour_complete) and select_target(objects, state.target, config) is None:
                scan.phase = "first"
                scan.first_side = -state.last_seen_side
                return Decision(stop, SEARCHING, "等待头部优先扫视寻找目标")
    current_target_close = False
    if waiting_for_mount or "paired_map" in depth:
        # This frame can veto an older pair. Only a registered frame at
        # least as recent as the obstruction can authorize a restart.
        current_range = target_distance(target_obj, depth, config) if target_obj else None
        current_target_close = current_range is not None and current_range <= config.arrival_distance_m
        if current_target_close:
            state.unpaired_target_stop_ms = max(source_ms, state.unpaired_target_stop_ms or 0)
        if depth_mod.front_obstructed(depth_map, config.obstacle_stop_m + restart_margin,
                                      _keepout_m(config), config.half_fov_rad, config.reactive_intrinsics):
            state.unpaired_front_stop_ms = max(source_ms, state.unpaired_front_stop_ms or 0)
            avoid.front_blocked = True
            state.last_clearance = None
            return Decision(stop, AVOIDING, "反应式避障：新深度显示前方受阻")
    if state.unpaired_front_stop_ms is not None and (not use_body or paired_ms < state.unpaired_front_stop_ms):
        return Decision(stop, AVOIDING, "反应式避障：等待新深度配对确认前方净空")
    if state.unpaired_target_stop_ms is not None and not use_body:
        return Decision(stop, AVOIDING, "反应式避障：目标进入停止距离，等待配对测距确认")
    if waiting_for_mount:
        return Decision(None, BLIND, WAITING_FOR_DEPTH_MOUNT)
    lidar_covers_front = use_body and lidar_mod.covers_forward(
        depth, half_width=_keepout_m(config), stop_m=config.obstacle_stop_m)
    if use_body and not _camera_covers_forward(mount, config, lidar_fresh=lidar_covers_front):
        return Decision(stop, BLIND, "反应式避障：相机未覆盖车身前方")
    if use_body and not state.reactive.body_projection:
        avoid = state.reactive = reactive.Avoidance(body_projection=True,
                                                    front_blocked=avoid.front_blocked,
                                                    last_target_yaw=avoid.last_target_yaw,
                                                    target_hue=avoid.target_hue)
    if use_body:
        depth_map = paired_map
        depth = dict(depth, map=depth_map)
    state.last_clearance, state.last_coverage = _clearance(depth, config)
    if state.last_coverage < config.coverage_min:
        return Decision(stop, BLIND, "反应式避障：前方深度覆盖不足")

    if bands_only:
        registered = False
        forward_stop = config.obstacle_stop_m
        depth_view = None
        raw_obstacles = reactive.obstacles_from_bands(bands, config.half_fov_rad)
        target_band = _band_of(_bearing(target_obj)) if target_obj is not None else None
        obstacles = reactive.obstacles_from_bands(
            bands, config.half_fov_rad,
            exclude_band=target_band,
            target_range=track.range_m if available else None,
        )
        on_goal = None
        goal_surface = None
    else:
        body = (mount, config.reactive_vertical_intrinsics) if use_body else None
        motion = depth.get("planar_delta")
        registered = motion is not None and any(motion)
        # A confirmed person's return beyond the requested stopping position need
        # not be bypassed. A distinct foreground surface in the same box still does.
        goal_surface = None
        if live:
            if use_body and "paired_map" in depth:
                capture = host = depth.get("paired_source_ms")
                frame = depth.get("paired_frame_id", depth.get("frame_id"))
            else:
                capture = depth.get("capture_ms", depth.get("source_ms"))
                host = depth.get("source_ms") or depth.get("received_ms")
                frame = depth.get("frame_id")
            person = state.tracker.person_at_depth(capture, config.max_obs_age_ms, frame, host_ms=host)
            box = (person or {}).get("bbox_norm")
            if (not use_body and motion is not None and depth.get("source_ms") is not None
                    and target_obj and target_obj.get("name", "").lower() == "person"):
                target_box = target_obj.get("bbox_norm")
                if person is None and target_box:
                    det_frame = (detections or {}).get("capture_frame_id")
                    det_cap = (detections or {}).get("capture_stamp_ns")
                    frame_ok = (det_cap is None and not det_frame) or (bool(det_frame) and det_frame == frame)
                    if frame_ok:
                        shifted = _backproject_box_to_depth(target_box, motion, track.range_m, config)
                        if shifted is not None:
                            person = target_obj
                            box = shifted
                elif person is target_obj and box and registered and abs(motion[2]) >= 0.08:
                    det_ts = (detections or {}).get("timestamp")
                    det_ms = det_ts * 1000. if type(det_ts) in (int, float) and math.isfinite(det_ts) else None
                    if det_ms is not None and host is not None and det_ms - host > 150.:
                        shifted = _backproject_box_to_depth(box, motion, track.range_m, config)
                        if shifted is not None:
                            box = shifted
            if box and person.get("name", "").lower() == "person":
                measured_range = person_torso_distance({"bbox_norm": box}, depth)
                point = state.tracker.last_measured_point
                if (person is target_obj and measured_range is not None and point is not None
                        and avoid.target_heading is None
                        and state.unpaired_target_stop_ms is None
                        and config.reactive_intrinsics is not None
                        and math.hypot(*point) <= config.stop_distance_m):
                    if use_body and track is not None:
                        body_angle = -track.bearing_rad
                        body_bearing = _clamp(-body_angle / max(1e-6, config.half_fov_rad), 1.)
                    else:
                        body_bearing = _bearing(target_obj)
                        body_angle = body_bearing * config.half_fov_rad
                    if _arrive_aligned(body_bearing, body_angle, config):
                        state.arrived = True
                        return Decision(stop, ARRIVED, "原目标已在要求的水平距离内",
                                        distance_m=math.hypot(*point), bearing=body_bearing)
                if measured_range is not None:
                    near = max(0., measured_range - config.stop_distance_m)
                    far = measured_range + max(config.stop_tolerance_m, 0.35)
                    goal_surface = (box, near, far)
        obstacles, on_goal = depth_mod.obstacle_samples(depth_map, config.half_fov_rad, config.reactive_intrinsics,
                                                        body=body, goal_surface=goal_surface)
        if registered:
            obstacles = reactive.register_depth(obstacles, motion)
        forward_stop = config.obstacle_stop_m
        if use_body:
            obstacles[:, 0] -= rear / 2.
            forward_stop = max(0., forward_stop + mount[0, 3] - rear / 2.)
        depth_view = (depth_map, mount if use_body else None,
                      config.reactive_intrinsics, config.reactive_vertical_intrinsics, motion)
        if registered or use_body:
            forward, right = obstacles.T
            in_corridor = (forward >= -rear) & (abs(right) <= _keepout_m(config))
            state.last_clearance = float(forward[in_corridor].min()) if in_corridor.any() else None
        raw_obstacles = obstacles
    # Both swept-footprint checks and braking distances use the nose as
    # origin. Fuse every hit before search or recovery can issue a pivot.
    scan = lidar_mod.nose_points(depth, rear)
    steering_scan = scan
    if len(scan):
        raw_obstacles = np.vstack((raw_obstacles, scan))
        if available and track.name.lower() == "person":
            steering_scan = lidar_mod.mask_target_legs(
                scan, float(track.position[0]) - rear / 2., -float(track.position[1]))
        forward, right = steering_scan.T
        ahead = forward[(forward >= 0.) & (abs(right) <= _keepout_m(config))]
        if ahead.size:
            nearest = float(ahead.min())
            if state.last_clearance is None or nearest < state.last_clearance:
                state.last_clearance = nearest
    if state.recovery_stop_ms is not None:
        if live:
            state.recovery_stop_ms = None
            state.front_hold_escape_side = 0
        else:
            brake = _recovery_brake(depth, config, state, raw_obstacles, use_body, forward_stop, paired_ms)
            if brake is not None:
                return brake
    if state.unpaired_front_stop_ms is not None:
        if state.last_clearance is None:
            return Decision(stop, AVOIDING, "反应式避障：等待前方净空读数")
        if state.last_clearance > forward_stop + restart_margin:
            state.unpaired_front_stop_ms = None
    paired_range = None
    if state.unpaired_target_stop_ms is not None:
        paired_range = target_distance(target_obj, depth, config) if target_obj else None
        paired_close = paired_range is not None and paired_range <= config.arrival_distance_m
        # Current agreement on standoff can support a checked alignment turn.
        # Travel requires a range measurement at least as recent as the veto.
        if not (current_target_close and source_ms >= state.unpaired_target_stop_ms and paired_close):
            if paired_ms < state.unpaired_target_stop_ms or paired_range is None or current_target_close:
                return Decision(stop, AVOIDING, "反应式避障：目标进入停止距离，等待配对测距确认")
            if not paired_close:
                state.unpaired_target_stop_ms = None
    view_tangent = None
    if not bands_only and not use_body and config.reactive_intrinsics is not None:
        camera_width, fx, cx = config.reactive_intrinsics
        view_tangent = min(cx, camera_width - 1. - cx) / fx
        obstacles, on_goal = depth_mod.obstacle_samples(depth_map, config.half_fov_rad, config.reactive_intrinsics,
                                                        supported_surface=True, goal_surface=goal_surface)
        if registered:
            obstacles = reactive.register_depth(obstacles, motion)

    if avoid.target_heading is not None and avoid.remaining <= 0.:
        if live:
            avoid.target_heading = None
            avoid.target_hue = getattr(track, "hue", "")
        else:
            # Do not pivot away from an already-visible tentative track or
            # unique hue-matched person when odometry drift flipped target_heading.
            cand_yaw = None
            if state.tracker.track is not None and state.tracker.track.state == TENTATIVE:
                cand_yaw = -state.tracker.track.bearing_rad
            elif state.target.lower().split("#", 1)[0] == "person":
                known_hues = set(state.tracker._confirmed_hues)
                if avoid.target_hue and avoid.target_hue != "neutral":
                    known_hues.add(avoid.target_hue)
                if known_hues:
                    hue_hits = [
                        obj for obj in ((detections or {}).get("objects") or [])
                        if str(obj.get("name", "")).lower() == "person"
                        and float(obj.get("confidence") or 0.) >= config.min_confidence
                        and hue_of(obj) in known_hues
                    ]
                    if len(hue_hits) == 1:
                        cand_yaw = -_bearing(hue_hits[0]) * config.half_fov_rad
                        if use_body:
                            cam_yaw_cand, _ = _camera_yaw_pitch(depth)
                            if cam_yaw_cand is not None:
                                cand_yaw += cam_yaw_cand
            if cand_yaw is not None and avoid.target_heading * cand_yaw < 0.:
                avoid.target_heading = cand_yaw
    detouring = avoid.target_heading is not None
    search_view = use_body or config.reactive_intrinsics is not None or bands_only
    scan_after_detour = (detouring and avoid.remaining <= 0. and not live and search_view
                         and (state.searching_for_s > 0.
                              or abs(avoid.target_heading) <= reactive.return_tolerance(config.floor_wz)))
    if scan_after_detour or (not available and not detouring and (avoid.remaining <= 0. or avoid.target_room <= 0.)):
        angle = state.reactive.last_target_yaw
        yaw_limit = min(config.search_rate, config.wz_max)
        # Sweep towards the last sighting and up to one half-view beyond it.
        # Both the compensated angle and the existing search timeout bound a
        # pivot, including when a stationary base reports zero yaw.
        initial = angle is None and not detouring
        if initial:
            objects = (detections or {}).get("objects")
            if not isinstance(objects, list):
                return Decision(None, BLIND, "首次搜索：等待有效检测")
            if select_target(objects, state.target, config) is not None:
                return Decision(stop if any(state.commanded) else None, SEARCHING, "首次搜索：等待目标确认")
        if not search_view or yaw_limit <= 0 or (not initial and
                (angle is None or state.searching_for_s >= config.search_timeout_s)):
            return Decision(None, BLIND, "反应式避障：等待目标")
        if yaw_limit < config.floor_wz:
            return Decision(None, BLIND, "反应式避障：等待目标，原地转向未达执行阈值")
        search_pts = (np.vstack((raw_obstacles, avoid.near_points[:, :2]))
                      if len(avoid.near_points) and len(raw_obstacles)
                      else (avoid.near_points[:, :2] if len(avoid.near_points) else raw_obstacles))
        turn_clear = reactive.turning_clear(search_pts, avoid.near_front, front=0., rear=rear,
                                            half_width=config.half_width_m, padding=.10 * config.half_width_m,
                                            turn_radius=config.turn_radius_m)
        if initial or turn_clear or any(state.commanded):
            brake = _recovery_brake(depth, config, state, raw_obstacles, use_body, forward_stop, paired_ms)
            if brake is not None:
                return brake
        if not turn_clear:
            return Decision(stop if initial and any(state.commanded) else None,
                            BLIND, "反应式避障：等待目标，原地转向净空不足")
        if initial:
            return _search(config, state, dt, odom, initial=True)
        hint = None
        if avoid.remaining <= 0. and state.target.lower().split("#", 1)[0] == "person":
            hint = state.tracker.search_bearing(detections, depth, config, ego[2], dt)
        if hint is None:
            if (state.tracker.track is not None and state.tracker.track.state == TENTATIVE
                    and state.tracker.track.hits >= 2):
                return Decision(stop if any(state.commanded) else None, SEARCHING,
                                "反应式避障：候选人可见，暂停旋转等待确认")
            sweep = angle - state.last_seen_side * config.half_fov_rad
            candidate = state.tracker.search_hint
            # After the tail clears, an outward sweep can lose an edge box
            # before the next images arrive. Aim at the saved target while
            # checking it, without accepting the new person's bearing.
            keep_in_view = (scan_after_detour and candidate is not None
                            and angle * candidate.border_turn > 0. and angle * sweep < 0.)
            tolerance = reactive.return_tolerance(config.floor_wz)
            if not keep_in_view:
                angle = sweep
                if -angle * state.last_seen_side <= tolerance:
                    if candidate is not None:
                        return Decision(None, SEARCHING, "反应式避障：等待候选人方位确认")
                    if state.tracker.track is not None and state.tracker.track.state == TENTATIVE:
                        return Decision(stop if any(state.commanded) else None, SEARCHING,
                                        "反应式避障：候选人可见，暂停旋转等待确认")
                    if state.searched_rad < min(math.pi, config.search_sweep_rad):
                        rate = min(yaw_limit, max(config.floor_wz, config.search_rate))
                        state.searching_for_s += dt
                        step_rad = abs(ego[2]) * dt if abs(ego[2]) > 1e-4 else rate * dt
                        state.searched_rad += step_rad
                        return Decision(_twist(0., 0., -state.last_seen_side * rate),
                                        SEARCHING, "反应式避障：扩大范围旋转寻找目标")
                    return Decision(None, BLIND, "反应式避障：等待目标")
        else:
            angle = hint
        state.searching_for_s += dt
        centered = config.bearing_std_rad
        if state.tracker.person_continuously_visible:
            # The original is already in view. A heading acceptable on
            # arrival needs no floor-speed pivot while its range is checked.
            centered = max(centered, config.arrive_align_tol * config.half_fov_rad)
        if hint is not None and abs(angle) <= centered:
            return Decision(stop if any(state.commanded) else None, SEARCHING, "反应式避障：候选人居中，等待确认")
        yaw = min(yaw_limit, max(config.floor_wz, abs(angle)))
        state.searched_rad += abs(ego[2]) * dt if abs(ego[2]) > 1e-4 else yaw * dt
        reason = "反应式避障：朝候选人转向，等待确认" if hint is not None else "反应式避障：近场清晰，朝最近目标方位复探"
        return Decision(_twist(0., 0., math.copysign(yaw, angle)), SEARCHING, reason)
    inner = max(0., config.stop_distance_m - config.stop_tolerance_m)
    distance = track.range_m if available else state.reactive.target_room + inner
    angle = -track.bearing_rad if available else 0.
    bearing = _clamp(-angle / max(1e-6, config.half_fov_rad), 1.)
    in_arrival_band = live and not detouring and distance <= config.arrival_distance_m
    if in_arrival_band:
        state.close_for_s += dt
    if (in_arrival_band
            and (_arrive_aligned(bearing, angle, config)
                 or state.close_for_s >= config.arrive_patience_s)
            and (state.unpaired_target_stop_ms is None or paired_range <= config.arrival_distance_m)):
        state.arrived = True
        return Decision(stop, ARRIVED, "目标距离和朝向已达标", distance_m=distance, bearing=bearing)

    room = max(0., distance - inner)
    state.reactive.target_room = (room if live else
                                  max(0., min(room, state.reactive.target_room - max(0., ego[0]) * dt)))
    room = avoid.target_room
    if not live and detouring:
        # With the target out of view, finish only the observed bypass.
        room = max(room, avoid.remaining)
    if state.unpaired_target_stop_ms is not None:
        room = 0.
    gain = _forward_gain(config, state, distance, live, distance <= config.arrival_distance_m, dt)
    yaw_gain = config.response_yaw_gain if config.response_yaw_gain is not None else config.k_yaw
    # Only steering uses the associated surface. Braking and turn clearance
    # continue to see all measured points, including the person.
    if on_goal is None and available and not live and track.name.lower() == "person" and len(obstacles):
        on_goal = _coasted_person_mask(obstacles, track, config, rear, use_body)
    goal_points = obstacles[on_goal] if (on_goal is not None and on_goal.any()) else None
    goal_only_front_block = False
    front_edge_close = False
    if on_goal is not None:
        obstacles = obstacles[~on_goal]
    if len(steering_scan):
        obstacles = np.vstack((obstacles, steering_scan))
    if on_goal is not None:
        if (live and state.last_clearance is not None
                and state.last_clearance <= forward_stop + restart_margin and on_goal.any()):
            nf, nr = obstacles.T
            non_goal_in_corridor = (nf >= -rear) & (abs(nr) <= _keepout_m(config))
            goal_only_front_block = (
                not non_goal_in_corridor.any()
                or float(nf[non_goal_in_corridor].min()) > forward_stop + restart_margin
            )
            if state.last_clearance <= min(forward_stop + 0.05, config.arrival_distance_m) and goal_only_front_block:
                near_target = (
                    distance <= config.arrival_distance_m
                    or (forward_stop <= config.arrival_distance_m
                        and distance <= config.arrival_distance_m + 0.35)
                )
                if near_target:
                    front_edge_close = True
                    avoid.side = 0
                    avoid.target_heading = None
                    avoid.near_front = None
                    if not in_arrival_band:
                        state.close_for_s += dt
                    aligned_enough = (
                        (_arrive_aligned(bearing, angle, config) or state.close_for_s >= config.arrive_patience_s)
                        if distance <= config.arrival_distance_m
                        else state.close_for_s >= config.arrive_patience_s
                    )
                    if (aligned_enough
                            and (state.unpaired_target_stop_ms is None
                                 or paired_range <= config.arrival_distance_m + 0.35)):
                        state.arrived = True
                        return Decision(stop, ARRIVED, "目标距离和朝向已达标",
                                        distance_m=distance, bearing=bearing)
                    if distance > config.arrival_distance_m and state.last_clearance <= forward_stop:
                        return Decision(stop, AVOIDING, "反应式避障：目标在前方停止距离内，保持停车",
                                        distance_m=distance, bearing=bearing)
                elif state.last_clearance <= forward_stop:
                    return Decision(stop, AVOIDING, "反应式避障：目标在前方停止距离内，保持停车",
                                    distance_m=distance, bearing=bearing)
    if not in_arrival_band and not front_edge_close:
        state.close_for_s = 0.0
    if not bands_only:
        reactive.update_blind_zone(
            obstacles, avoid, rear=rear, half_width=config.half_width_m,
            stop_line=forward_stop, depth_view=depth_view, view_tangent=view_tangent,
            half_fov_rad=config.half_fov_rad, goal_points=goal_points,
        )
        if avoid.near_front is not None:
            nf_dist = avoid.near_front[0]
            if state.last_clearance is None or nf_dist < state.last_clearance:
                state.last_clearance = nf_dist
    depth_age_ms = depth.get("age_ms")
    effective_wz_max = config.wz_max
    if depth_age_ms is not None and depth_age_ms > 450:
        effective_wz_max = min(config.wz_max, max(config.floor_wz, 0.55))
    target_speed = gain * room
    if live and forward_floor > 0. and room > .10 and 0. < target_speed < forward_floor:
        target_speed = forward_floor

    if depth.get("depth_stale_lidar_guard"):
        if not lidar_covers_front:
            return Decision(stop, BLIND, "反应式避障：等待有效深度")
        target_speed = min(target_speed, 0.15)

    if lidar_covers_front:
        cam_yaw_now, _ = _camera_yaw_pitch(depth)
        if cam_yaw_now is not None and abs(cam_yaw_now) > config.head_forward_max_yaw_rad:
            target_speed = min(target_speed, config.head_lidar_offaxis_vx_max)

    pivot_floor = reactive.pivot_safety_floor(forward_stop)
    if lidar_covers_front and config.turn_radius_m is not None:
        # When 360-deg LiDAR checks the rounded chassis turning circle, keep
        # only a minimal nose scuff floor (0.12 m) instead of locking out
        # in-place turns at camera-shifted forward_stop - 0.15.
        pivot_floor = min(pivot_floor, 0.12)

    vx, wz = reactive.command(
        obstacles, angle, room, state.reactive, front=0., rear=rear,
        half_width=config.half_width_m, margin=.10 * config.half_width_m,
        speed=min(config.vx_max, target_speed), yaw_limit=effective_wz_max,
        braking=.45, hold=config.reactive_hold_s, forward_floor=forward_floor,
        yaw_floor=config.floor_wz_moving, standstill_floor=config.floor_wz,
        yaw_gain=yaw_gain / max(1e-6, config.half_fov_rad), measured=ego, dt=dt,
        forward_stop=forward_stop, target_observed=live,
        front_clearance=state.last_clearance, turn_obstacles=raw_obstacles,
        side_coverage=(1., 1.) if bands_only else depth_mod.side_coverage(depth_map),
        half_fov_rad=config.half_fov_rad, turn_radius=config.turn_radius_m,
        pivot_floor=pivot_floor,
    )
    # Outermost hard safety filter:
    # 1. Once stopped, require room beyond the stop line before walking again.
    # 2. Never pivot in place if turn_clear is False or clearance < pivot_floor.
    state.reactive.front_blocked = (state.last_clearance is not None
                                    and state.last_clearance <= forward_stop + restart_margin)
    if state.reactive.front_blocked:
        if vx:
            wz = avoid.standstill_wz or 0.
        vx = 0.
    pivot_blocked = (not avoid.turn_clear
                     or (state.last_clearance is not None
                         and state.last_clearance < pivot_floor - 1e-4))
    if not vx and pivot_blocked:
        wz = 0.
    vy = 0.
    # Scheme B: LiDAR-guarded short slow reverse escape when trapped with both
    # front_blocked and in-place pivoting blocked (turn_clear=False or
    # clearance < pivot_floor), verified rear corridor is open, and odometry
    # bounds total backup distance to <= reverse_escape_max_m (0.25 m).
    trapped_for_reverse = (
        avoid.front_blocked
        and pivot_blocked
        and not vx and not wz and not vy
        and config.allow_reverse_escape
        and config.vx_min <= -0.05
        and odom is not None
        and lidar_mod.rear_clear_for_reverse(
            depth, rear=rear, half_width=_keepout_m(config),
            back_stop_m=config.reverse_escape_clear_m,
        )
    )
    if trapped_for_reverse:
        state.reverse_stuck_s += max(0.0, dt)
        if ((state.reverse_stuck_s >= config.reverse_escape_wait_s or state.reverse_escaping)
                and state.reverse_escape_m < config.reverse_escape_max_m):
            state.reverse_escaping = True
            rev_vx = max(config.vx_min, -config.reverse_escape_speed)
            step_m = max(abs(min(0.0, float(ego[0]))), abs(rev_vx) * max(0.0, dt) * 0.5)
            state.reverse_escape_m += step_m
            return Decision(_twist(rev_vx, 0.0, 0.0), AVOIDING,
                            "反应式避障：雷达护航短距后退脱困",
                            distance_m=distance, bearing=bearing,
                            k_fwd_effective=gain, k_yaw_effective=yaw_gain)
    else:
        if not pivot_blocked or not avoid.front_blocked or vx > 0.0:
            state.reverse_stuck_s = 0.0
            state.reverse_escape_m = 0.0
            state.reverse_escaping = False
    if (config.use_lateral and config.vy_max > 0. and avoid.front_blocked and not vx and not wz
            and not goal_only_front_block
            and (not live or (distance is not None and distance > config.arrival_distance_m))
            and abs(avoid.last_heading) >= .20
            and state.last_clearance is not None and state.last_clearance >= pivot_floor - 1e-4):
        side_dir = 1. if avoid.last_heading > 0. else -1.
        keepout = _keepout_m(config)
        if len(avoid.near_points):
            side_obs = (np.vstack((raw_obstacles, avoid.near_points[:, :2]))
                        if len(raw_obstacles) else avoid.near_points[:, :2])
        else:
            side_obs = raw_obstacles
        if len(side_obs):
            rf, rr = side_obs.T
            beside_band = (rf >= -rear - .10) & (rf <= forward_stop + .15) & (-side_dir * rr > 0.)
            side_clear = float(np.min(-side_dir * rr[beside_band], initial=math.inf)) - keepout
        else:
            side_clear = math.inf
        if side_clear >= .08:
            vy = side_dir * min(config.vy_max, max(config.floor_vy, .35 * config.vy_max))
    if (avoid.front_blocked and not vx and not vy and not wz
            and not goal_only_front_block
            and (not live or (distance is not None and distance > config.arrival_distance_m))):
        avoid.front_blocked_s += dt
        esc_wz = _try_front_hold_escape(config, state, raw_obstacles, rear, forward_stop,
                                        state.last_clearance, avoid.front_blocked_s,
                                        pivot_floor=pivot_floor)
        if esc_wz is not None:
            return Decision(_twist(0., 0., esc_wz),
                            AVOIDING, "反应式避障：前障持续受阻，朝开阔侧原地脱困",
                            distance_m=distance, bearing=bearing,
                            k_fwd_effective=gain, k_yaw_effective=yaw_gain)
    else:
        avoid.front_blocked_s = 0.
        if not avoid.front_blocked:
            state.front_hold_escape_side = 0
    if not vx and not vy and not live and avoid.target_heading is not None and avoid.remaining <= 0.:
        brake = _recovery_brake(depth, config, state, raw_obstacles, use_body, forward_stop, paired_ms)
        if brake is not None:
            return brake
    status = AVOIDING if state.reactive.remaining or not vx else APPROACHING
    reason = "反应式避障"
    if avoid.front_blocked:
        reason = "反应式避障：侧移绕障" if vy else "反应式避障：前向制动，等待净空"
    elif avoid.target_heading is not None:
        if avoid.remaining <= 0.:
            reason = "反应式避障：回正并重捕目标"
        elif not vx and avoid.near_front is not None:
            reason = "反应式避障：前向制动，检查绕行侧"
        elif avoid.side_limited:
            reason = "反应式避障：侧近障碍限制前进"
        else:
            reason = "反应式避障：保持绕行侧"
    if avoid.forward_below_floor and not avoid.front_blocked:
        reason += "，前进速度低于底盘下限"
    if not vx and not vy and not wz and avoid.standstill_wz is not None:
        if not avoid.standstill_wz:
            reason += "，原地转向未达执行阈值"
        elif not avoid.turn_clear:
            reason += "，原地转向净空不足"
    return Decision(_twist(vx, vy, wz), status, reason, distance_m=distance, bearing=bearing,
                    k_fwd_effective=gain, k_yaw_effective=yaw_gain)


def _decide(detections, depth, odom, config: Config, state: State,
            dt: float, forward_floor: float) -> Decision:
    """One tick.

    `detections` — vop's latest payload, or None if stale/absent.
    `depth`      — `{"map": ndarray|None, "bands": dict}`, or None.
    `odom`       — `{"vx"|"vy"|"wz": float|None}` from motus.odom/1, or None if
                   unwired. **`None` and `0.0` are different** and the stuck
                   detector depends on it: a robot with no odometry must not
                   look like a robot that has stopped.
    `dt`         — seconds since the previous tick.
    """
    if state.arrived:
        return Decision(None, ARRIVED, "arrived; waiting for the next instruction")
    if state.failed_reason:
        # Terminal too. A failed task must keep reporting the same reason
        # rather than quietly re-entering the loop on the next frame.
        return Decision(None, FAILED, state.failed_reason)

    if not state.target:
        return Decision(None, IDLE, "no navigation target")

    if state.mode == "rotate":
        return _decide_rotate(detections, depth, odom, config, state, dt)

    if config.reactive_unregistered_depth:
        stop = _twist(0., 0., 0.) if any(state.commanded) else None
        return Decision(stop, BLIND, "深度与目标图像的配准未确认，等待相机标定")

    # The tracker runs **before** the blind check, so a spell with no
    # observation is a run of misses rather than time that did not happen. It
    # is also the only way the coast clock advances while the card is blind —
    # otherwise a camera that stopped publishing would leave a track coasting
    # for ever, and the robot driving towards a prediction nobody is checking.
    ego, ego_measured = _ego_twist(odom, state)
    avoid = state.reactive
    rear = config.reactive_rear_m or 2. * config.half_width_m
    reactive.advance_detour(avoid, ego, dt, rear)
    if avoid.last_target_yaw is not None:
        avoid.last_target_yaw -= ego[2] * dt
    reacquire_yaw = avoid.target_heading if avoid.target_heading is not None else avoid.last_target_yaw
    target_depth = depth
    if depth:
        if "paired_map" in depth:
            target_depth = {"map": depth["paired_map"], "body_from_optical": depth.get("body_from_optical")}
        elif depth.get("body_from_optical") is None and (depth.get("body_mount_required") or avoid.body_projection):
            target_depth = None
    if avoid.target_heading is not None and (state.tracker.track is None or not state.tracker.track.observed):
        avoid.detour_lost_s += dt
    else:
        avoid.detour_lost_s = 0.
    active_bypass = avoid.remaining > 0.
    lone_centered_person = False
    if avoid.detour_lost_s >= 2.5:
        people = [
            obj for obj in ((detections or {}).get("objects") or [])
            if str(obj.get("name", "")).lower() == "person"
            and float(obj.get("confidence") or 0.) >= 0.85
        ]
        if len(people) == 1 and abs(_bearing(people[0])) <= 0.35:
            lone_centered_person = (not active_bypass) or avoid.detour_lost_s >= 4.0
    allow_soft_reacquire = (
        lone_centered_person
        or (not active_bypass
            and (avoid.target_heading is None
                 or state.searching_for_s > 0.
                 or abs(avoid.target_heading) <= reactive.return_tolerance(config.floor_wz)))
    )
    track = state.tracker.step(detections=detections, depth=target_depth,
                               target=state.target, config=config,
                               ego=ego, ego_measured=ego_measured, dt=dt,
                               reacquire_yaw=reacquire_yaw,
                               reacquire_hue=avoid.target_hue,
                               # A bearing alone must not interrupt a committed bypass or passage.
                               allow_delayed_bearing=(avoid.target_heading is None and not active_bypass),
                               allow_soft_reacquire=allow_soft_reacquire)

    point = state.tracker.last_measured_point
    if point is not None:
        avoid.last_target_yaw = math.atan2(point[1], point[0])
        if avoid.target_heading is not None:
            avoid.target_heading = avoid.last_target_yaw
    if (track is not None and track.observed and track.since_obs_s == 0.
            and not state.tracker.bearing_only_on_reused_depth):
        avoid.last_target_yaw = -track.bearing_rad
        if avoid.target_heading is None:
            avoid.target_hue = getattr(track, "hue", "")
        state.last_seen_side = math.copysign(1., track.bearing_rad)
        state.searching_for_s = 0.
        state.searched_rad = 0.
    decision = _reactive_decision(detections, depth, config, state, track, ego, dt, forward_floor, odom)
    vx = decision.values[0] if decision.publishes and decision.values else 0.0
    stuck = _stuck(odom, state, vx, dt, config)
    if stuck:
        state.failed_reason = stuck
        return Decision(None, FAILED, stuck,
                        distance_m=decision.distance_m, bearing=decision.bearing)
    state.last_odom_vx = odom.get("vx") if isinstance(odom, dict) else None
    state.commanded_vx = vx
    return decision


def _account_idle(decision: Decision, state: State, config: Config,
                  dt: float) -> Decision:
    """Turn "has not moved for a while" into a failure, and nothing else into one.

    Deliberately not a per-phase wall clock. A robot walking steadily towards
    something thirty metres away is working, and a timeout on "how long has this
    navigate_to been running" would kill it for succeeding slowly. What actually
    distinguishes a stuck task is that **no motion is being commanded** — and
    that one test covers every way of getting there at once: blind, occluded,
    refused downstream, or simply deciding nothing, without this function having
    to enumerate them.

    A stopped recovery action stays active while new source-stamped depth
    confirms its front obstruction. Arrival is a successful terminal stop.
    """
    if decision.status in (ARRIVED, FAILED, IDLE):
        return decision
    if state.mode == "rotate" and state.rotate_continuous:
        state.idle_for_s = 0.0
        return decision
    if state.mode != "rotate" and decision.status == SEARCHING and state.head_search.active:
        state.idle_for_s = 0.0
        return decision

    moving = any(abs(v) > 1e-6 for v in (decision.values or ()))
    if decision.head_values:
        moving = moving or any(abs(v) > 1e-6 for v in decision.head_values)
    translating = decision.values is not None and (
        abs(decision.values[0]) > 1e-6 or abs(decision.values[1]) > 1e-6
    )
    # If odometry is wired and confirms the chassis is physically stationary while
    # only a sub-0.05 m/s forward micro-creep (below _check_stuck's threshold) is
    # commanded with no lateral/yaw motion, do not let it defeat idle/blocked timeouts.
    if (moving and decision.values is not None
            and 0. < abs(decision.values[0]) <= 0.05
            and abs(decision.values[1]) <= 1e-6 and abs(decision.values[5]) <= 1e-6
            and state.last_odom_vx is not None and abs(state.last_odom_vx) < 0.01):
        moving = False
        translating = False
    target_live = state.tracker.track is not None and state.tracker.track.observed
    # A newly measured obstruction calls for the same stationary action.
    # Repeated/stale depth and failed publications still consume the idle timeout.
    if decision.observed_front_hold:
        state.idle_for_s = 0.0
        state.blocked_for_s = 0.0
        if target_live:
            state.front_hold_for_s = 0.0
            state.front_hold_escape_side = 0
            return decision
        state.front_hold_for_s += dt
        if state.front_hold_for_s < config.front_hold_timeout_s:
            return decision
        state.failed_reason = (
            f"front obstacle held for {config.front_hold_timeout_s:.0f}s "
            f"while target lost ({decision.reason}); giving up")
        return Decision(None, FAILED, state.failed_reason,
                        distance_m=decision.distance_m, bearing=decision.bearing)
    if decision.status == AVOIDING and not translating:
        state.blocked_for_s += dt
        if state.blocked_for_s >= config.blocked_timeout_s:
            state.failed_reason = (
                f"前方被挡住了 {config.blocked_timeout_s:.0f}s，绕不过去：{decision.reason}"
            )
            return Decision(None, FAILED, state.failed_reason,
                            distance_m=decision.distance_m, bearing=decision.bearing)
    else:
        state.blocked_for_s = 0.0
    in_recovery_hold = (
        state.recovery_stop_ms is not None
        and (decision.values is None or state.front_hold_escape_side != 0)
    )
    if moving and not in_recovery_hold:
        state.idle_for_s = 0.0
        state.front_hold_for_s = 0.0
        state.front_hold_escape_side = 0
        return decision
    if in_recovery_hold and not target_live:
        state.front_hold_for_s += dt
        if state.front_hold_for_s >= config.front_hold_timeout_s:
            state.failed_reason = (
                f"front obstacle held for {config.front_hold_timeout_s:.0f}s "
                f"while target lost ({decision.reason}); giving up")
            return Decision(None, FAILED, state.failed_reason,
                            distance_m=decision.distance_m, bearing=decision.bearing)
    else:
        state.front_hold_for_s = 0.0
        state.front_hold_escape_side = 0

    state.idle_for_s += dt
    if state.idle_for_s < config.idle_timeout_s:
        return decision

    state.failed_reason = (
        f"no motion command issued for {config.idle_timeout_s:.0f}s "
        f"(last state: {decision.status} — {decision.reason}); giving up")
    return Decision(None, FAILED, state.failed_reason,
                    distance_m=decision.distance_m, bearing=decision.bearing)


def _keepout_m(config: Config) -> float:
    """The half-width to keep clear: 1.1x declared body half-width."""
    return reactive.passage_width(config.half_width_m)


def _clearance(depth, config: Config, lateral_offset_m: float = 0.0):
    """`(nearest obstacle in the corridor, how much of it was measured)`.

    With a depth map this is the metric corridor — the space the robot will
    actually pass through. With only the summary it falls back to the angular
    thirds, and **says so by reporting full coverage it has not earned**: the
    summary has no way to express how much of a band was measured, so the
    fallback cannot detect a band full of holes. That is one of the degradations
    the card reports at start; it is not something this function can fix.
    """
    from . import depth as depth_mod

    bands = (depth or {}).get("bands") or {}
    if (depth or {}).get("map") is None:
        band = ("center" if abs(lateral_offset_m) < 1e-6
                else "right" if lateral_offset_m > 0 else "left")
        return bands.get(band), 1.0
    return depth_mod.corridor(depth["map"],
                              half_width_m=_keepout_m(config),
                              half_fov_rad=config.half_fov_rad,
                              reference_m=config.obstacle_stop_m,
                              lateral_offset_m=lateral_offset_m,
                              intrinsics=config.reactive_intrinsics)


def _search(config: Config, state: State, dt: float, odom=None, *, initial=False) -> Decision:
    """Target not in frame. Turn towards where it last was, then give up.

    Two ways to stop, and the first is the better one. With odometry the sweep
    is measured in **radians actually turned**, so a full circle means a full
    circle. Without it the only available measure is wall-clock, which gives up
    early on a robot that turns slowly and late on one that spins — a timeout
    is the fallback, not the design.

    That is what this docstring claimed while the code accumulated the
    **commanded** rate, which measures the turn the robot was asked for rather
    than the one it performed. The two diverge exactly where the sweep matters:
    a chassis that refuses the command, a gait that has not started yet, a robot
    held or blocked mid-turn. All of those "complete" a full circle on schedule
    and report `target lost` for something that was behind the robot the whole
    time.

    **Measured on r1_sz, 2026-09-24**, which settled both the direction of the
    error and its size. Neither was guessable beforehand, and they point
    opposite ways:

      - `wz` itself is sound — two full turns in place integrated to 362.9 deg
        and 349.1 deg against a true 360.
      - Under this card's own search command the chassis turns **slower** than
        commanded: about 0.93 rad/s against a commanded 1.0. So the old
        accumulator *over*counted and the sweep ended short — 6.4 rad of
        commanded rotation is about 5.95 rad of real rotation, giving up some
        **30 deg before closing the circle**. A target in that last sector was
        reported `target lost` without ever being looked at, and that sector is
        the far side from `last_seen_side`, which is where a target that went
        missing tends to be.
      - The run that produced those numbers swept 6.5 rad, and a human watching
        it described "a bit more than one turn". 6.5 rad is 372 deg. That
        agreement is the evidence that this counter now means what it says.

    The 30 deg is estimated from second-resolution logs; the honest range is
    10-55 deg. Tightening it needs `searched_rad` sampled at 100 ms through a
    sweep, which costs another spin of the robot and changes no decision here.

    Had the error gone the other way — a chassis turning *faster* than
    commanded — the same fix would instead stop the robot over-rotating, which
    on this robot is not merely slow: `_avoid` never restricts rotation, so
    every extra second of spin sweeps the shoulders through space no corridor
    has checked.
    """
    state.missing_frames += 1
    if not initial and state.missing_frames < config.lost_frames:
        # Briefly occluded — a person walking past. Emitting nothing for a few
        # frames lets the watchdog hold rather than starting a search for
        # something that has not actually gone.
        return Decision(None, SEARCHING,
                        f"target briefly out of sight ({state.missing_frames}/{config.lost_frames} frames)")

    # ``adopt_limits`` has already established that no yaw command can clear
    # this chassis's limits/deadband.  Publishing a zero twist here would keep
    # its watchdog alive while claiming to search for up to the timeout, even
    # though the required motion is impossible.  Fail immediately so the
    # caller can select another strategy rather than waiting for a search that
    # cannot start.
    if config.search_rate <= 0.0:
        state.failed_reason = (
            f"cannot search for {state.target!r}: downstream chassis has no "
            "executable yaw search rate")
        return Decision(None, FAILED, state.failed_reason)

    state.searching_for_s += dt
    # Negated, for the same reason the main loop negates its bearing:
    # `last_seen_side` is +1 when the target was to the *right*, and turning
    # right is *clockwise*, which is negative wz. Without the minus sign the
    # robot sweeps away from the last place it saw the thing — which still
    # finds it eventually, by going all the way round, and so reads as "search
    # is just slow" rather than as a wrong sign.
    rate = min(config.search_rate, config.wz_max) if initial else config.search_rate
    wz = -rate * state.last_seen_side

    # **The component along the direction we are turning, signed — not `abs`.**
    #
    # Three things make the obvious `abs(measured) * dt` wrong, and all three
    # inflate the sweep, i.e. give up early on a target that is really there:
    #
    #   - yaw rate carries noise, and `abs` rectifies it, so a *stationary*
    #     robot accumulates sweep. R1's `yaw_speed` also has a small zero bias
    #     (~0.12 deg/s measured while standing still), which `abs` cannot
    #     cancel either. Signed accumulation cancels both exactly.
    #   - a rotation in the *opposite* direction would count as progress,
    #     including the robot being turned by hand or shoved.
    #   - body sway during a legged gait reverses sign within a step.
    #
    # The accumulator is floored at zero so an opposing turn cannot bank
    # negative credit that a later real sweep has to pay off.
    measured = _measured_yaw_rate(odom)
    sweep_measured = measured is not None
    if initial and not sweep_measured:
        # Only the preceding packet could have turned the base during this tick.
        measured = state.commanded[2]
    if measured is not None:
        direction = 1.0 if wz >= 0 else -1.0
        state.searched_rad = max(0.0, state.searched_rad
                                 + measured * direction * dt)
    else:
        # No odometry, or a robot that does not measure yaw rate — `None`, never
        # 0.0, which is the whole reason the format forbids reporting zero for an
        # unmeasured axis. Fall back to the commanded rate, which is the turn
        # actually performed only while `search_rate` clears the deadband: below
        # it the command is zeroed downstream and this would count a rotation
        # that never happened. Keeping search_rate above the threshold is what
        # makes the two agree.
        state.searched_rad += abs(wz) * dt

    # Exhausted searches used to go quiet, which left the caller with no answer
    # at all — the task neither succeeded nor failed, and only the ACP timeout
    # eventually noticed. "I turned all the way round and it is not here" is a
    # result, and the caller is owed it.
    if state.searched_rad >= config.search_sweep_rad:
        # The suggestion is part of the answer, not politeness. A detector's
        # class for one object is not stable — the same fire extinguisher on
        # r1_sz was reported 373 times as `fire extinguisher` in one recording
        # and as `bottle` twenty minutes later — so "not found" far more often
        # means the name does not match than that the thing is absent. A caller
        # told only "lost" retries the same wrong name or gives up.
        # Say which of the two measures ended it. "Swept a full circle" and
        # "was told to sweep a full circle" are different claims, and only one
        # of them is evidence the target is not there.
        state.failed_reason = (
            f"swept {state.searched_rad:.1f} rad "
            f"({'measured' if sweep_measured else 'commanded, no odometry'}) "
            f"without seeing {state.target!r}: target lost. "
            f"检测模型对同一物体的类别并不稳定，「没找到」多半是名字对不上 —— "
            f"用 list_visible_objects 看一眼现在认出了什么，再和用户确认")
        return Decision(None, FAILED, state.failed_reason)
    if state.searching_for_s >= config.search_timeout_s:
        state.failed_reason = (
            f"searched {state.searching_for_s:.0f}s without finding "
            f"{state.target!r}。用 list_visible_objects 看一眼现在认出了什么")
        return Decision(None, FAILED, state.failed_reason)

    return Decision(_twist(0.0, 0.0, wz), SEARCHING,
                    "首次搜索：原地转向寻找目标" if initial else "target lost; turning towards the side it was last seen")


def _stuck(odom, state: State, commanded_vx: float, dt: float,
           config: Config) -> str:
    """Commanded to move and measurably not moving — we have hit something.

    Returns a reason, or "" if not stuck (or if it cannot be judged).

    **Unwired odometry, and an axis the robot does not measure, both return ""
    rather than "stuck".** They arrive here as `None`, and the whole reason
    `motus.odom/1` forbids reporting `0.0` for an unmeasured axis is this
    function: a robot that cannot answer "am I moving" would otherwise be
    declared stuck on its first step, every time.

    This matters most exactly where the rest of the policy is weakest —
    monocular depth against a flat wall is unreliable, so "the wall is still
    1.5 m away" can persist while the robot leans into it.
    """
    if commanded_vx <= 0.05:
        state.moving_for_s = 0.0
        return ""
    if odom is None:
        return ""
    measured = odom.get("vx")
    if measured is None:
        return ""

    if abs(measured) >= config.stuck_speed_ratio * commanded_vx:
        state.moving_for_s = 0.0
        return ""

    state.moving_for_s += dt
    if state.moving_for_s >= config.stuck_window_s:
        return (f"commanded {commanded_vx:.2f} m/s for {state.moving_for_s:.1f}s but "
                f"measured {measured:.2f} m/s: blocked, stopping")
    return ""

# ── The stable object list ───────────────────────────────────────────────────
#
# Single-frame detections flicker. A chair that is really there may appear in
# seven of ten consecutive frames, and one frame will conjure a 0.4-confidence
# "backpack" out of nothing. Hand a single frame to an LLM to choose a target
# from and it will eventually choose something that does not exist in the next
# one — after which the card goes straight into its search behaviour, which
# looks like a robot turning towards a direction nothing was ever in.
#
# So what is exposed is the **intersection over the last N frames**: only what
# keeps appearing counts.

# Target identity. Colour belongs in the key as well as the name, or two chairs
# collapse into one entry and `navigate_to("chair")` reaches whichever of them
# happens to win — which is not a choice the caller made. The colour comes from
# vop's triple, a directly comparable string under `publish_color: name`.
def hue_of(obj) -> str:
    """色相，从 vop 的两种颜色形态里取，取不到返回 ""。

    `publish_color` 有两档会带颜色，形态不同，而两档都是长期支持的：

        name（默认）  "dim muted azure"      —— 三元组字符串，色相是最后一个词
        full          {"dominant_hue": …, …} —— 完整的 12 数 + 4 标签

    早先这里只认第一种，对字典直接做 `str(...).split(" ")[-1]`，于是从字典的
    repr 尾巴上抠出了 `'green'}` 当色相。真机上表现为 list_visible_objects 给出
    的 key 是 `person#'green'}`，照它填进 navigate_to 又对不上（字符会被 shell
    或人手改掉一个），机器人转满一圈报「目标不在视野内」—— 而目标一直在画面正
    中，10/10 帧都看得见。
    """
    colour = obj.get("color")
    if isinstance(colour, dict):
        return str(colour.get("dominant_hue") or "").strip()
    text = str(colour or "").strip()
    return text.split(" ")[-1] if text else ""


def colour_text(obj) -> str:
    """一句能读的颜色，同样两种形态都认。"""
    colour = obj.get("color")
    if isinstance(colour, dict):
        return str(colour.get("color_name") or colour.get("dominant_hue") or "")
    return str(colour or "")


def object_key(obj) -> str:
    name = str(obj.get("name") or "?")
    # Hue only: brightness swings frame to frame with the lighting, and putting
    # it in the identity makes one chair flicker between two entries, neither of
    # which reaches the stability threshold.
    hue = hue_of(obj)
    return f"{name}#{hue}" if hue and hue != "neutral" else name


def describe(obj, distance_m=None) -> str:
    """一句人（和 LLM）能读、也能原样回填给 navigate_to 的描述。"""
    parts = [str(obj.get("name") or "?")]
    colour = colour_text(obj)
    if colour:
        parts.append(colour)
    bearing = _bearing(obj)
    if abs(bearing) <= 0.15:
        where = "ahead"
    else:
        side = "left" if bearing < 0 else "right"
        where = f"far {side}" if abs(bearing) > 0.6 else side
    parts.append(where)
    if distance_m is not None:
        parts.append(f"{distance_m:.1f}m")
    return " · ".join(parts)


def stable_objects(frames, *, min_frames: int = 6, config: Config = None) -> list:
    """在最近这些帧里反复出现的物体。

    `frames` 是最近 N 帧的 vop 载荷，最新的在最后。`min_frames` 是至少要出现在
    几帧里 —— 不要求全部出现过，因为遮挡和边缘抖动会让一个确实在那里的东西漏掉
    一两帧，而把阈值定成「全部」等于把列表清空。

    返回按「出现帧数、置信度」排序，所以最可靠的排在最前 —— LLM 通常取第一个。
    """
    config = config or Config()
    seen: dict = {}
    for index, frame in enumerate(frames):
        for obj in (frame or {}).get("objects") or []:
            if float(obj.get("confidence") or 0) < config.min_confidence:
                continue
            key = object_key(obj)
            entry = seen.setdefault(key, {"frames": set(), "last": obj,
                                          "confidence": 0.0})
            entry["frames"].add(index)
            # Keep the newest frame as the source of bearing: both the object
            # and the robot may be moving, and an older bearing points at where
            # the target no longer is.
            entry["last"] = obj
            entry["confidence"] = max(entry["confidence"],
                                      float(obj.get("confidence") or 0))

    out = []
    for key, entry in seen.items():
        count = len(entry["frames"])
        if count < min_frames:
            continue
        out.append({
            "key": key,
            "name": entry["last"].get("name"),
            "color": entry["last"].get("color"),
            "position": entry["last"].get("position"),
            "bearing": _bearing(entry["last"]),
            "confidence": round(entry["confidence"], 2),
            "seen_in_frames": count,
            "of_frames": len(frames),
            "object": entry["last"],
        })
    out.sort(key=lambda o: (-o["seen_in_frames"], -o["confidence"]))
    return out
