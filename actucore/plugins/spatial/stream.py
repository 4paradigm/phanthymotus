"""Unified real-time execution & multi-part ``control/eef`` streaming engine.

Guarantees:
- Discrete trajectories (``move``/``movej``/``execute``) and real-time
  ``control/eef`` multi-part ``tasks`` share one ``q_cmd`` state for
  continuous position handoff and immediate ``stop_motion``.
- ``control/eef`` supports arbitrary movable parts (arms, torso/lift, head
  ``look_at``, grippers ``aperture``, ``joint``) AND 100% backward-compatible
  legacy single-arm ``eef_pose`` / ``eef_velocity`` / ``eef_delta`` payloads.
  This input is used by upstream continuous ``control/eef`` producers (such as
  ``vla`` on robots without a driver-side ``servo_eef``, or external visual-servoing
  pipelines), streaming real-time task targets into this card's unified
  whole-body QP solver.
- Unit-separated following error guard (``following_error_rad`` for revolute
  joints, ``following_error_m`` for prismatic rails): re-anchors immediately on
  contact instead of winding up integrator error, emitting either
  ``blocked_by_contact`` or guarded-move success when ``stop_on_contact=True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import threading
import time

log = logging.getLogger(__name__)
from typing import Any, Callable

import numpy as np

from ..motion_core.frames import FrameRegistry
from ..motion_core.kinematics import KinematicTree, axis_angle_to_matrix
from .planner import PlannedTrajectory
from ..motion_core.qp_solver import TaskTarget, WholeBodyQPSolver
from .schema import DEFAULT_FOLLOWING_ERROR_M, DEFAULT_FOLLOWING_ERROR_RAD, MAX_SPEED_SCALE

DEFAULT_STREAM_WATCHDOG_MS = 350.0


@dataclass
class ActiveActionEvent:
    action_id: str
    status: str  # completed | stopped | blocked_by_contact | error
    payload: dict[str, Any] = field(default_factory=dict)


def static_following_error_limit(e_cap: float, *, is_prismatic: bool = False) -> float:
    """Effective quasi-static (qd=0) following-error trip threshold for a given dynamic cap."""
    cap = float(e_cap)
    return min(cap, max(0.015 if is_prismatic else 0.14, 0.55 * cap))


class MotionEngine:
    """Thread-safe 50 Hz motion execution & multi-part streaming engine."""

    def __init__(
        self,
        tree: KinematicTree,
        solver: WholeBodyQPSolver,
        frames: FrameRegistry,
        *,
        control_hz: float = 50.0,
        following_error_rad: float = DEFAULT_FOLLOWING_ERROR_RAD,
        following_error_m: float = DEFAULT_FOLLOWING_ERROR_M,
        stream_watchdog_ms: float = DEFAULT_STREAM_WATCHDOG_MS,
        max_obs_age_ms: float = 500.0,
        on_event: Callable[[ActiveActionEvent], None] | None = None,
    ):
        self.tree = tree
        self.solver = solver
        self.frames = frames
        self.control_hz = max(10.0, float(control_hz))
        self.following_error_rad = max(0.01, float(following_error_rad))
        self.following_error_m = max(0.002, float(following_error_m))
        self.stream_watchdog_ms = max(50.0, float(stream_watchdog_ms))
        self.max_obs_age_ms = max(50.0, float(max_obs_age_ms))
        self._on_event = on_event

        self._lock = threading.Lock()
        self._q_cmd: np.ndarray | None = None
        # Asymmetric leaky peak speed envelope (rad/s or m/s): fast attack on acceleration,
        # exponential decay (tau=0.45 s) on deceleration so servo settling lag never false-trips.
        self._qd_env: np.ndarray = np.zeros(tree.dof, dtype=float)
        self._mode: str = "idle"  # idle | trajectory | stream | stopping

        # Discrete trajectory cursor
        self._active_action_id: str | None = None
        self._traj: PlannedTrajectory | None = None
        self._traj_active_indices: frozenset[int] = frozenset()
        self._seg_idx: int = 0
        self._pt_idx: int = 0
        self._loop_count: int = 0
        self._reverse: bool = False

        # Streaming state (control/eef multi-part tasks)
        self._stream_tasks: list[TaskTarget] = []
        self._stream_obs_stamp_ms: int = 0
        self._stream_rx_mono: float = 0.0
        self._stopped_latch: bool = False
        self._stopped_parts: set[str] = set()
        self._stream_hold_logged: bool = False

        # Default part for legacy single-arm control/eef payloads
        pose_parts = [p.name for p in tree.parts.values() if p.task_kind == "pose" and p.cost_tier == 0]
        self._default_part: str = pose_parts[0] if pose_parts else (next(iter(tree.parts), ""))

    def clear_stop_latch(self) -> None:
        with self._lock:
            self._stopped_latch = False
            self._stopped_parts.clear()

    def motion_status(self) -> dict[str, Any]:
        """Thread-safe snapshot of current motion execution state (morphology-agnostic)."""
        with self._lock:
            mode = self._mode
            action_id = self._active_action_id
            active_parts: list[str] = []
            if mode == "trajectory" and self._traj is not None:
                is_looping = self._traj.repeat < 0
                if is_looping:
                    mode = "looping"
                active_parts = [
                    pname
                    for pname, pspec in self.tree.parts.items()
                    if any(i in self._traj_active_indices for i in pspec.act_indices)
                ]
            elif mode == "stream":
                active_parts = sorted({t.part for t in self._stream_tasks if t.part})
            return {
                "mode": mode,
                "active_action_id": action_id,
                "active_parts": active_parts,
            }

    def start_trajectory(self, action_id: str | None, traj: PlannedTrajectory, q_meas: np.ndarray) -> None:
        with self._lock:
            prev_id = self._active_action_id
            # Always re-anchor to live measured pose so preempted trajectories never jump
            self._q_cmd = np.asarray(q_meas, dtype=float).copy()
            self._qd_env = np.zeros(self.tree.dof, dtype=float)
            self._stopped_latch = False
            self._stopped_parts.clear()
            self._active_action_id = action_id
            self._traj = traj
            # Scope contact guard strictly to joints actually driven by this trajectory
            # (union of commanded parts' act_indices) so unrelated cards moving other joints
            # (e.g. an independent head_servo) cannot falsely trip blocked_by_contact.
            active_idx: set[int] = set()
            q0 = self._q_cmd
            for seg in traj.segments:
                if seg.waypoints.size == 0:
                    continue
                diffs = np.max(np.abs(seg.waypoints - q0[None, :]), axis=0)
                for i in range(self.tree.dof):
                    if float(diffs[i]) > 1e-6:
                        active_idx.add(i)
            # Expand moved joints to their owning parts' act_indices so a part held near a waypoint
            # within a multi-segment plan remains guarded across all its joints.
            expanded_idx: set[int] = set(active_idx)
            for pspec in self.tree.parts.values():
                if any(i in active_idx for i in pspec.act_indices):
                    expanded_idx.update(pspec.act_indices)
            self._traj_active_indices = frozenset(expanded_idx)
            self._seg_idx = 0
            self._pt_idx = 0
            self._loop_count = 0
            self._reverse = False
            self._mode = "trajectory"
        if prev_id and prev_id != action_id:
            self._emit(ActiveActionEvent(prev_id, "stopped", {"reason": "preempted"}))

    def stop_motion(self, part: str = "all", *, system_interrupt: bool = False) -> dict[str, Any]:
        target_part = str(part or "all").strip()
        prev_id = None
        with self._lock:
            if target_part != "all" and self._mode == "trajectory":
                return {
                    "ok": False,
                    "stopped": False,
                    "error_code": "partial_trajectory_stop_unsupported",
                    "error": (
                        f"cannot stop single part {target_part!r} while a discrete trajectory is active; "
                        "use part='all' to halt the trajectory (per-part stop is supported for control/eef streams)"
                    ),
                    "part": target_part,
                    "global_estop": False,
                }
            if target_part != "all":
                remaining = [t for t in self._stream_tasks if t.part != target_part]
                self._stream_tasks = remaining
                self._stopped_parts.add(target_part)
                if self._mode == "stream" and not remaining:
                    self._mode = "idle"
                return {
                    "ok": True,
                    "stopped": True,
                    "part": target_part,
                    "scope": target_part,
                    "remaining_stream_parts": [t.part for t in remaining],
                    "global_estop": False,
                }
            prev_id = self._active_action_id
            self._active_action_id = None
            self._traj = None
            self._stream_tasks = []
            self._qd_env = np.zeros(self.tree.dof, dtype=float)
            self._mode = "idle"
            self._stopped_latch = True
        if prev_id:
            self._emit(ActiveActionEvent(prev_id, "stopped", {"reason": "interrupt" if system_interrupt else "stop_motion", "scope": "all", "requested_part": target_part}))
        return {"ok": True, "stopped": True, "part": "all", "scope": "all", "global_estop": False, "interrupt_latched": system_interrupt}

    # ── Multi-part control/eef ingestion ─────────────────────────────────────

    def ingest_eef_message(
        self,
        msg: dict[str, Any],
        q_meas: np.ndarray,
        q_obs: dict[str, float] | None = None,
        now_mono: float | None = None,
    ) -> tuple[bool, str]:
        """Parse and accept one ``control/eef`` message (multi-part or legacy single-arm)."""
        if not isinstance(msg, dict):
            return False, "control/eef payload must be a JSON object"
        with self._lock:
            if self._stopped_latch:
                return False, "motion is latched stopped; call start or a new discrete action to clear"
            stopped_parts = set(self._stopped_parts)
        if not np.all(np.isfinite(q_meas)):
            return False, "non-finite measured joint state"

        obs_stamp = msg.get("obs_stamp_ms")
        if obs_stamp is None or isinstance(obs_stamp, bool):
            return False, "missing mandatory obs_stamp_ms"
        try:
            obs_f = float(obs_stamp)
            if not np.isfinite(obs_f) or obs_f <= 0:
                return False, "invalid obs_stamp_ms"
            obs_ms = int(obs_f)
        except (TypeError, ValueError):
            return False, "invalid obs_stamp_ms"

        frame = str(msg.get("frame") or "base").strip()

        fk = self.tree.forward_kinematics(q_meas, q_obs)
        raw_tasks: dict[str, dict[str, Any]] = {}
        if isinstance(msg.get("tasks"), dict):
            raw_tasks = msg["tasks"]
        else:
            pname = str(msg.get("part") or self._default_part)
            if not pname:
                return False, "no controllable part available"
            raw_tasks = {pname: msg}

        def _vec3(raw, label: str) -> np.ndarray:
            if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                raise ValueError(f"{label} must be a 3-element numeric list")
            if any(isinstance(v, bool) for v in raw):
                raise ValueError(f"{label} elements must be numbers, not bool")
            arr = np.asarray([float(v) for v in raw], dtype=float)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{label} contains non-finite value")
            return arr

        parsed: list[TaskTarget] = []
        for pname, spec in raw_tasks.items():
            if pname in stopped_parts:
                continue
            if pname not in self.tree.parts:
                return False, f"unknown part {pname!r} in control/eef"
            if not isinstance(spec, dict):
                return False, f"task for {pname!r} must be an object"
            pspec = self.tree.parts[pname]
            mode_raw = str(spec.get("mode") or msg.get("mode") or pspec.task_kind).strip().lower()
            if mode_raw in ("eef_pose", "move"):
                mode_raw = pspec.task_kind
            elif mode_raw == "movej":
                mode_raw = "joint"
            elif mode_raw == "eef_velocity":
                mode_raw = "velocity"
            elif mode_raw == "eef_delta":
                mode_raw = "delta"

            try:
                if mode_raw == "pose":
                    p0, R0 = self.tree.part_pose(pname, fk)
                    pos_in = spec.get("position")
                    quat_in = spec.get("quat_xyzw")
                    if pos_in is None and isinstance(spec.get("pose"), (list, tuple)):
                        pose_v = list(spec["pose"])
                        pos_in = pose_v[:3]
                        quat_in = pose_v[3:7] if len(pose_v) >= 7 else None
                    elif pos_in is None and isinstance(spec.get("values"), (list, tuple)) and len(spec["values"]) >= 3:
                        # Support standard motus.control/1 eef_pose values=[x,y,z,qx,qy,qz,qw]
                        val_v = list(spec["values"])
                        pos_in = val_v[:3]
                        quat_in = val_v[3:7] if len(val_v) >= 7 else None
                    if pos_in is None and quat_in is None:
                        return False, f"pose task for {pname!r} requires position, pose, or values"
                    p_des, p_mask, R_des = self.frames.transform_pose_to_base(
                        frame, pos_in, quat_in, current_pos=p0, current_R=R0
                    )
                    if not np.all(np.isfinite(p_des)) or (R_des is not None and not np.all(np.isfinite(R_des))):
                        return False, f"non-finite pose for {pname!r}"
                    parsed.append(TaskTarget(part=pname, mode="pose", position=p_des, pos_mask=p_mask, rotation=R_des))

                elif mode_raw == "delta":
                    p0, R0 = self.tree.part_pose(pname, fk)
                    dp = _vec3(spec.get("delta_position") if spec.get("delta_position") is not None else spec.get("position", [0, 0, 0]), "delta_position")
                    p_des = p0 + self.frames.transform_vector_to_base(frame, dp)
                    dr = spec.get("delta_rot_rad")
                    R_des = None
                    if dr is not None:
                        dr_v = self.frames.transform_vector_to_base(frame, _vec3(dr, "delta_rot_rad"))
                        ang = float(np.linalg.norm(dr_v))
                        if ang > 1e-9:
                            R_des = axis_angle_to_matrix(dr_v / ang, ang) @ R0
                        else:
                            R_des = R0.copy()
                    parsed.append(TaskTarget(part=pname, mode="delta", position=p_des, pos_mask=np.ones(3, dtype=bool), rotation=R_des))

                elif mode_raw == "velocity":
                    lin = spec.get("linear_mps") if spec.get("linear_mps") is not None else spec.get("linear")
                    ang = spec.get("angular_radps") if spec.get("angular_radps") is not None else spec.get("angular")
                    lin_b = self.frames.transform_vector_to_base(frame, _vec3(lin, "linear_mps")) if lin is not None else None
                    ang_b = self.frames.transform_vector_to_base(frame, _vec3(ang, "angular_radps")) if ang is not None else None
                    if lin_b is None and ang_b is None:
                        return False, f"velocity task for {pname!r} requires linear_mps or angular_radps"
                    parsed.append(TaskTarget(part=pname, mode="velocity", linear_vel=lin_b, angular_vel=ang_b))

                elif mode_raw == "look_at":
                    t_m = spec.get("position") if spec.get("position") is not None else spec.get("target_m")
                    if t_m is None:
                        return False, f"look_at task for {pname!r} requires position (or target_m)"
                    _vec3(t_m, "position")
                    p0, R0 = self.tree.part_pose(pname, fk)
                    p_des, _, _ = self.frames.transform_pose_to_base(frame, t_m, None, current_pos=p0, current_R=R0)
                    parsed.append(TaskTarget(part=pname, mode="look_at", position=p_des))

                elif mode_raw == "aperture":
                    if "value" not in spec or isinstance(spec["value"], bool):
                        return False, f"aperture task for {pname!r} requires numeric value"
                    av = float(spec["value"])
                    if not np.isfinite(av):
                        return False, f"aperture value for {pname!r} must be finite"
                    parsed.append(TaskTarget(part=pname, mode="aperture", aperture_value=av))

                elif mode_raw == "joint":
                    vals = spec.get("target") if spec.get("target") is not None else spec.get("values")
                    arr_list: list[float] = []
                    mask_list: list[bool] = []
                    if isinstance(vals, dict):
                        if not vals:
                            return False, f"joint task for {pname!r} requires non-empty target dict or values list"
                        part_jnames = list(pspec.joint_names)
                        unknown_j = [k for k in vals if k not in part_jnames]
                        if unknown_j:
                            return False, f"unknown joint(s) {unknown_j} for part {pname!r}"
                        for jn in part_jnames:
                            v = vals.get(jn)
                            if v is None:
                                arr_list.append(0.0)
                                mask_list.append(False)
                            else:
                                if isinstance(v, bool):
                                    return False, f"joint value for {jn!r} must be number, not bool"
                                fv = float(v)
                                if not np.isfinite(fv):
                                    return False, f"joint value for {jn!r} must be finite"
                                arr_list.append(fv)
                                mask_list.append(True)
                    elif isinstance(vals, (list, tuple)) and vals:
                        for v in vals:
                            if v is None:
                                arr_list.append(0.0)
                                mask_list.append(False)
                            else:
                                if isinstance(v, bool):
                                    return False, f"joint value for {pname!r} must be number, not bool"
                                fv = float(v)
                                if not np.isfinite(fv):
                                    return False, f"joint value for {pname!r} must be finite"
                                arr_list.append(fv)
                                mask_list.append(True)
                    else:
                        return False, f"joint task for {pname!r} requires non-empty target dict or values list"
                    parsed.append(TaskTarget(part=pname, mode="joint", joint_values=np.asarray(arr_list, dtype=float), joint_mask=np.asarray(mask_list, dtype=bool)))
                else:
                    return False, f"unsupported control/eef task mode {mode_raw!r}"
            except (TypeError, ValueError, KeyError) as exc:
                return False, str(exc)

        if not parsed:
            return False, "all requested parts are latched stopped; call start or a new discrete action to clear"

        with self._lock:
            prev_id = self._active_action_id
            self._active_action_id = None
            self._traj = None
            if self._q_cmd is None or self._mode != "stream":
                # Always re-anchor to measured pose on idle/trajectory -> stream transition
                self._q_cmd = np.asarray(q_meas, dtype=float).copy()
                self._qd_env = np.zeros(self.tree.dof, dtype=float)
            self._stream_tasks = parsed
            self._stream_obs_stamp_ms = obs_ms
            self._stream_rx_mono = now_mono if now_mono is not None else time.monotonic()
            self._mode = "stream"
        if prev_id:
            self._emit(ActiveActionEvent(prev_id, "stopped", {"reason": "preempted_by_stream"}))
        return True, "ok"

    # ── 50 Hz Tick ───────────────────────────────────────────────────────────

    def _active_guarded_indices_locked(self) -> frozenset[int]:
        """Return the set of joint indices actively commanded by the current mode."""
        if self._mode == "trajectory":
            return self._traj_active_indices
        if self._mode == "stream":
            idx: set[int] = set()
            for task in self._stream_tasks:
                pspec = self.tree.parts.get(task.part)
                if pspec is not None:
                    idx.update(pspec.act_indices)
            return frozenset(idx)
        return frozenset()

    def _joint_following_cap(self, idx: int) -> float:
        """Maximum per-joint following-error ceiling (prismatic m vs revolute rad)."""
        if self.tree.act_types[idx] == "prismatic":
            return self.following_error_m
        return self.following_error_rad

    def _update_speed_envelope(self, qd_now: np.ndarray, dt: float) -> None:
        """Update asymmetric leaky peak speed envelope (fast attack, tau=0.45 s decay)."""
        decay = math.exp(-max(1e-3, float(dt)) / 0.45)
        self._qd_env = np.maximum(self._qd_env * decay, np.abs(qd_now))

    def _joint_following_limit(self, idx: int, qd_cmd_i: float | None = None) -> float:
        """Velocity-envelope following-error limit capped by ``_joint_following_cap``.

        Physical basis (embodiment-agnostic):
        - ``e_static`` = ``static_following_error_limit(e_cap, is_prismatic)`` =
          ``min(e_cap, max(0.14 rad / 0.015 m, 0.55 * e_cap))`` gives a tight quasi-static
          contact guard at rest while clearing static gravity sag (~0.10–0.12 rad on head).
        - ``tau_lag`` = ``clamp((watchdog_ms + max_obs_age_ms) / 1000, 0.25, 0.50)`` s is
          derived directly from the driver's declared end-to-end control + observation
          latency budget.
        - ``qd_cmd_i`` is the asymmetric peak speed envelope ``self._qd_env[i]`` so
          deceleration settling lag never falsely triggers ``blocked_by_contact``.
        When ``qd_cmd_i`` is omitted, returns ``e_cap``.
        """
        e_cap = self._joint_following_cap(idx)
        if qd_cmd_i is None or not math.isfinite(float(qd_cmd_i)):
            return e_cap
        is_pris = self.tree.act_types[idx] == "prismatic"
        e_static = static_following_error_limit(e_cap, is_prismatic=is_pris)
        tau_lag = max(0.25, min(0.50, (self.stream_watchdog_ms + self.max_obs_age_ms) / 1000.0))
        return min(e_cap, e_static + tau_lag * abs(float(qd_cmd_i)))

    def _check_following_error(
        self,
        q_cmd: np.ndarray,
        q_meas: np.ndarray,
        active_indices: frozenset[int] | None = None,
        qd_cmd: np.ndarray | None = None,
    ) -> tuple[bool, int, float]:
        """Velocity-adaptive, joint-type-separated following error check, fail-closed on NaN/Inf.

        Scoped to ``active_indices`` (the union of actively commanded parts' ``act_indices``)
        so joints driven independently by another card never falsely abort this card's motion.
        """
        indices = range(self.tree.dof) if active_indices is None else active_indices
        for i in indices:
            if self.tree.act_locked[i]:
                continue
            # Dimensionless gripper aperture joints (normalized/ratio) contact objects by design;
            # never compare them against metre/radian following-error thresholds.
            if self.tree.act_units[i] in ("normalized", "ratio"):
                continue
            qc = float(q_cmd[i])
            qm = float(q_meas[i])
            if not (np.isfinite(qc) and np.isfinite(qm)):
                return True, i, float("inf")
            err = abs(qc - qm)
            qd_i = float(qd_cmd[i]) if (qd_cmd is not None and i < len(qd_cmd)) else None
            base_lim = self._joint_following_limit(i, qd_i)
            if err > base_lim:
                return True, i, err
        return False, -1, 0.0

    def step_tick(
        self,
        dt: float,
        q_meas: np.ndarray,
        q_obs: dict[str, float] | None = None,
        now_mono: float | None = None,
        joint_obs_stamp_ms: int | None = None,
    ) -> tuple[np.ndarray | None, int | None]:
        """Advance one control tick. Returns ``(q_cmd, obs_stamp_ms)`` or ``(None, None)`` when idle."""
        now = now_mono if now_mono is not None else time.monotonic()
        dt = max(1e-3, float(dt))
        event_to_emit: ActiveActionEvent | None = None
        out_q: np.ndarray | None = None
        out_obs_ms: int | None = None

        with self._lock:
            if self._mode == "idle":
                return None, None
            if self._q_cmd is None:
                self._q_cmd = np.asarray(q_meas, dtype=float).copy()

            # 1. Velocity-envelope following error guard (scoped strictly to actively commanded joints)
            active_indices = self._active_guarded_indices_locked()
            exceeded, bad_idx, bad_err = self._check_following_error(
                self._q_cmd, q_meas, active_indices=active_indices, qd_cmd=self._qd_env
            )
            if exceeded:
                bad_jname = self.tree.act_joint_names[bad_idx]
                bad_unit = self.tree.act_units[bad_idx]
                bad_lim = self._joint_following_limit(
                    bad_idx,
                    float(self._qd_env[bad_idx]) if bad_idx < len(self._qd_env) else None,
                )
                # In multi-part control/eef streaming mode, isolate contact trip to the lagging
                # part so non-lagging parts keep streaming unaffected.
                bad_part: str | None = None
                if self._mode == "stream" and self._stream_tasks:
                    for pname, pspec in self.tree.parts.items():
                        if bad_idx in pspec.act_indices:
                            bad_part = pname
                            break
                if bad_part is not None and any(t.part == bad_part for t in self._stream_tasks):
                    for idx_p in self.tree.parts[bad_part].act_indices:
                        self._q_cmd[idx_p] = float(q_meas[idx_p])
                    self._stream_tasks = [t for t in self._stream_tasks if t.part != bad_part]
                    self._stopped_parts.add(bad_part)
                    if not self._stream_tasks:
                        self._mode = "idle"
                    event_to_emit = ActiveActionEvent(
                        "",
                        "blocked_by_contact",
                        {
                            "ok": False,
                            "error_code": "blocked_by_contact",
                            "part": bad_part,
                            "reason": f"{bad_jname} lag {bad_err:.3f} {bad_unit} > {bad_lim:.3f} {bad_unit}",
                            "joint": bad_jname,
                            "unit": bad_unit,
                            "following_error": round(bad_err, 4),
                            "remaining_stream_parts": [t.part for t in self._stream_tasks],
                        },
                    )
                    out_q = self._q_cmd.copy()
                    out_obs_ms = joint_obs_stamp_ms
                else:
                    self._q_cmd = np.asarray(q_meas, dtype=float).copy()
                    seg_stop_on_contact = (
                        self._mode == "trajectory"
                        and self._traj is not None
                        and self._seg_idx < len(self._traj.segments)
                        and self._traj.segments[self._seg_idx].stop_on_contact
                    )
                    act_id = self._active_action_id
                    self._active_action_id = None
                    self._traj = None
                    self._stream_tasks = []
                    self._mode = "idle"
                    if act_id and seg_stop_on_contact:
                        event_to_emit = ActiveActionEvent(
                            act_id,
                            "completed",
                            {
                                "ok": True,
                                "contact_detected": True,
                                "joint": bad_jname,
                                "following_error": round(bad_err, 4),
                            },
                        )
                    else:
                        event_to_emit = ActiveActionEvent(
                            act_id or "",
                            "blocked_by_contact",
                            {
                                "ok": False,
                                "error_code": "blocked_by_contact",
                                "reason": f"{bad_jname} lag {bad_err:.3f} {bad_unit} > {bad_lim:.3f} {bad_unit}",
                                "joint": bad_jname,
                                "unit": bad_unit,
                                "following_error": round(bad_err, 4),
                            },
                        )
                    out_q = self._q_cmd.copy()
                    out_obs_ms = joint_obs_stamp_ms

            elif self._mode == "trajectory" and self._traj is not None:
                if joint_obs_stamp_ms is None:
                    # Wait until plugin supplies an observation stamp before emitting control frames
                    return None, None
                if not self._traj.segments:
                    act_id = self._active_action_id
                    self._active_action_id = None
                    self._traj = None
                    self._mode = "idle"
                    if act_id:
                        event_to_emit = ActiveActionEvent(act_id, "completed", {"ok": True})
                else:
                    seg = self._traj.segments[self._seg_idx]
                    n_pts = seg.waypoints.shape[0]
                    idx = (n_pts - 1 - self._pt_idx) if self._reverse else self._pt_idx
                    q_target = seg.waypoints[idx].copy()
                    # Slew strictly within declared act_max_vel scaled by the segment's requested speed
                    q_prev = self._q_cmd.copy()
                    dq = q_target - self._q_cmd
                    seg_speed = max(0.01, min(1.0, float(seg.speed))) if seg.speed is not None else 1.0
                    v_cap = self.tree.act_max_vel * seg_speed
                    dq_clamped = np.clip(dq, -v_cap * dt, v_cap * dt)
                    self._q_cmd = self._q_cmd + dq_clamped
                    # Clamp to declared joint limits so a joint starting slightly outside
                    # soft bounds recovers inward instead of being rejected by downstream ControlSink.
                    for i in range(self.tree.dof):
                        if self.tree.act_types[i] != "continuous":
                            self._q_cmd[i] = max(self.tree.act_lower[i], min(self.tree.act_upper[i], self._q_cmd[i]))
                    self._update_speed_envelope((self._q_cmd - q_prev) / dt, dt)
                    out_q = self._q_cmd.copy()
                    out_obs_ms = int(joint_obs_stamp_ms)

                    self._pt_idx += 1
                    if self._pt_idx >= n_pts:
                        self._pt_idx = 0
                        if not self._reverse:
                            self._seg_idx += 1
                            if self._seg_idx >= len(self._traj.segments):
                                if self._traj.ping_pong:
                                    self._reverse = True
                                    self._seg_idx = len(self._traj.segments) - 1
                                else:
                                    self._loop_count += 1
                                    if self._traj.repeat == -1 or self._loop_count < self._traj.repeat:
                                        self._seg_idx = max(0, min(len(self._traj.segments) - 1, int(self._traj.loop_start_seg)))
                                    else:
                                        act_id = self._active_action_id
                                        self._active_action_id = None
                                        self._traj = None
                                        self._mode = "idle"
                                        if act_id:
                                            event_to_emit = ActiveActionEvent(act_id, "completed", {"ok": True})
                        else:
                            loop_start = max(0, min(len(self._traj.segments) - 1, int(self._traj.loop_start_seg)))
                            self._seg_idx -= 1
                            if self._seg_idx < loop_start:
                                self._reverse = False
                                self._loop_count += 1
                                if self._traj.repeat == -1 or self._loop_count < self._traj.repeat:
                                    self._seg_idx = loop_start
                                else:
                                    act_id = self._active_action_id
                                    self._active_action_id = None
                                    self._traj = None
                                    self._mode = "idle"
                                    if act_id:
                                        event_to_emit = ActiveActionEvent(act_id, "completed", {"ok": True})

            elif self._mode == "stream":
                if joint_obs_stamp_ms is None:
                    return None, None
                if (now - self._stream_rx_mono) * 1000.0 > self.stream_watchdog_ms:
                    age_ms = round((now - self._stream_rx_mono) * 1000.0, 1)
                    log.warning(
                        "spatial control/eef stream watchdog timeout (%.1f ms > %.1f ms); transitioning to idle",
                        age_ms,
                        self.stream_watchdog_ms,
                    )
                    self._stream_tasks = []
                    self._stream_hold_logged = False
                    self._mode = "idle"
                    event_to_emit = ActiveActionEvent(
                        None,
                        "stopped",
                        {"reason": f"stream_watchdog_timeout ({age_ms} ms > {self.stream_watchdog_ms} ms)"},
                    )
                    out_q, out_obs_ms = None, None
                else:
                    res = self.solver.step(
                        self._q_cmd,
                        self._stream_tasks,
                        dt=dt,
                        q_obs=q_obs,
                        allow_shared_ancestors=False,
                        speed_scale=MAX_SPEED_SCALE,
                    )
                    q_cand = res.q_next.copy()
                    # Final safety check before emitting q_cand (fail-closed hold if QP infeasible or unsafe;
                    # scope collision evaluation to links moved by the commanded parts, matching planner.py,
                    # and allow strictly improving recovery if already inside collision margin)
                    stream_parts = [t.part for t in self._stream_tasks if t.part in self.tree.parts]
                    stream_active = self.tree.active_indices_for_parts(stream_parts, include_shared=False)
                    moved_links = frozenset(
                        link for i in stream_active for link in self.tree._subtree_links[i]
                    )
                    fk_cur = self.tree.forward_kinematics(self._q_cmd, q_obs)
                    _, clear_cur, _ = self.solver.collision.evaluate(fk_cur, moved_links=moved_links)
                    fk_next = self.tree.forward_kinematics(q_cand, q_obs)
                    is_safe, clear_next, _ = self.solver.collision.evaluate(fk_next, moved_links=moved_links)
                    if not is_safe and clear_cur < self.solver.collision.margin_m and clear_next > clear_cur + 1e-4:
                        is_safe = True
                    # Stamp with oldest contributing observation so a fresh task stream never masks stale q_meas
                    eff_obs_ms = min(int(joint_obs_stamp_ms), int(self._stream_obs_stamp_ms))
                    if not res.feasible or not is_safe or not np.all(np.isfinite(q_cand)):
                        if not self._stream_hold_logged:
                            reason = (
                                "non_finite_qp_output"
                                if not np.all(np.isfinite(q_cand))
                                else ("qp_infeasible" if not res.feasible else f"collision_margin ({clear_next:.4f} m)")
                            )
                            log.warning("spatial control/eef stream holding pose: %s", reason)
                            self._stream_hold_logged = True
                        self._update_speed_envelope(np.zeros(self.tree.dof, dtype=float), dt)
                        out_q = self._q_cmd.copy()
                        out_obs_ms = eff_obs_ms
                    else:
                        self._stream_hold_logged = False
                        self._update_speed_envelope((q_cand - self._q_cmd) / dt, dt)
                        self._q_cmd = q_cand
                        out_q = self._q_cmd.copy()
                        out_obs_ms = eff_obs_ms

        if event_to_emit is not None:
            self._emit(event_to_emit)
        return out_q, out_obs_ms

    def _emit(self, event: ActiveActionEvent) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                pass
