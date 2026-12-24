"""Unified real-time execution & multi-part ``control/eef`` streaming engine.

Guarantees:
- Discrete trajectories (``move``/``movej``/``execute``) and real-time
  ``control/eef`` multi-part ``tasks`` share one ``(q_cmd, qd_cmd)`` state for
  C1 velocity-continuous mode handoff and smooth ``stop_motion``.
- ``control/eef`` supports arbitrary movable parts (arms, torso/lift, head
  ``look_at``, grippers ``aperture``, ``joint``) AND 100% backward-compatible
  legacy single-arm ``eef_pose`` / ``eef_velocity`` / ``eef_delta`` payloads.
- Unit-separated following error guard (``following_error_rad`` for revolute
  joints, ``following_error_m`` for prismatic rails): re-anchors immediately on
  contact instead of winding up integrator error, emitting either
  ``blocked_by_contact`` or guarded-move success when ``stop_on_contact=True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable

import numpy as np

from .frames import FrameRegistry
from .kinematics import KinematicTree, quat_xyzw_to_matrix
from .planner import PlannedTrajectory, resolve_assist_scope
from .qp_solver import TaskTarget, WholeBodyQPSolver


@dataclass
class ActiveActionEvent:
    action_id: str
    status: str  # completed | stopped | blocked_by_contact | error
    payload: dict[str, Any] = field(default_factory=dict)


class MotionEngine:
    """Thread-safe 50 Hz motion execution & multi-part streaming engine."""

    def __init__(
        self,
        tree: KinematicTree,
        solver: WholeBodyQPSolver,
        frames: FrameRegistry,
        *,
        control_hz: float = 50.0,
        assist_scope_ceiling: str = "upper_body",
        following_error_rad: float = 0.35,
        following_error_m: float = 0.02,
        stream_watchdog_ms: float = 350.0,
        on_event: Callable[[ActiveActionEvent], None] | None = None,
    ):
        self.tree = tree
        self.solver = solver
        self.frames = frames
        self.control_hz = max(10.0, float(control_hz))
        self.assist_scope_ceiling = str(assist_scope_ceiling or "upper_body")
        self.following_error_rad = max(0.01, float(following_error_rad))
        self.following_error_m = max(0.002, float(following_error_m))
        self.stream_watchdog_ms = max(50.0, float(stream_watchdog_ms))
        self._on_event = on_event

        self._lock = threading.Lock()
        self._q_cmd: np.ndarray | None = None
        self._qd_cmd: np.ndarray = np.zeros(tree.dof, dtype=float)
        self._mode: str = "idle"  # idle | trajectory | stream | stopping

        # Discrete trajectory cursor
        self._active_action_id: str | None = None
        self._traj: PlannedTrajectory | None = None
        self._seg_idx: int = 0
        self._pt_idx: int = 0
        self._loop_count: int = 0
        self._reverse: bool = False

        # Streaming state (control/eef multi-part tasks)
        self._stream_tasks: list[TaskTarget] = []
        self._stream_scope: str = self.assist_scope_ceiling
        self._stream_obs_stamp_ms: int = 0
        self._stream_rx_mono: float = 0.0
        self._chassis_moving: bool = False

        # Default part for legacy single-arm control/eef payloads
        pose_parts = [p.name for p in tree.parts.values() if p.task_kind == "pose" and p.cost_tier == 0]
        self._default_part: str = pose_parts[0] if pose_parts else (next(iter(tree.parts), ""))

    def set_chassis_moving(self, moving: bool) -> None:
        """Safety interlock: while chassis is moving, lock shared torso/lift (local_only)."""
        with self._lock:
            self._chassis_moving = bool(moving)

    def configure(
        self,
        *,
        assist_scope_ceiling: str | None = None,
        following_error_rad: float | None = None,
        following_error_m: float | None = None,
    ) -> None:
        with self._lock:
            if assist_scope_ceiling is not None:
                self.assist_scope_ceiling = str(assist_scope_ceiling)
            if following_error_rad is not None:
                self.following_error_rad = max(0.01, float(following_error_rad))
            if following_error_m is not None:
                self.following_error_m = max(0.002, float(following_error_m))

    def start_trajectory(self, action_id: str, traj: PlannedTrajectory, q_meas: np.ndarray) -> None:
        with self._lock:
            prev_id = self._active_action_id
            if self._q_cmd is None:
                self._q_cmd = np.asarray(q_meas, dtype=float).copy()
            self._active_action_id = action_id
            self._traj = traj
            self._seg_idx = 0
            self._pt_idx = 0
            self._loop_count = 0
            self._reverse = False
            self._mode = "trajectory"
        if prev_id and prev_id != action_id:
            self._emit(ActiveActionEvent(prev_id, "stopped", {"reason": "preempted"}))

    def stop_motion(self, part: str = "all") -> dict[str, Any]:
        target_part = str(part or "all").strip()
        prev_id = None
        with self._lock:
            if target_part != "all" and self._mode == "stream" and self._stream_tasks:
                remaining = [t for t in self._stream_tasks if t.part != target_part]
                self._stream_tasks = remaining
                if target_part in self.tree.parts:
                    for idx in self.tree.parts[target_part].act_indices:
                        self._qd_cmd[idx] = 0.0
                if not remaining:
                    self._mode = "idle"
                    self._qd_cmd = np.zeros(self.tree.dof, dtype=float)
                return {
                    "ok": True,
                    "stopped": True,
                    "part": target_part,
                    "remaining_stream_parts": [t.part for t in remaining],
                    "global_estop": False,
                }
            prev_id = self._active_action_id
            self._active_action_id = None
            self._traj = None
            self._stream_tasks = []
            self._mode = "idle"
            self._qd_cmd = np.zeros(self.tree.dof, dtype=float)
        if prev_id:
            self._emit(ActiveActionEvent(prev_id, "stopped", {"reason": "stop_motion", "part": target_part}))
        return {"ok": True, "stopped": True, "part": target_part, "global_estop": False}

    # ── Multi-part control/eef ingestion ─────────────────────────────────────

    def ingest_eef_message(
        self,
        msg: dict[str, Any],
        q_meas: np.ndarray,
        q_obs: dict[str, float] | None = None,
        now_mono: float | None = None,
    ) -> tuple[bool, str]:
        """Parse and accept one ``control/eef`` message (multi-part or legacy single-arm)."""
        obs_stamp = msg.get("obs_stamp_ms")
        if obs_stamp is None or isinstance(obs_stamp, bool):
            return False, "missing mandatory obs_stamp_ms"
        try:
            obs_ms = int(obs_stamp)
        except (TypeError, ValueError):
            return False, "invalid obs_stamp_ms"

        frame = str(msg.get("frame") or "base").strip()
        try:
            scope = resolve_assist_scope(msg.get("assist_scope"), self.assist_scope_ceiling)
        except ValueError as exc:
            return False, str(exc)

        fk = self.tree.forward_kinematics(q_meas, q_obs)
        raw_tasks: dict[str, dict[str, Any]] = {}
        if isinstance(msg.get("tasks"), dict):
            raw_tasks = msg["tasks"]
        elif isinstance(msg.get("targets"), dict):
            raw_tasks = msg["targets"]
        else:
            # Backward-compatible legacy single-arm control/eef format
            pname = str(msg.get("part") or self._default_part)
            if not pname:
                return False, "no controllable part available"
            raw_tasks = {pname: msg}

        parsed: list[TaskTarget] = []
        for pname, spec in raw_tasks.items():
            if pname not in self.tree.parts:
                return False, f"unknown part {pname!r} in control/eef"
            if not isinstance(spec, dict):
                return False, f"task for {pname!r} must be an object"
            mode_raw = str(spec.get("mode") or msg.get("mode") or "pose").strip().lower()
            if mode_raw == "eef_pose":
                mode_raw = "pose"
            elif mode_raw == "eef_velocity":
                mode_raw = "velocity"
            elif mode_raw == "eef_delta":
                mode_raw = "delta"

            if mode_raw == "pose":
                p0, R0 = self.tree.part_pose(pname, fk)
                pos_in = spec.get("position")
                quat_in = spec.get("quat_xyzw")
                if pos_in is None and isinstance(spec.get("pose"), (list, tuple)):
                    pose_v = list(spec["pose"])
                    pos_in = pose_v[:3]
                    quat_in = pose_v[3:7] if len(pose_v) >= 7 else None
                try:
                    p_des, p_mask, R_des = self.frames.transform_pose_to_base(
                        frame, pos_in, quat_in, current_pos=p0, current_R=R0
                    )
                except Exception as exc:
                    return False, str(exc)
                parsed.append(TaskTarget(part=pname, mode="pose", position=p_des, pos_mask=p_mask, rotation=R_des))

            elif mode_raw == "delta":
                p0, R0 = self.tree.part_pose(pname, fk)
                dp = np.asarray(spec.get("delta_position") or spec.get("position") or [0, 0, 0], dtype=float).reshape(3)
                p_des = p0 + self.frames.transform_vector_to_base(frame, dp)
                dr = spec.get("delta_rot_rad")
                R_des = None
                if dr is not None:
                    dr_v = self.frames.transform_vector_to_base(frame, dr)
                    ang = float(np.linalg.norm(dr_v))
                    if ang > 1e-9:
                        from .kinematics import axis_angle_to_matrix
                        R_des = axis_angle_to_matrix(dr_v / ang, ang) @ R0
                    else:
                        R_des = R0.copy()
                parsed.append(TaskTarget(part=pname, mode="delta", position=p_des, pos_mask=np.ones(3, dtype=bool), rotation=R_des))

            elif mode_raw == "velocity":
                lin = spec.get("linear_mps") or spec.get("linear")
                ang = spec.get("angular_radps") or spec.get("angular")
                lin_b = self.frames.transform_vector_to_base(frame, lin) if lin is not None else None
                ang_b = self.frames.transform_vector_to_base(frame, ang) if ang is not None else None
                parsed.append(TaskTarget(part=pname, mode="velocity", linear_vel=lin_b, angular_vel=ang_b))

            elif mode_raw == "look_at":
                t_m = spec.get("target_m") or spec.get("position")
                if t_m is None:
                    return False, f"look_at task for {pname!r} requires target_m"
                p0, R0 = self.tree.part_pose(pname, fk)
                p_des, _, _ = self.frames.transform_pose_to_base(frame, t_m, None, current_pos=p0, current_R=R0)
                parsed.append(TaskTarget(part=pname, mode="look_at", position=p_des))

            elif mode_raw == "aperture":
                if "value" not in spec:
                    return False, f"aperture task for {pname!r} requires value"
                parsed.append(TaskTarget(part=pname, mode="aperture", aperture_value=float(spec["value"])))

            elif mode_raw == "joint":
                vals = spec.get("values") or spec.get("target")
                if vals is None:
                    return False, f"joint task for {pname!r} requires values"
                arr = np.asarray([0.0 if v is None else float(v) for v in vals], dtype=float)
                mask = np.asarray([v is not None for v in vals], dtype=bool)
                parsed.append(TaskTarget(part=pname, mode="joint", joint_values=arr, joint_mask=mask))
            else:
                return False, f"unsupported control/eef task mode {mode_raw!r}"

        with self._lock:
            prev_id = self._active_action_id
            self._active_action_id = None
            self._traj = None
            if self._q_cmd is None:
                self._q_cmd = np.asarray(q_meas, dtype=float).copy()
            self._stream_tasks = parsed
            self._stream_scope = scope
            self._stream_obs_stamp_ms = obs_ms
            self._stream_rx_mono = now_mono if now_mono is not None else time.monotonic()
            self._mode = "stream"
        if prev_id:
            self._emit(ActiveActionEvent(prev_id, "stopped", {"reason": "preempted_by_stream"}))
        return True, "ok"

    # ── 50 Hz Tick ───────────────────────────────────────────────────────────

    def _check_following_error(self, q_cmd: np.ndarray, q_meas: np.ndarray) -> tuple[bool, int, float]:
        """Unit-separated, velocity-aware following error check (rad vs m).

        Derives per-joint guard from configured floor/estimate and declared
        `act_max_vel` so heavy/fast joints tolerate nominal WBC tracking lag
        without false stops while slow/prismatic joints remain tight.
        """
        for i in range(self.tree.dof):
            if self.tree.act_locked[i]:
                continue
            err = abs(float(q_cmd[i] - q_meas[i]))
            base_lim = self.following_error_m if self.tree.act_units[i] == "m" else self.following_error_rad
            # Velocity-scaled allowance (nominal ~0.12s lag at current commanded speed, capped at 1.5x base_lim)
            dyn_lim = max(base_lim, min(1.5 * base_lim, abs(float(self._qd_cmd[i])) * 0.25 + 0.5 * base_lim))
            if err > dyn_lim:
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

            # 1. Unit-separated following error guard
            exceeded, bad_idx, bad_err = self._check_following_error(self._q_cmd, q_meas)
            if exceeded:
                self._q_cmd = np.asarray(q_meas, dtype=float).copy()
                self._qd_cmd = np.zeros(self.tree.dof, dtype=float)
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
                if act_id:
                    if seg_stop_on_contact:
                        event_to_emit = ActiveActionEvent(
                            act_id,
                            "completed",
                            {
                                "ok": True,
                                "contact_detected": True,
                                "joint": self.tree.act_joint_names[bad_idx],
                                "following_error": round(bad_err, 4),
                            },
                        )
                    else:
                        event_to_emit = ActiveActionEvent(
                            act_id,
                            "blocked_by_contact",
                            {
                                "ok": False,
                                "error_code": "blocked_by_contact",
                                "joint": self.tree.act_joint_names[bad_idx],
                                "unit": self.tree.act_units[bad_idx],
                                "following_error": round(bad_err, 4),
                            },
                        )
                out_q = self._q_cmd.copy()
                out_obs_ms = joint_obs_stamp_ms

            elif self._mode == "trajectory" and self._traj is not None:
                if joint_obs_stamp_ms is None:
                    # Never fabricate obs_stamp_ms=now when joint capture time is missing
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
                    # C1 velocity-continuous slew toward waypoint
                    dq = q_target - self._q_cmd
                    v_cap = self.tree.act_max_vel * 1.25
                    dq_clamped = np.clip(dq, -v_cap * dt, v_cap * dt)
                    self._qd_cmd = dq_clamped / dt
                    self._q_cmd = self._q_cmd + dq_clamped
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
                                        self._seg_idx = 0
                                    else:
                                        act_id = self._active_action_id
                                        self._active_action_id = None
                                        self._traj = None
                                        self._mode = "idle"
                                        if act_id:
                                            event_to_emit = ActiveActionEvent(act_id, "completed", {"ok": True})
                        else:
                            self._seg_idx -= 1
                            if self._seg_idx < 0:
                                self._reverse = False
                                self._loop_count += 1
                                if self._traj.repeat == -1 or self._loop_count < self._traj.repeat:
                                    self._seg_idx = 0
                                else:
                                    act_id = self._active_action_id
                                    self._active_action_id = None
                                    self._traj = None
                                    self._mode = "idle"
                                    if act_id:
                                        event_to_emit = ActiveActionEvent(act_id, "completed", {"ok": True})

            elif self._mode == "stream":
                if (now - self._stream_rx_mono) * 1000.0 > self.stream_watchdog_ms:
                    self._stream_tasks = []
                    self._qd_cmd = np.zeros(self.tree.dof, dtype=float)
                    self._mode = "idle"
                    return None, None
                eff_scope = "local_only" if self._chassis_moving else self._stream_scope
                res = self.solver.step(
                    self._q_cmd,
                    self._stream_tasks,
                    dt=dt,
                    q_obs=q_obs,
                    assist_scope=eff_scope,
                )
                self._qd_cmd = res.qd
                self._q_cmd = res.q_next
                out_q = self._q_cmd.copy()
                out_obs_ms = self._stream_obs_stamp_ms

        if event_to_emit is not None:
            self._emit(event_to_emit)
        return out_q, out_obs_ms

    def _emit(self, event: ActiveActionEvent) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                pass
