"""Full-mode trajectory planner with S-curve time sync & actionable diagnostics.

Supports:
- ``move``: ``auto`` / ``joint`` (MoveJ) / ``linear`` (MoveL) / ``avoid`` (Bi-RRT + shortcut)
- ``movej``: ``absolute`` / ``relative`` pure joint targets (dict or array with ``null`` hold)
- ``arc``: planar circular arc + optional ``pitch_m`` 3D helix
- ``spline``: C2 multi-waypoint Catmull-Rom cubic spline (MoveP)
- ``execute``: serial + ``[a, b]`` / ``{"parallel": [...], "lock_relative_pose": true}``
  + ``blend_radius_m`` + ``stop_on_contact`` + ``wait`` + ``repeat`` / ``ping_pong``
- Structured actionable diagnostics (``out_of_reach`` with ``reached_position_m``,
  ``shortfall_m``, ``shortfall_vec_m``, and ``blocking_collision``;
  ``parent_part_adjustment_required`` with ``suggested_parent_adjustment``;
  ``self_collision`` with ``pair`` and ``clearance_m``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any, Iterable

import numpy as np

from ..motion_core.collision import CollisionChecker
from ..motion_core.frames import FrameRegistry
from ..motion_core.kinematics import (
    KinematicTree,
    axis_angle_to_matrix,
    rotation_error_vec,
)
from ..motion_core.qp_solver import TaskTarget, WholeBodyQPSolver
from .schema import DEFAULT_SPEED_SCALE, MAX_SPEED_SCALE


def _min_jerk(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _slerp(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    alpha = max(0.0, min(1.0, float(alpha)))
    err = rotation_error_vec(R0, R1)
    ang = float(np.linalg.norm(err))
    if ang < 1e-9:
        return R1.copy()
    return axis_angle_to_matrix(err / ang, ang * alpha) @ R0


@dataclass
class TrajectorySegment:
    waypoints: np.ndarray  # (M, dof) sampled at control_hz
    stop_on_contact: bool = False
    label: str = ""
    speed: float | None = None


@dataclass
class PlannedTrajectory:
    segments: list[TrajectorySegment] = field(default_factory=list)
    duration_s: float = 0.0
    min_clearance_m: float = float("inf")
    recruited_shared_ancestor: bool = False
    repeat: int = 1
    ping_pong: bool = False
    loop_start_seg: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class PlanError(RuntimeError):
    """Structured fail-closed planning error with actionable diagnostics."""

    def __init__(self, error_code: str, message: str, **details):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        return {"ok": False, "error_code": self.error_code, "error": self.message, **self.details}


def _opt_float(val: Any, default: float | None, name: str) -> float:
    if val is None:
        if default is None:
            raise PlanError("invalid_argument", f"{name} is required and cannot be null")
        return float(default)
    if isinstance(val, bool):
        raise PlanError("invalid_argument", f"{name} must be a number, not bool")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise PlanError("invalid_argument", f"{name} must be a finite number (got {val!r})") from exc
    if not math.isfinite(out):
        raise PlanError("invalid_argument", f"{name} must be finite (got {val!r})")
    return out


class TrajectoryPlanner:
    """Whole-body trajectory planner backed by WholeBodyQPSolver + CollisionChecker."""

    def __init__(
        self,
        tree: KinematicTree,
        solver: WholeBodyQPSolver,
        frames: FrameRegistry,
        collision: CollisionChecker | None = None,
        *,
        control_hz: float = 50.0,
        max_torso_tilt_rad: float = math.radians(20.0),
    ):
        self.tree = tree
        self.solver = solver
        self.frames = frames
        self.collision = collision
        self.control_hz = max(10.0, float(control_hz))
        # Floor clamp at 5 deg (estimated sanity bound so an accidental near-zero deploy
        # value cannot make the standing robot fail its own start-pose upright check).
        self.max_torso_tilt_rad = max(math.radians(5.0), float(max_torso_tilt_rad))

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _blocking_collision_info(self, fk: dict[str, np.ndarray]) -> dict[str, Any] | None:
        """Return the tightest active collision pair near margin_m, if any, for actionable IK failure diagnostics."""
        if self.collision is None or not self.collision.enabled:
            return None
        _, _, close_pairs = self.collision.evaluate(fk)
        if not close_pairs:
            return None
        tightest = min(close_pairs, key=lambda c: c.clearance_m)
        if tightest.clearance_m < self.collision.margin_m + 0.025:
            return {
                "pair": [tightest.link_a, tightest.link_b],
                "clearance_m": round(float(tightest.clearance_m), 4),
            }
        return None

    def _check_path_collision(
        self,
        path: np.ndarray,
        q_obs: dict[str, float] | None,
    ) -> float:
        """Full-path conservative collision, torso-tilt, and radial CoM stability check.

        Derives joint-space sampling stride from ``0.5 * collision.margin_m / max_reach_m``
        so tip displacement between checked frames stays strictly inside half the safety
        margin across any robot scale (mini arms to 2 m industrial arms).
        """
        tilt_limit = self.max_torso_tilt_rad
        min_clear = float("inf")
        check_col = self.collision is not None and (self.collision.enabled or self.collision.floor_z_m is not None)
        check_tilt = self.tree.has_rotational_torso_pitch
        check_com = self.tree.support_radius_m is not None
        n_pts = path.shape[0]
        if (not check_col and not check_tilt and not check_com) or n_pts == 0:
            return min_clear

        fk0 = self.tree.forward_kinematics(path[0], q_obs)
        start_tilt = self.tree.torso_tilt_rad(fk0) if check_tilt else 0.0
        start_com_r = 0.0
        if check_com:
            c0, _, m0 = self.tree.com_position_and_jacobian(fk0)
            if m0 > 1.0:
                start_com_r = math.hypot(float(c0[0]), float(c0[1]))
            else:
                check_com = False

        margin_ref = self.collision.margin_m if (self.collision is not None and self.collision.margin_m > 0.0) else 0.02
        dq_stride = max(0.005, min(0.05, 0.5 * margin_ref / max(0.25, self.tree.max_reach_m)))
        check_indices = [0]
        last_q = path[0]
        for idx in range(1, n_pts - 1):
            if float(np.max(np.abs(path[idx] - last_q))) >= dq_stride:
                check_indices.append(idx)
                last_q = path[idx]
        if n_pts > 1:
            check_indices.append(n_pts - 1)

        # Monotone recovery ceilings: if starting inside the safe set, enforce limits strictly;
        # if already outside (e.g. parked inside 2 cm collision margin or tilted), require every
        # step while outside to be monotone non-worsening toward the safe set AND require the
        # final sample to strictly improve (or enter the safe set) so a path cannot linger at
        # the violation.
        moved_joints = np.flatnonzero(np.max(np.abs(path - path[0]), axis=0) > 1e-6)
        moved_links = self._moved_links_for_joints(moved_joints) if moved_joints.size > 0 else None
        running_tilt_cap = max(tilt_limit, start_tilt)
        running_com_cap = max(float(self.tree.support_radius_m), start_com_r) if check_com else float("inf")
        start_clear = float("inf")
        last_close: list[Any] = []
        if check_col:
            _, start_clear, last_close = self.collision.evaluate(fk0, moved_links=moved_links)
        running_clear_floor = min(self.collision.margin_m, start_clear) if check_col else -float("inf")
        last_tilt = start_tilt
        last_com_r = start_com_r
        last_clear = start_clear

        for idx in check_indices:
            fk = fk0 if idx == 0 else self.tree.forward_kinematics(path[idx], q_obs)
            if check_tilt and idx > 0:
                tilt = self.tree.torso_tilt_rad(fk)
                last_tilt = tilt
                if tilt > running_tilt_cap + 1e-4:
                    shared_parts = [pn for pn, ps in self.tree.parts.items() if ps.cost_tier == 1]
                    sp = shared_parts[0] if shared_parts else "shared_ancestor"
                    raise PlanError(
                        "ancestor_tilt_exceeded",
                        f"planned path tilts {sp} to {math.degrees(tilt):.1f} deg (safe limit {math.degrees(tilt_limit):.1f} deg)",
                        part=sp,
                        tilt_deg=round(math.degrees(tilt), 2),
                        limit_deg=round(math.degrees(tilt_limit), 1),
                        sample_index=idx,
                        hint=f"Use move(part='{sp}', position=[null, null, z]) so IK keeps the shared ancestor chain upright.",
                    )
                running_tilt_cap = max(tilt_limit, min(running_tilt_cap, tilt))
            if check_com and idx > 0:
                ck, _, mk = self.tree.com_position_and_jacobian(fk)
                if mk > 1.0:
                    rk = math.hypot(float(ck[0]), float(ck[1]))
                    last_com_r = rk
                    if rk > running_com_cap + 1e-4:
                        raise PlanError(
                            "com_out_of_support",
                            f"planned path moves CoM to radius {rk:.3f} m outside support_radius_m={self.tree.support_radius_m:.3f} m",
                            com_radius_m=round(rk, 4),
                            support_radius_m=round(float(self.tree.support_radius_m), 4),
                            sample_index=idx,
                            hint="Keep target closer to base or balance with torso/base adjustment.",
                        )
                    running_com_cap = max(float(self.tree.support_radius_m), min(running_com_cap, rk))
            if check_col:
                safe, clear, close = self.collision.evaluate(fk, moved_links=moved_links)
                last_clear = clear
                last_close = close
                if clear < min_clear:
                    min_clear = clear
                # Allow strictly monotone recovery toward margin_m when starting inside margin_m
                if not safe and (idx > 0 or start_clear >= self.collision.margin_m) and clear < running_clear_floor - 1e-4:
                    worst = min(close, key=lambda c: c.clearance_m) if close else None
                    pair = [worst.link_a, worst.link_b] if worst else ["unknown", "unknown"]
                    raise PlanError(
                        "self_collision",
                        f"planned path violates collision margin ({clear:.4f} m < {self.collision.margin_m:.4f} m) on {pair}",
                        pair=pair,
                        clearance_m=round(float(clear), 4),
                        margin_m=round(float(self.collision.margin_m), 4),
                        sample_index=idx,
                        hint="adjust waypoint or stay within workspace_bounds_m",
                    )
                if idx > 0:
                    running_clear_floor = min(self.collision.margin_m, max(running_clear_floor, clear))
        if len(check_indices) > 1:
            if check_tilt and start_tilt > tilt_limit + 1e-4 and last_tilt > tilt_limit + 1e-4 and last_tilt >= start_tilt - 1e-4:
                shared_parts = [pn for pn, ps in self.tree.parts.items() if ps.cost_tier == 1]
                sp = shared_parts[0] if shared_parts else "shared_ancestor"
                raise PlanError(
                    "ancestor_tilt_exceeded",
                    f"planned path stays at {sp} tilt {math.degrees(last_tilt):.1f} deg without recovering toward {math.degrees(tilt_limit):.1f} deg",
                    part=sp,
                    tilt_deg=round(math.degrees(last_tilt), 2),
                    limit_deg=round(math.degrees(tilt_limit), 1),
                )
            if check_com and start_com_r > float(self.tree.support_radius_m) + 1e-4 and last_com_r > float(self.tree.support_radius_m) + 1e-4 and last_com_r >= start_com_r - 1e-4:
                raise PlanError(
                    "com_out_of_support",
                    f"planned path stays outside support_radius_m={self.tree.support_radius_m:.3f} m without recovering inward",
                    com_radius_m=round(last_com_r, 4),
                    support_radius_m=round(float(self.tree.support_radius_m), 4),
                )
            if check_col and start_clear < self.collision.margin_m - 1e-4 and last_clear < self.collision.margin_m - 1e-4 and last_clear <= start_clear + 1e-4:
                worst = min(last_close, key=lambda c: c.clearance_m) if last_close else None
                pair = [worst.link_a, worst.link_b] if worst else ["unknown", "unknown"]
                raise PlanError(
                    "self_collision",
                    f"planned path stays inside collision margin ({last_clear:.4f} m < {self.collision.margin_m:.4f} m) on {pair} without recovering",
                    pair=pair,
                    clearance_m=round(float(last_clear), 4),
                    margin_m=round(float(self.collision.margin_m), 4),
                    hint="move away from the obstacle or adjust waypoint",
                )
        return min_clear

    def _moved_links_for_joints(self, joint_indices: Iterable[int]) -> frozenset[str]:
        """Return all URDF link names whose pose depends on any joint in ``joint_indices``."""
        stack: list[str] = []
        for idx in joint_indices:
            jname = self.tree.act_joint_names[int(idx)]
            uj = self.tree.joints.get(jname)
            if uj is not None:
                stack.append(uj.child)
        visited: set[str] = set()
        while stack:
            link = stack.pop()
            if link in visited:
                continue
            visited.add(link)
            for cj in self.tree.children_by_link.get(link, []):
                stack.append(cj.child)
        return frozenset(visited)

    def _time_sync_joint_path(
        self,
        q_knots: list[np.ndarray],
        *,
        speed: float,
        blend_radius_m: float = 0.0,
        periodic: bool = False,
        target_dur_s: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Resample a sequence of joint knots with velocity- and acceleration-limited S-curve timing.

        When ``periodic=True`` (closed-loop cycle), uses uniform arc-length parameterization
        (``tau = u``) and circular zero-phase binomial smoothing ``[0.25, 0.5, 0.25]`` so the
        robot glides continuously around the loop without stop-and-go pauses at segment seams.
        """
        if isinstance(speed, bool) or not math.isfinite(float(speed)):
            raise PlanError("invalid_speed", f"speed must be a finite number in [0.05, {MAX_SPEED_SCALE}]")
        speed_f = float(speed)
        if speed_f < 0.05 or speed_f > MAX_SPEED_SCALE:
            raise PlanError(
                "invalid_speed",
                f"speed must be in [0.05, {MAX_SPEED_SCALE}] (got {speed_f:g})",
            )
        speed = speed_f
        if len(q_knots) == 0:
            return np.zeros((0, self.tree.dof), dtype=float), 0.0
        if len(q_knots) == 1:
            return q_knots[0].reshape(1, -1), 0.0

        # Smooth interior corners in joint space when blend_radius_m > 0
        knots = [np.asarray(q, dtype=float).copy() for q in q_knots]
        if blend_radius_m > 0.0 and len(knots) >= 3 and not periodic:
            alpha = min(0.35, float(blend_radius_m) * 4.0)
            smoothed = [knots[0]]
            for i in range(1, len(knots) - 1):
                smoothed.append((1.0 - alpha) * knots[i] + 0.5 * alpha * (knots[i - 1] + knots[i + 1]))
            smoothed.append(knots[-1])
            knots = smoothed

        v_max = np.maximum(self.tree.act_max_vel * float(speed), 1e-3)
        a_max = np.maximum(2.0 * v_max, 1e-2)
        m = len(knots)
        seg_dt: list[float] = []
        dq_total = np.zeros(self.tree.dof, dtype=float)
        for i in range(m - 1):
            dq = np.abs(knots[i + 1] - knots[i])
            dq_total += dq
            seg_dt.append(max(float(np.max(dq / v_max)), 1e-4))

        raw_vel_dur = sum(seg_dt)
        if periodic:
            total_dur = max(raw_vel_dur, 1.0 / self.control_hz)
        else:
            t_vel = 1.875 * raw_vel_dur
            t_acc = float(np.max(np.sqrt(5.7735 * dq_total / a_max)))
            total_dur = max(t_vel, t_acc, 1.0 / self.control_hz)
        if target_dur_s is not None and math.isfinite(float(target_dur_s)):
            total_dur = max(total_dur, float(target_dur_s))

        # Normalized knot parameter s_k in [0, 1]
        s_knots = np.zeros(m, dtype=float)
        acc = 0.0
        for i, dt_i in enumerate(seg_dt):
            acc += dt_i
            s_knots[i + 1] = acc / raw_vel_dur if raw_vel_dur > 0.0 else float(i + 1) / max(1, m - 1)
        s_knots[-1] = 1.0

        # Monotone-preserving PCHIP tangents dq/ds at each knot (cyclic at endpoints if periodic)
        h = np.maximum(np.diff(s_knots), 1e-9)
        slopes = np.array([(knots[i + 1] - knots[i]) / h[i] for i in range(m - 1)], dtype=float)
        tangents = np.zeros((m, self.tree.dof), dtype=float)
        for i in range(1, m - 1):
            s0 = slopes[i - 1]
            s1 = slopes[i]
            same_sign = (s0 * s1) > 0.0
            w0 = 2.0 * h[i] + h[i - 1]
            w1 = h[i] + 2.0 * h[i - 1]
            denom = w0 * s1 + w1 * s0
            with np.errstate(divide="ignore", invalid="ignore"):
                harm = np.where(np.abs(denom) > 1e-12, (w0 + w1) * s0 * s1 / denom, 0.0)
            tangents[i] = np.where(same_sign, harm, 0.0)
        if periodic and m >= 3:
            s0, s1 = slopes[-1], slopes[0]
            same_sign = (s0 * s1) > 0.0
            w0 = 2.0 * h[0] + h[-1]
            w1 = h[0] + 2.0 * h[-1]
            denom = w0 * s1 + w1 * s0
            with np.errstate(divide="ignore", invalid="ignore"):
                harm = np.where(np.abs(denom) > 1e-12, (w0 + w1) * s0 * s1 / denom, 0.0)
            t_wrap = np.where(same_sign, harm, 0.0)
            tangents[0] = t_wrap
            tangents[-1] = t_wrap

        def _sample_pchip(dur_s: float) -> np.ndarray:
            n_s = max(2, int(math.ceil(dur_s * self.control_hz)))
            out = np.zeros((n_s, self.tree.dof), dtype=float)
            for k in range(n_s):
                u = (k / float(n_s)) if periodic else (k / float(n_s - 1))
                s_curved = u if periodic else _min_jerk(u)
                seg_idx = int(np.searchsorted(s_knots, s_curved, side="right")) - 1
                seg_idx = max(0, min(m - 2, seg_idx))
                hi = h[seg_idx]
                tau = max(0.0, min(1.0, (s_curved - s_knots[seg_idx]) / hi))
                t2 = tau * tau
                t3 = t2 * tau
                h00 = 2.0 * t3 - 3.0 * t2 + 1.0
                h10 = t3 - 2.0 * t2 + tau
                h01 = -2.0 * t3 + 3.0 * t2
                h11 = t3 - t2
                out[k] = (
                    h00 * knots[seg_idx]
                    + h10 * hi * tangents[seg_idx]
                    + h01 * knots[seg_idx + 1]
                    + h11 * hi * tangents[seg_idx + 1]
                )
            return out

        samples = _sample_pchip(total_dur)
        # Ensure PCHIP tangents (which can reach up to 3x secant slope on periodic loops)
        # never exceed the scaled joint velocity cap speed * act_max_vel.
        if samples.shape[0] >= 2:
            step_dq = np.abs(np.diff(samples, axis=0))
            if periodic:
                wrap_dq = np.abs(samples[0] - samples[-1]).reshape(1, -1)
                step_dq = np.vstack([step_dq, wrap_dq])
            max_step_allowed = v_max / self.control_hz
            peak_ratio = float(np.max(step_dq / np.maximum(max_step_allowed, 1e-9)))
            if peak_ratio > 1.02:
                total_dur = total_dur * peak_ratio
                samples = _sample_pchip(total_dur)
        n_steps = samples.shape[0]

        # Zero-phase binomial smoothing [0.25, 0.5, 0.25] for corner rounding without phase lag
        if periodic and n_steps >= 6:
            for _ in range(3):
                samples = 0.25 * np.roll(samples, -1, axis=0) + 0.5 * samples + 0.25 * np.roll(samples, 1, axis=0)
        elif blend_radius_m > 0.0 and n_steps >= 6:
            for _ in range(2):
                interior = 0.25 * samples[:-2] + 0.5 * samples[1:-1] + 0.25 * samples[2:]
                samples[1:-1] = interior

        # Clamp non-continuous joints to declared limits after smoothing
        for j in range(self.tree.dof):
            if self.tree.act_types[j] != "continuous":
                samples[:, j] = np.clip(samples[:, j], self.tree.act_lower[j], self.tree.act_upper[j])
        return samples, total_dur

    def _birrt_avoid(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        allowed: set[int],
        q_obs: dict[str, float] | None,
        *,
        max_iters: int = 250,
    ) -> list[np.ndarray]:
        """Lightweight joint-space Bi-RRT + shortcutting for ``motion='avoid'``."""
        if self.collision is None or not self.collision.enabled:
            raise PlanError(
                "collision_check_disabled",
                "motion='avoid' requires self_collision_check=True in deploy config (refusing silent straight-line fallback)",
            )

        moved_links = self._moved_links_for_joints(allowed) if allowed else None

        def edge_free(qa: np.ndarray, qb: np.ndarray) -> bool:
            dist = float(np.linalg.norm(qb - qa))
            steps = max(3, int(math.ceil(dist / 0.06)))
            for s in range(1, steps + 1):
                qm = qa + (s / float(steps)) * (qb - qa)
                safe, _, _ = self.collision.evaluate(self.tree.forward_kinematics(qm, q_obs), moved_links=moved_links)
                if not safe:
                    return False
            return True

        if edge_free(q_start, q_goal):
            return [q_start, q_goal]

        rng = random.Random(42)
        idx_list = sorted(allowed)
        tree_a: list[tuple[np.ndarray, int]] = [(q_start.copy(), -1)]
        tree_b: list[tuple[np.ndarray, int]] = [(q_goal.copy(), -1)]
        step_size = 0.25

        def nearest(tree: list[tuple[np.ndarray, int]], q_rand: np.ndarray) -> int:
            best_i = 0
            best_d = float("inf")
            for i, (qn, _) in enumerate(tree):
                d = float(np.linalg.norm(qn - q_rand))
                if d < best_d:
                    best_d = d
                    best_i = i
            return best_i

        def trace(tree: list[tuple[np.ndarray, int]], idx: int) -> list[np.ndarray]:
            out: list[np.ndarray] = []
            while idx >= 0:
                out.append(tree[idx][0])
                idx = tree[idx][1]
            out.reverse()
            return out

        for it in range(max_iters):
            q_rand = q_start.copy()
            if it % 5 == 0:
                q_rand = tree_b[rng.randrange(len(tree_b))][0].copy()
            else:
                for j in idx_list:
                    lo, hi = self.tree.act_lower[j], self.tree.act_upper[j]
                    if self.tree.act_types[j] == "continuous":
                        lo, hi = -math.pi, math.pi
                    q_rand[j] = rng.uniform(lo, hi)

            ia = nearest(tree_a, q_rand)
            qa = tree_a[ia][0]
            diff = q_rand - qa
            dn = float(np.linalg.norm(diff))
            q_new = qa + (diff / dn) * min(step_size, dn) if dn > 1e-6 else qa.copy()
            if not edge_free(qa, q_new):
                tree_a, tree_b = tree_b, tree_a
                continue
            new_ia = len(tree_a)
            tree_a.append((q_new, ia))

            ib = nearest(tree_b, q_new)
            qb = tree_b[ib][0]
            if edge_free(q_new, qb):
                pa = trace(tree_a, new_ia)
                pb = trace(tree_b, ib)
                pb.reverse()
                raw_path = pa + pb
                if np.linalg.norm(raw_path[0] - q_start) > np.linalg.norm(raw_path[-1] - q_start):
                    raw_path.reverse()
                # Shortcut smoothing
                for _ in range(25):
                    if len(raw_path) <= 2:
                        break
                    i1 = rng.randrange(0, len(raw_path) - 2)
                    i2 = rng.randrange(i1 + 2, len(raw_path))
                    if edge_free(raw_path[i1], raw_path[i2]):
                        raw_path = raw_path[: i1 + 1] + raw_path[i2:]
                return raw_path
            tree_a, tree_b = tree_b, tree_a

        raise PlanError(
            "collision_avoidance_failed",
            "Bi-RRT could not find a collision-free path between start and goal",
            hint="try adding an intermediate waypoint or reducing obstacle crowding",
        )

    # ── Single-Action Planners ───────────────────────────────────────────────

    def _parse_elbow_position(
        self,
        frame: str,
        raw: Any,
        *,
        part: str,
        fk0: dict[str, np.ndarray],
        current_R: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Parse optional 3D mid-chain/elbow guidance [x,y,z] into (p_elbow_0, p_elbow_des) in base frame."""
        if raw is None:
            return None, None
        if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != 3:
            raise PlanError("invalid_elbow_position", "elbow_position must be a 3-element [x, y, z] list in meters")
        vals: list[float] = []
        for v in raw:
            if v is None or isinstance(v, bool) or not math.isfinite(float(v)):
                raise PlanError("invalid_elbow_position", "elbow_position entries must be finite numbers [x, y, z]")
            vals.append(float(v))
        mid_link = self.tree.part_mid_link(part)
        if mid_link is None or mid_link not in fk0:
            return None, None
        p_mid0 = fk0[mid_link][:3, 3].copy()
        p_elbow_des, _, _ = self.frames.transform_pose_to_base(
            frame, vals, None, current_pos=p_mid0, current_R=current_R
        )
        return p_mid0, p_elbow_des

    def plan_move(
        self,
        q_start: np.ndarray,
        *,
        part: str,
        frame: str = "base",
        position: Iterable[float | None] | None = None,
        quat_xyzw: Iterable[float] | None = None,
        elbow_position: Iterable[float] | None = None,
        motion: str = "auto",
        speed: float = 0.5,
        stop_on_contact: bool = False,
        q_obs: dict[str, float] | None = None,
    ) -> PlannedTrajectory:
        motion_mode = str(motion or "auto").strip().lower()
        if motion_mode not in ("auto", "joint", "linear", "avoid"):
            raise PlanError("invalid_motion", f"unknown motion mode {motion!r}; expected auto|joint|linear|avoid")

        # Validate part == 'all' rule: only legal under frame='relative'
        if part == "all":
            if str(frame or "base").strip() != "relative":
                raise PlanError(
                    "invalid_part_for_absolute_move",
                    "part='all' is only valid when frame='relative' (cannot send multiple parts to one absolute point)",
                    hint="specify a single part name, or use execute with a parallel array [move(left), move(right)]",
                )
            target_parts = [p.name for p in self.tree.parts.values() if p.task_kind == "pose" and p.cost_tier == 0]
            if not target_parts:
                target_parts = list(self.tree.parts.keys())
        else:
            if part not in self.tree.parts:
                raise PlanError("unknown_part", f"unknown part {part!r}; available: {sorted(self.tree.parts)}")
            target_parts = [part]

        # If caller invokes move(part='head', position=[x, y, z]) on a gaze-only (look_at) part,
        # route directly to look_at (preserving frame) so the head turns toward the 3D point.
        if len(target_parts) == 1 and self.tree.parts[target_parts[0]].task_kind == "look_at":
            if position is None:
                raise PlanError("missing_target", f"move on look_at part {target_parts[0]!r} requires position")
            return self._plan_look_at(
                q_start,
                part=target_parts[0],
                position=position,
                frame=frame,
                speed=speed,
                stop_on_contact=stop_on_contact,
                q_obs=q_obs,
            )

        fk0 = self.tree.forward_kinematics(q_start, q_obs)
        tasks: list[TaskTarget] = []
        p_starts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        p_goals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
        elbow_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for pname in target_parts:
            p0, R0 = self.tree.part_pose(pname, fk0)
            p_starts[pname] = (p0, R0)
            p_des, p_mask, R_des = self.frames.transform_pose_to_base(
                frame, position, quat_xyzw, current_pos=p0, current_R=R0
            )
            p_eb0, p_eb_des = self._parse_elbow_position(
                frame, elbow_position, part=pname, fk0=fk0, current_R=R0
            )
            if p_eb0 is not None and p_eb_des is not None:
                elbow_pairs[pname] = (p_eb0, p_eb_des)
            # Fail-closed if user constrains an uncontrollable axis on any underactuated pose part
            pspec = self.tree.parts[pname]
            if pspec.task_kind == "pose":
                axis_names = ("x", "y", "z")
                for ax_i in range(3):
                    if p_mask[ax_i] and axis_names[ax_i] not in pspec.controllable_axes:
                        if abs(float(p_des[ax_i] - p0[ax_i])) > 0.01:
                            raise PlanError(
                                "uncontrollable_axis",
                                f"part {pname!r} cannot control axis {axis_names[ax_i]!r} (controllable_axes={list(pspec.controllable_axes)})",
                                part=pname,
                                controllable_axes=list(pspec.controllable_axes),
                                hint=f"pass null for uncontrollable axes, e.g. position=[null, null, {p_des[2]:.3f}]",
                            )
            p_goals[pname] = (p_des, p_mask, R_des)
            tasks.append(
                TaskTarget(
                    part=pname,
                    mode="pose",
                    position=p_des,
                    pos_mask=p_mask,
                    rotation=R_des,
                    elbow_position=p_eb_des,
                )
            )

        # Solve goal IK strictly for the commanded part(s) (never silently move torso)
        ik_res = self.solver.solve_ik(q_start, tasks, q_obs=q_obs, allow_shared_ancestors=False)
        if not ik_res.converged:
            first_p = target_parts[0]
            p0 = p_starts[first_p][0]
            p_des = p_goals[first_p][0]
            fk_best = self.tree.forward_kinematics(ik_res.q_next, q_obs)
            p_best = self.tree.part_pose(first_p, fk_best)[0] if self.tree.parts[first_p].tip_link in fk_best else p0
            reached_pos = [round(float(v), 4) for v in p_best]
            block_col = self._blocking_collision_info(fk_best)
            # Tier-2 read-only diagnostic probe: check if adjusting upstream shared ancestor makes target reachable
            ancestor_parts = [pn for pn, ps in self.tree.parts.items() if ps.cost_tier == 1]
            if self.tree.shared_ancestor_indices and not any(pn in ancestor_parts for pn in target_parts):
                probe = self.solver.solve_ik(
                    q_start, tasks, q_obs=q_obs, allow_shared_ancestors=True, max_iters=45, restarts=1, time_budget_s=0.8
                )
                if probe.converged:
                    fk_probe = self.tree.forward_kinematics(probe.q_next, q_obs)
                    probe_safe = True
                    if self.collision is not None and self.collision.enabled:
                        probe_safe, _, _ = self.collision.evaluate(fk_probe)
                    if probe_safe and (
                        not self.tree.has_rotational_torso_pitch
                        or self.tree.torso_tilt_rad(fk_probe) <= self.max_torso_tilt_rad
                    ):
                        parent_p = (
                            self.tree.parts[first_p].parent_part
                            or (ancestor_parts[0] if ancestor_parts else "shared_ancestor")
                        )
                        parent_joints = {
                            self.tree.act_joint_names[i]: round(float(probe.q_next[i]), 4)
                            for i in self.tree.shared_ancestor_indices
                        }
                        suggested_parent: dict[str, Any] = {"part": parent_p, "joints": parent_joints}
                        if parent_p in self.tree.parts and self.tree.parts[parent_p].tip_link in fk_probe:
                            tp, _ = self.tree.part_pose(parent_p, fk_probe)
                            suggested_parent["position_m"] = [round(float(v), 4) for v in tp]
                        extra_diag: dict[str, Any] = {"reached_position_m": reached_pos}
                        if block_col is not None:
                            extra_diag["blocking_collision"] = block_col
                        raise PlanError(
                            "parent_part_adjustment_required",
                            f"{part} cannot reach target at current {parent_p} pose (shortfall={ik_res.max_pos_err_m:.4f} m), "
                            f"but CAN reach it after adjusting {parent_p}",
                            part=part,
                            parent_part=parent_p,
                            shortfall_m=round(float(ik_res.max_pos_err_m), 4),
                            suggested_parent_adjustment=suggested_parent,
                            hint=(
                                f"Adjust upstream part '{parent_p}' first (move/movej to suggested_parent_adjustment), "
                                f"or execute ['{parent_p}', '{part}'] in parallel. "
                                f"If the user asked to keep '{parent_p}' stationary, do NOT move '{parent_p}' — "
                                f"adjust target toward reached_position_m {reached_pos} to stay collision-free within '{part}' reach_m."
                            ),
                            **extra_diag,
                        )
            shortfall_vec = [round(float(v), 4) for v in (p_des - p_best)]
            extra_oor: dict[str, Any] = {"reached_position_m": reached_pos}
            if block_col is not None:
                extra_oor["blocking_collision"] = block_col
            raise PlanError(
                "out_of_reach",
                f"target unreachable (pos_err={ik_res.max_pos_err_m:.4f} m, rot_err={ik_res.max_rot_err_rad:.3f} rad)",
                part=part,
                shortfall_m=round(float(ik_res.max_pos_err_m), 4),
                shortfall_vec_m=shortfall_vec,
                hint=f"target is outside current workspace (closest reachable point: {reached_pos}); choose a closer target (or reposition robot base along shortfall_vec_m if mobile)",
                **extra_oor,
            )

        q_goal = ik_res.q_next
        max_cart_dist = max(
            float(np.linalg.norm((p_goals[pn][0] - p_starts[pn][0])[p_goals[pn][1]]))
            if np.any(p_goals[pn][1]) else 0.0
            for pn in target_parts
        )
        effective_motion = motion_mode
        if effective_motion == "auto":
            effective_motion = "linear" if max_cart_dist <= 0.35 * self.tree.max_reach_m else "joint"

        knots: list[np.ndarray]
        linear_fallback = False
        if effective_motion == "linear":
            n_cart = max(4, int(math.ceil(max_cart_dist / 0.025)))
            knots = [q_start.copy()]
            q_cur = q_start.copy()
            for s in range(1, n_cart + 1):
                a = s / float(n_cart)
                step_tasks: list[TaskTarget] = []
                for pn in target_parts:
                    p0, R0 = p_starts[pn]
                    p_des, p_mask, R_des = p_goals[pn]
                    p_mid = (1.0 - a) * p0 + a * p_des
                    R_mid = _slerp(R0, R_des, a) if R_des is not None else None
                    eb_mid = (
                        (1.0 - a) * elbow_pairs[pn][0] + a * elbow_pairs[pn][1]
                        if pn in elbow_pairs
                        else None
                    )
                    step_tasks.append(
                        TaskTarget(
                            part=pn,
                            mode="pose",
                            position=p_mid,
                            pos_mask=p_mask,
                            rotation=R_mid,
                            elbow_position=eb_mid,
                        )
                    )
                sr = self.solver.solve_ik(
                    q_cur, step_tasks, q_obs=q_obs, allow_shared_ancestors=False, max_iters=35, restarts=0
                )
                if not sr.converged:
                    if motion_mode == "linear":
                        raise PlanError(
                            "linear_path_failed",
                            f"Cartesian linear interpolation failed at step {s}/{n_cart} (pos_err={sr.max_pos_err_m:.4f} m)",
                            hint="switch motion='joint' or motion='avoid' for singularity-free joint interpolation",
                        )
                    # Under motion='auto', fall back cleanly to joint interpolation instead of
                    # claiming a linear path through unconverged Cartesian samples.
                    effective_motion = "joint"
                    linear_fallback = True
                    knots = [q_start.copy(), q_goal.copy()]
                    break
                q_cur = sr.q_next
                knots.append(q_cur.copy())
        elif effective_motion == "avoid":
            allowed = self.tree.active_indices_for_parts(target_parts, include_shared=False)
            knots = self._birrt_avoid(q_start, q_goal, allowed, q_obs)
        else:
            knots = [q_start.copy(), q_goal.copy()]

        samples, dur = self._time_sync_joint_path(knots, speed=speed)
        try:
            min_clear = self._check_path_collision(samples, q_obs)
        except PlanError as exc:
            if (
                exc.error_code == "self_collision"
                and motion_mode == "auto"
                and self.collision is not None
                and self.collision.enabled
            ):
                allowed = self.tree.active_indices_for_parts(target_parts, include_shared=False)
                knots = self._birrt_avoid(q_start, q_goal, allowed, q_obs)
                samples, dur = self._time_sync_joint_path(knots, speed=speed)
                min_clear = self._check_path_collision(samples, q_obs)
                effective_motion = "avoid"
            else:
                raise
        recruited_torso = any(
            float(np.max(np.abs(samples[:, i] - samples[0, i]))) > 1e-4
            for i in self.tree.shared_ancestor_indices
        ) if samples.shape[0] > 0 else False
        meta: dict[str, Any] = {"motion": effective_motion}
        if linear_fallback:
            meta["linear_fallback"] = True
        return PlannedTrajectory(
            segments=[TrajectorySegment(waypoints=samples, stop_on_contact=bool(stop_on_contact), label=f"move:{part}", speed=speed)],
            duration_s=dur,
            min_clearance_m=min_clear,
            recruited_shared_ancestor=recruited_torso,
            meta=meta,
        )

    def _resolve_movej_goal(
        self,
        q_start: np.ndarray,
        *,
        part: str,
        target: dict[str, float] | Iterable[float | None],
        mode: str = "absolute",
    ) -> tuple[np.ndarray, str]:
        jmode = str(mode or "absolute").strip().lower()
        if jmode not in ("absolute", "relative"):
            raise PlanError("invalid_mode", f"movej mode must be 'absolute' or 'relative', got {mode!r}")
        if isinstance(target, str):
            raise PlanError(
                "invalid_target",
                "movej target must be a joint dict {name: value} or array [q1, q2, ...] (no magic strings)",
                hint="call get_state() to inspect joint names, units (m/rad), and limits",
            )

        if part == "all":
            part_indices = tuple(range(self.tree.dof))
        elif part in self.tree.parts:
            part_indices = self.tree.parts[part].act_indices
        else:
            raise PlanError("unknown_part", f"unknown part {part!r}; available: {sorted(self.tree.parts)}")

        q_goal = np.asarray(q_start, dtype=float).copy()
        if isinstance(target, dict):
            if not target:
                raise PlanError("empty_target", "movej target dict must specify at least one joint")
            allowed_set = set(part_indices)
            for jname, val in target.items():
                if val is None:
                    continue
                if jname not in self.tree.act_index_by_name:
                    raise PlanError("unknown_joint", f"unknown actuated joint {jname!r}")
                idx = self.tree.act_index_by_name[jname]
                if idx not in allowed_set:
                    raise PlanError("joint_not_in_part", f"joint {jname!r} does not belong to part {part!r}")
                fv = float(val)
                if not math.isfinite(fv):
                    raise PlanError("invalid_joint_value", f"joint {jname!r} value must be finite")
                q_goal[idx] = (q_start[idx] + fv) if jmode == "relative" else fv
        else:
            vals = list(target)
            if len(vals) != len(part_indices):
                raise PlanError(
                    "joint_length_mismatch",
                    f"part {part!r} expects {len(part_indices)} joint values, got {len(vals)}",
                    expected_dof=len(part_indices),
                    joint_names=[self.tree.act_joint_names[i] for i in part_indices],
                )
            for k, val in enumerate(vals):
                if val is None:
                    continue
                idx = part_indices[k]
                fv = float(val)
                if not math.isfinite(fv):
                    raise PlanError("invalid_joint_value", f"joint value at index {k} must be finite")
                q_goal[idx] = (q_start[idx] + fv) if jmode == "relative" else fv

        # Check joint limits fail-closed
        for idx in part_indices:
            if self.tree.act_types[idx] == "continuous":
                continue
            lo, hi = self.tree.act_lower[idx], self.tree.act_upper[idx]
            if q_goal[idx] < lo - 1e-6 or q_goal[idx] > hi + 1e-6:
                lo_in = math.ceil(float(lo) * 1e4) / 1e4
                hi_in = math.floor(float(hi) * 1e4) / 1e4
                raise PlanError(
                    "joint_limit_exceeded",
                    f"joint {self.tree.act_joint_names[idx]!r} target {q_goal[idx]:.4f} {self.tree.act_units[idx]} outside [{lo_in:.4f}, {hi_in:.4f}]",
                    joint=self.tree.act_joint_names[idx],
                    unit=self.tree.act_units[idx],
                    limits=[lo_in, hi_in],
                )
        return q_goal, jmode

    def plan_movej(
        self,
        q_start: np.ndarray,
        *,
        part: str,
        target: dict[str, float] | Iterable[float | None],
        mode: str = "absolute",
        speed: float = 0.5,
        q_obs: dict[str, float] | None = None,
    ) -> PlannedTrajectory:
        q_goal, jmode = self._resolve_movej_goal(q_start, part=part, target=target, mode=mode)

        samples, dur = self._time_sync_joint_path([q_start.copy(), q_goal], speed=speed)
        min_clear = self._check_path_collision(samples, q_obs)
        return PlannedTrajectory(
            segments=[TrajectorySegment(waypoints=samples, label=f"movej:{part}", speed=speed)],
            duration_s=dur,
            min_clearance_m=min_clear,
            recruited_shared_ancestor=any(
                abs(float(q_goal[i] - q_start[i])) > 1e-4 for i in self.tree.shared_ancestor_indices
            ),
            meta={"mode": jmode},
        )

    def plan_arc(
        self,
        q_start: np.ndarray,
        *,
        part: str,
        center: Iterable[float],
        radius: float,
        plane: str = "yz",
        angle_deg: float = 360.0,
        pitch_m: float = 0.0,
        start_angle_deg: float | None = None,
        frame: str = "base",
        speed: float = DEFAULT_SPEED_SCALE,
        q_obs: dict[str, float] | None = None,
    ) -> PlannedTrajectory:
        if part not in self.tree.parts:
            raise PlanError("unknown_part", f"unknown part {part!r}")
        if self.tree.parts[part].task_kind != "pose":
            raise PlanError(
                "unsupported_part_task_kind",
                f"arc requires a pose part; {part!r} has task_kind={self.tree.parts[part].task_kind!r}",
                part=part,
            )
        r = float(radius)
        if r <= 1e-4:
            raise PlanError("invalid_radius", "arc radius must be > 0")
        plane_low = str(plane or "yz").strip().lower()
        axes_map = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
        if plane_low not in axes_map:
            raise PlanError("invalid_plane", f"arc plane must be xy|xz|yz, got {plane!r}")
        ax1, ax2, ax_n = axes_map[plane_low]

        fk0 = self.tree.forward_kinematics(q_start, q_obs)
        p0, R0 = self.tree.part_pose(part, fk0)
        c_base, _, _ = self.frames.transform_pose_to_base(frame, center, None, current_pos=p0, current_R=R0)

        if start_angle_deg is not None:
            theta0 = math.radians(float(start_angle_deg))
        else:
            d1 = float(p0[ax1] - c_base[ax1])
            d2 = float(p0[ax2] - c_base[ax2])
            theta0 = math.atan2(d2, d1) if (d1 * d1 + d2 * d2) > 1e-6 else 0.0
        sweep = math.radians(float(angle_deg))
        n_pts = max(12, int(math.ceil(abs(sweep) / math.radians(8.0))))

        p_arc0 = c_base.copy()
        p_arc0[ax1] = c_base[ax1] + r * math.cos(theta0)
        p_arc0[ax2] = c_base[ax2] + r * math.sin(theta0)

        segments: list[TrajectorySegment] = []
        total_dur = 0.0
        min_clear = float("inf")
        q_cur = q_start.copy()

        # Smoothly approach the arc perimeter if current tip is off-circle (e.g., at center)
        if float(np.linalg.norm(p0 - p_arc0)) > 0.015:
            entry = self.plan_move(
                q_cur, part=part, frame="base", position=p_arc0, motion="auto", speed=speed, q_obs=q_obs
            )
            for seg in entry.segments:
                if seg.waypoints.shape[0] > 0:
                    segments.append(seg)
                    q_cur = seg.waypoints[-1].copy()
            total_dur += entry.duration_s
            min_clear = min(min_clear, entry.min_clearance_m)

        knots = [q_cur.copy()]
        for k in range(1, n_pts + 1):
            frac = k / float(n_pts)
            th = theta0 + frac * sweep
            p_k = c_base.copy()
            p_k[ax1] = c_base[ax1] + r * math.cos(th)
            p_k[ax2] = c_base[ax2] + r * math.sin(th)
            p_k[ax_n] = c_base[ax_n] + frac * float(pitch_m)
            sr = self.solver.solve_ik(
                q_cur,
                [TaskTarget(part=part, mode="pose", position=p_k)],
                q_obs=q_obs,
                allow_shared_ancestors=False,
                max_iters=35,
                restarts=0,
            )
            if not sr.converged:
                raise PlanError("out_of_reach", f"arc waypoint {k}/{n_pts} unreachable (err={sr.max_pos_err_m:.4f} m)")
            q_cur = sr.q_next
            knots.append(q_cur.copy())

        samples, dur = self._time_sync_joint_path(knots, speed=speed)
        min_clear = min(min_clear, self._check_path_collision(samples, q_obs))
        segments.append(TrajectorySegment(waypoints=samples, label=f"arc:{part}", speed=speed))
        total_dur += dur
        recruited_torso = any(
            float(np.max(np.abs(seg.waypoints[:, i] - q_start[i]))) > 1e-4
            for seg in segments if seg.waypoints.shape[0] > 0
            for i in self.tree.shared_ancestor_indices
        )
        return PlannedTrajectory(
            segments=segments,
            duration_s=total_dur,
            min_clearance_m=min_clear,
            recruited_shared_ancestor=recruited_torso,
        )

    def plan_spline(
        self,
        q_start: np.ndarray,
        *,
        part: str,
        waypoints: list[Iterable[float]],
        frame: str = "base",
        speed: float = 0.5,
        q_obs: dict[str, float] | None = None,
    ) -> PlannedTrajectory:
        """C2 Catmull-Rom cubic spline through Cartesian waypoints (MoveP)."""
        if part not in self.tree.parts:
            raise PlanError("unknown_part", f"unknown part {part!r}")
        if self.tree.parts[part].task_kind != "pose":
            raise PlanError(
                "unsupported_part_task_kind",
                f"spline requires a pose part; {part!r} has task_kind={self.tree.parts[part].task_kind!r}",
                part=part,
            )
        if len(waypoints) < 2:
            raise PlanError("invalid_waypoints", "spline requires at least 2 waypoints")

        fk0 = self.tree.forward_kinematics(q_start, q_obs)
        p0, R0 = self.tree.part_pose(part, fk0)
        pts = [p0.copy()]
        for wp in waypoints:
            pw, _, _ = self.frames.transform_pose_to_base(frame, wp, None, current_pos=pts[-1], current_R=R0)
            pts.append(pw)

        # Catmull-Rom dense evaluation
        padded = [pts[0]] + pts + [pts[-1]]
        dense: list[np.ndarray] = []
        for i in range(1, len(padded) - 2):
            P0, P1, P2, P3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
            seg_len = float(np.linalg.norm(P2 - P1))
            m = max(4, int(math.ceil(seg_len / 0.025)))
            for s in range(1, m + 1):
                t = s / float(m)
                t2, t3 = t * t, t * t * t
                p = 0.5 * (
                    (2.0 * P1)
                    + (-P0 + P2) * t
                    + (2.0 * P0 - 5.0 * P1 + 4.0 * P2 - P3) * t2
                    + (-P0 + 3.0 * P1 - 3.0 * P2 + P3) * t3
                )
                dense.append(p)

        knots = [q_start.copy()]
        q_cur = q_start.copy()
        for idx, p_k in enumerate(dense):
            sr = self.solver.solve_ik(
                q_cur,
                [TaskTarget(part=part, mode="pose", position=p_k)],
                q_obs=q_obs,
                allow_shared_ancestors=False,
                max_iters=35,
                restarts=0,
            )
            if not sr.converged:
                raise PlanError("out_of_reach", f"spline sample {idx + 1}/{len(dense)} unreachable")
            q_cur = sr.q_next
            knots.append(q_cur.copy())

        samples, dur = self._time_sync_joint_path(knots, speed=speed)
        min_clear = self._check_path_collision(samples, q_obs)
        recruited_torso = any(
            float(np.max(np.abs(samples[:, i] - samples[0, i]))) > 1e-4
            for i in self.tree.shared_ancestor_indices
        ) if samples.shape[0] > 0 else False
        return PlannedTrajectory(
            segments=[TrajectorySegment(waypoints=samples, label=f"spline:{part}", speed=speed)],
            duration_s=dur,
            min_clearance_m=min_clear,
            recruited_shared_ancestor=recruited_torso,
        )

    # ── Sequence Planner (execute) ───────────────────────────────────────────

    def plan_tracks(
        self,
        q_start: np.ndarray,
        *,
        tracks: dict[str, Any],
        frame: str = "base",
        repeat: int = 1,
        ping_pong: bool = False,
        speed: float = DEFAULT_SPEED_SCALE,
        q_obs: dict[str, float] | None = None,
    ) -> PlannedTrajectory:
        """Plan simultaneous per-part heterogeneous tracks (polygons, polylines, arcs) with
        parallel entry from current pose and automatic 1:1 cycle time synchronization."""
        if not isinstance(tracks, dict) or not tracks:
            raise PlanError("empty_tracks", "execute.tracks must be a non-empty {part: spec} dict")
        if isinstance(repeat, bool) or (int(repeat) != -1 and int(repeat) < 1):
            raise PlanError("invalid_repeat", f"repeat must be -1 (loop) or an integer >= 1 (got {repeat!r})")

        q_cur = np.asarray(q_start, dtype=float).copy()
        fk0 = self.tree.forward_kinematics(q_cur, q_obs)
        is_periodic = int(repeat) == -1 and not ping_pong

        used_indices: set[int] = set()
        part_pts_base: dict[str, list[np.ndarray]] = {}
        part_rots_base: dict[str, list[np.ndarray | None]] = {}
        axes_map = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}

        for pname, spec in tracks.items():
            if pname not in self.tree.parts:
                raise PlanError("unknown_part", f"unknown part {pname!r} in tracks; available: {sorted(self.tree.parts)}")
            part_spec = self.tree.parts[pname]
            if part_spec.task_kind != "pose":
                raise PlanError(
                    "unsupported_part_task_kind",
                    f"tracks[{pname!r}] requires a pose part (got task_kind={part_spec.task_kind!r})",
                    part=pname,
                )
            p_idx_set = set(part_spec.act_indices)
            if used_indices & p_idx_set:
                raise PlanError("overlapping_track_parts", f"tracks part {pname!r} shares joints with another track")
            used_indices |= p_idx_set

            p0, R0 = self.tree.part_pose(pname, fk0)
            pts_dense: list[np.ndarray] = []
            rots_dense: list[np.ndarray | None] = []

            if isinstance(spec, dict) and ("center" in spec or "arc" in spec):
                arc_obj = spec.get("arc") if isinstance(spec.get("arc"), dict) else spec
                tr_frame = str(spec.get("frame", arc_obj.get("frame", frame)))
                raw_c = arc_obj.get("center")
                raw_r = arc_obj.get("radius", arc_obj.get("radius_m"))
                if raw_c is None or raw_r is None or isinstance(raw_r, (bool, list, dict)):
                    raise PlanError("invalid_track", f"tracks[{pname!r}] arc requires center=[x,y,z] and radius>0")
                r = float(raw_r)
                if not math.isfinite(r) or r <= 1e-4:
                    raise PlanError("invalid_radius", f"tracks[{pname!r}] arc radius must be > 0")
                plane_low = str(arc_obj.get("plane", spec.get("plane", "yz"))).strip().lower()
                if plane_low not in axes_map:
                    raise PlanError("invalid_plane", f"tracks[{pname!r}] arc plane must be xy|xz|yz, got {plane_low!r}")
                ax1, ax2, ax_n = axes_map[plane_low]
                raw_q = arc_obj.get("quat_xyzw", spec.get("quat_xyzw"))
                keep_ori = bool(arc_obj.get("keep_orientation", spec.get("keep_orientation", False)))
                c_base, _, R_const = self.frames.transform_pose_to_base(tr_frame, raw_c, raw_q, current_pos=p0, current_R=R0)
                if R_const is None and keep_ori:
                    R_const = R0.copy()
                ang_deg = _opt_float(arc_obj.get("angle_deg", spec.get("angle_deg")), 360.0, f"tracks.{pname}.angle_deg")
                start_deg = _opt_float(arc_obj.get("start_angle_deg", spec.get("start_angle_deg")), 0.0, f"tracks.{pname}.start_angle_deg")
                pitch_m = _opt_float(arc_obj.get("pitch_m", spec.get("pitch_m")), 0.0, f"tracks.{pname}.pitch_m")
                th0 = math.radians(start_deg)
                sweep = math.radians(ang_deg)
                n_pts = max(12, int(math.ceil(abs(sweep) / math.radians(10.0))))
                for k in range(n_pts + 1):
                    frac = k / float(n_pts)
                    th = th0 + frac * sweep
                    p_k = c_base.copy()
                    p_k[ax1] = c_base[ax1] + r * math.cos(th)
                    p_k[ax2] = c_base[ax2] + r * math.sin(th)
                    p_k[ax_n] = c_base[ax_n] + frac * pitch_m
                    pts_dense.append(p_k)
                    rots_dense.append(R_const)
            else:
                default_q = None
                keep_ori = False
                if isinstance(spec, dict):
                    raw_wps = spec.get("waypoints") or spec.get("poses") or spec.get("positions")
                    tr_frame = str(spec.get("frame", frame))
                    default_q = spec.get("quat_xyzw")
                    keep_ori = bool(spec.get("keep_orientation", False))
                elif isinstance(spec, list):
                    raw_wps = spec
                    tr_frame = frame
                else:
                    raise PlanError("invalid_track", f"tracks[{pname!r}] must be a vertex list [[x,y,z],...] or arc dict")
                if not isinstance(raw_wps, list) or len(raw_wps) < 2:
                    raise PlanError("invalid_track", f"tracks[{pname!r}] vertex list needs at least 2 points")
                verts: list[np.ndarray] = []
                vert_rots: list[np.ndarray | None] = []
                for wp in raw_wps:
                    if not isinstance(wp, (list, tuple)) or len(wp) not in (3, 7):
                        raise PlanError("invalid_track", f"tracks[{pname!r}] waypoint must be [x,y,z] or [x,y,z,qx,qy,qz,qw]")
                    wp_q = list(wp[3:7]) if len(wp) == 7 else default_q
                    pb, _, Rb = self.frames.transform_pose_to_base(tr_frame, wp[:3], wp_q, current_pos=p0, current_R=R0)
                    if Rb is None and keep_ori:
                        Rb = R0.copy()
                    verts.append(pb)
                    vert_rots.append(Rb)
                if is_periodic and float(np.linalg.norm(verts[-1] - verts[0])) > 5e-3:
                    verts.append(verts[0].copy())
                    vert_rots.append(vert_rots[0].copy() if vert_rots[0] is not None else None)
                pts_dense.append(verts[0].copy())
                rots_dense.append(vert_rots[0])
                for i in range(len(verts) - 1):
                    seg_len = float(np.linalg.norm(verts[i + 1] - verts[i]))
                    n_sub = max(2, int(math.ceil(seg_len / 0.025)))
                    Ra, Rb = vert_rots[i], vert_rots[i + 1]
                    for s in range(1, n_sub + 1):
                        a = s / float(n_sub)
                        pts_dense.append((1.0 - a) * verts[i] + a * verts[i + 1])
                        if Ra is not None and Rb is not None:
                            rots_dense.append(_slerp(Ra, Rb, a))
                        else:
                            rots_dense.append(Rb if Rb is not None else Ra)

            part_pts_base[pname] = pts_dense
            part_rots_base[pname] = rots_dense

        # 1. Parallel entry to all track start points simultaneously
        entry_tasks = [
            TaskTarget(part=pname, mode="pose", position=pts[0], rotation=part_rots_base[pname][0])
            for pname, pts in part_pts_base.items()
        ]
        sr_entry = self.solver.solve_ik(
            q_cur,
            entry_tasks,
            q_obs=q_obs,
            allow_shared_ancestors=False,
            max_iters=80,
            pos_tol_m=0.010,
            restarts=1,
            time_budget_s=1.0,
        )
        if not sr_entry.converged:
            fk_e = self.tree.forward_kinematics(sr_entry.q_next, q_obs)
            reached = {
                pn: [round(float(v), 4) for v in self.tree.part_pose(pn, fk_e)[0]]
                for pn in part_pts_base
            }
            block_col = self._blocking_collision_info(fk_e)
            extra = {"reached_positions_m": reached}
            if block_col is not None:
                extra["blocking_collision"] = block_col
            raise PlanError(
                "track_entry_unreachable",
                f"track start pose unreachable (pos_err={sr_entry.max_pos_err_m:.4f} m)",
                **extra,
            )
        q_entry = sr_entry.q_next.copy()

        # 2. Solve each part's own Cartesian track continuously from q_entry.
        # For closed periodic loops on redundant arms (e.g. 7-DoF), run a limit-cycle warm-start
        # pass and smoothly distribute any tiny residual nullspace wrap across the whole cycle so
        # there is never an extra unwinding/resetting swing at the loop seam.
        def _solve_track_pass(
            pname: str, pts: list[np.ndarray], rots: list[np.ndarray | None], q_seed: np.ndarray
        ) -> list[np.ndarray]:
            q_iter = q_seed.copy()
            knots_out = [q_seed.copy()]
            for k in range(1, len(pts)):
                sr_k = self.solver.solve_ik(
                    q_iter,
                    [TaskTarget(part=pname, mode="pose", position=pts[k], rotation=rots[k])],
                    q_obs=q_obs,
                    allow_shared_ancestors=False,
                    max_iters=45,
                    pos_tol_m=0.010,
                    restarts=0,
                )
                if not sr_k.converged:
                    fk_k = self.tree.forward_kinematics(sr_k.q_next, q_obs)
                    p_reached, _ = self.tree.part_pose(pname, fk_k)
                    block_col = self._blocking_collision_info(fk_k)
                    extra: dict[str, Any] = {
                        "part": pname,
                        "waypoint_index": k,
                        "reached_position_m": [round(float(v), 4) for v in p_reached],
                    }
                    if block_col is not None:
                        extra["blocking_collision"] = block_col
                    raise PlanError(
                        "out_of_reach",
                        f"tracks[{pname!r}] waypoint {k}/{len(pts) - 1} unreachable (err={sr_k.max_pos_err_m:.4f} m)",
                        **extra,
                    )
                q_iter = sr_k.q_next
                knots_out.append(q_iter.copy())
            return knots_out

        part_knots: dict[str, list[np.ndarray]] = {}
        part_durs: dict[str, float] = {}
        for pname, pts in part_pts_base.items():
            p_idx = self.tree.parts[pname].act_indices
            rots = part_rots_base[pname]
            knots_p = _solve_track_pass(pname, pts, rots, q_entry)
            if is_periodic and float(np.linalg.norm(pts[-1] - pts[0])) <= 5e-3:
                drift = max((abs(float(knots_p[-1][i] - knots_p[0][i])) for i in p_idx), default=0.0)
                if drift > 0.03:
                    # 2nd pass seeded from pass-1 end settles redundant joints onto a closed limit cycle
                    q_seed2 = q_entry.copy()
                    for i in p_idx:
                        q_seed2[i] = knots_p[-1][i]
                    knots_p2 = _solve_track_pass(pname, pts, rots, q_seed2)
                    drift2 = max((abs(float(knots_p2[-1][i] - knots_p2[0][i])) for i in p_idx), default=0.0)
                    if drift2 <= drift:
                        knots_p = knots_p2
                        drift = drift2
                # Smoothly distribute any remaining nullspace wrap across the entire cycle
                if drift > 1e-3 and len(knots_p) >= 3:
                    n_seg = len(knots_p) - 1
                    dq_wrap = knots_p[-1] - knots_p[0]
                    closed_knots = [knots_p[0].copy()]
                    for k in range(1, n_seg):
                        q_blend = knots_p[k].copy()
                        frac = k / float(n_seg)
                        for i in p_idx:
                            q_blend[i] = q_blend[i] - frac * dq_wrap[i]
                            if self.tree.act_types[i] != "continuous":
                                q_blend[i] = max(self.tree.act_lower[i], min(self.tree.act_upper[i], q_blend[i]))
                        sr_fix = self.solver.solve_ik(
                            q_blend,
                            [TaskTarget(part=pname, mode="pose", position=pts[k], rotation=rots[k])],
                            q_obs=q_obs,
                            allow_shared_ancestors=False,
                            max_iters=20,
                            pos_tol_m=0.010,
                            restarts=0,
                        )
                        closed_knots.append(sr_fix.q_next.copy() if sr_fix.converged else knots_p[k].copy())
                    closed_knots.append(knots_p[0].copy())
                    knots_p = closed_knots
                else:
                    knots_p[-1] = knots_p[0].copy()
                # Anchor one-time entry directly to the limit-cycle start configuration
                for i in p_idx:
                    q_entry[i] = knots_p[0][i]
            _, dur_p = self._time_sync_joint_path(knots_p, speed=speed, periodic=is_periodic)
            part_knots[pname] = knots_p
            part_durs[pname] = dur_p

        # 3. Parallel one-time entry from current pose straight to the limit-cycle start q_entry
        segments: list[TrajectorySegment] = []
        total_dur = 0.0
        min_clear = float("inf")
        if float(np.max(np.abs(q_entry - q_cur))) > 1e-3:
            entry_samples, entry_dur = self._time_sync_joint_path([q_cur, q_entry], speed=speed, periodic=False)
            try:
                min_clear = min(min_clear, self._check_path_collision(entry_samples, q_obs))
            except PlanError as exc:
                if exc.error_code != "self_collision":
                    raise
                rrt_knots = self._birrt_avoid(q_cur, q_entry, used_indices, q_obs, max_iters=300)
                entry_samples, entry_dur = self._time_sync_joint_path(rrt_knots, speed=speed, periodic=False)
                min_clear = min(min_clear, self._check_path_collision(entry_samples, q_obs))
            segments.append(TrajectorySegment(waypoints=entry_samples, label="tracks_entry", speed=speed))
            total_dur += entry_dur
        loop_start_seg = len(segments)

        # 4. Time-synchronize all tracks to the slowest cycle and merge into whole-body trajectory
        sync_dur = max(part_durs.values())
        part_samples: dict[str, np.ndarray] = {}
        for pname, knots_p in part_knots.items():
            samp_p, _ = self._time_sync_joint_path(
                knots_p, speed=speed, periodic=is_periodic, target_dur_s=sync_dur
            )
            part_samples[pname] = samp_p

        n_frames = min(s.shape[0] for s in part_samples.values())
        q_cycle = np.tile(q_entry, (n_frames, 1))
        for pname, samp_p in part_samples.items():
            for idx in self.tree.parts[pname].act_indices:
                q_cycle[:, idx] = samp_p[:n_frames, idx]

        min_clear = min(min_clear, self._check_path_collision(q_cycle, q_obs))
        segments.append(TrajectorySegment(waypoints=q_cycle, label="tracks_cycle", speed=speed))
        total_dur += sync_dur

        return PlannedTrajectory(
            segments=segments,
            duration_s=total_dur,
            min_clearance_m=min_clear,
            recruited_shared_ancestor=False,
            repeat=int(repeat),
            ping_pong=bool(ping_pong),
            loop_start_seg=loop_start_seg,
        )

    def plan_execute(
        self,
        q_start: np.ndarray,
        *,
        steps: list[Any] | None = None,
        tracks: dict[str, Any] | None = None,
        frame: str = "base",
        repeat: int = 1,
        ping_pong: bool = False,
        speed: float = DEFAULT_SPEED_SCALE,
        q_obs: dict[str, float] | None = None,
    ) -> PlannedTrajectory:
        if tracks is not None:
            if steps:
                raise PlanError("conflicting_arguments", "specify either execute.tracks or execute.steps, not both")
            return self.plan_tracks(
                q_start,
                tracks=tracks,
                frame=frame,
                repeat=repeat,
                ping_pong=ping_pong,
                speed=speed,
                q_obs=q_obs,
            )
        if not isinstance(steps, list) or not steps:
            raise PlanError("empty_steps", "execute requires non-empty steps or tracks")
        if isinstance(repeat, bool) or (int(repeat) != -1 and int(repeat) < 1):
            raise PlanError("invalid_repeat", f"repeat must be -1 (loop) or an integer >= 1 (got {repeat!r})")

        q_cur = np.asarray(q_start, dtype=float).copy()
        segments: list[TrajectorySegment] = []
        total_dur = 0.0
        min_clear = float("inf")
        any_torso = False

        for step_idx, raw_step in enumerate(steps):
            # Explicit sub-sequence loop block: {"type": "loop", "repeat": -1, "ping_pong": false, "steps": [...]}
            # Allows approach moves BEFORE the loop so only the pattern inside `loop.steps` repeats!
            if isinstance(raw_step, dict) and str(raw_step.get("type") or "").strip().lower() == "loop":
                loop_substeps = raw_step.get("steps") or []
                if not isinstance(loop_substeps, list) or not loop_substeps:
                    raise PlanError("empty_steps", f"loop block at step {step_idx} requires non-empty steps")
                sub_rep = raw_step.get("repeat", -1)
                if isinstance(sub_rep, bool) or (int(sub_rep) != -1 and int(sub_rep) < 1):
                    raise PlanError("invalid_repeat", f"loop repeat must be -1 or >= 1 (got {sub_rep!r})")
                sub_pp = bool(raw_step.get("ping_pong", ping_pong))
                sub_speed = _opt_float(raw_step.get("speed"), speed, "loop.speed")
                sub_plan = self.plan_execute(
                    q_cur,
                    steps=loop_substeps,
                    frame=str(raw_step.get("frame", frame)),
                    repeat=int(sub_rep),
                    ping_pong=sub_pp,
                    speed=sub_speed,
                    q_obs=q_obs,
                )
                if int(sub_rep) == -1:
                    if step_idx != len(steps) - 1:
                        raise PlanError("unreachable_steps_after_loop", "infinite loop (repeat=-1) must be the last step")
                    prefix_count = len(segments)
                    for seg in sub_plan.segments:
                        if seg.waypoints.shape[0] > 0:
                            segments.append(seg)
                            q_cur = seg.waypoints[-1].copy()
                    total_dur += sub_plan.duration_s
                    min_clear = min(min_clear, sub_plan.min_clearance_m)
                    any_torso = any_torso or sub_plan.recruited_shared_ancestor
                    return PlannedTrajectory(
                        segments=segments,
                        duration_s=total_dur,
                        min_clearance_m=min_clear,
                        recruited_shared_ancestor=any_torso,
                        repeat=-1,
                        ping_pong=sub_pp,
                        loop_start_seg=prefix_count + sub_plan.loop_start_seg,
                    )
                # Finite repeat loop block: unroll sub_rep cycles seamlessly
                for _ in range(int(sub_rep)):
                    for seg in sub_plan.segments:
                        if seg.waypoints.shape[0] > 0:
                            segments.append(seg)
                            q_cur = seg.waypoints[-1].copy()
                    if sub_pp:
                        for seg in reversed(sub_plan.segments):
                            if seg.waypoints.shape[0] > 0:
                                rev = TrajectorySegment(waypoints=seg.waypoints[::-1].copy(), stop_on_contact=seg.stop_on_contact, label=seg.label, speed=seg.speed)
                                segments.append(rev)
                                q_cur = rev.waypoints[-1].copy()
                total_dur += sub_plan.duration_s * int(sub_rep) * (2 if sub_pp else 1)
                min_clear = min(min_clear, sub_plan.min_clearance_m)
                any_torso = any_torso or sub_plan.recruited_shared_ancestor
                continue

            # Parallel group: either [stepA, stepB] or {"parallel": [stepA, stepB], "lock_relative_pose": true}
            try:
                if isinstance(raw_step, list) or (isinstance(raw_step, dict) and "parallel" in raw_step):
                    if isinstance(raw_step, list):
                        sub_steps = raw_step
                        lock_rel = False
                        step_speed = speed
                    else:
                        sub_steps = raw_step.get("parallel") or []
                        lock_rel = bool(raw_step.get("lock_relative_pose", False))
                        step_speed = _opt_float(raw_step.get("speed"), speed, "parallel.speed")
                    seg_plan = self._plan_parallel_group(
                        q_cur,
                        sub_steps,
                        lock_relative_pose=lock_rel,
                        default_speed=step_speed,
                        default_frame=str(raw_step.get("frame", frame)) if isinstance(raw_step, dict) else frame,
                        q_obs=q_obs,
                    )
                elif isinstance(raw_step, dict):
                    step_speed = _opt_float(raw_step.get("speed"), speed, "step.speed")
                    seg_plan = self._plan_single_step(
                        q_cur,
                        raw_step,
                        default_speed=step_speed,
                        default_frame=frame,
                        q_obs=q_obs,
                    )
                else:
                    raise PlanError("invalid_step", f"step {step_idx} must be a dict or parallel list")
            except PlanError as exc:
                if "failed_step_index" not in exc.details:
                    exc.details["failed_step_index"] = step_idx
                    if isinstance(raw_step, dict) and "position" in raw_step:
                        exc.details["failed_step_target"] = raw_step.get("position")
                    exc.message = f"step {step_idx}: {exc.message}"
                raise

            for seg in seg_plan.segments:
                if seg.waypoints.shape[0] > 0:
                    if seg.speed is None:
                        seg.speed = step_speed
                    segments.append(seg)
                    q_cur = seg.waypoints[-1].copy()
            total_dur += seg_plan.duration_s
            min_clear = min(min_clear, seg_plan.min_clearance_m)
            any_torso = any_torso or seg_plan.recruited_shared_ancestor

        # Ensure C0-continuous loop wrap and merge consecutive motion segments so multi-step
        # trajectories and repeat=-1 loops run continuously without stop-and-go pauses between edges.
        def _merge_run(run: list[TrajectorySegment], *, is_periodic: bool) -> tuple[TrajectorySegment, float, float]:
            merged_knots: list[np.ndarray] = []
            for seg in run:
                pts = seg.waypoints
                n_p = pts.shape[0]
                if n_p == 0:
                    continue
                # Subsample ~12 knots per segment to preserve geometry while removing per-segment S-curve stops
                stride = max(1, n_p // 12)
                indices = list(range(0, n_p, stride))
                if indices[-1] != n_p - 1:
                    indices.append(n_p - 1)
                for idx_k in indices:
                    q_k = pts[idx_k]
                    if not merged_knots or float(np.max(np.abs(q_k - merged_knots[-1]))) > 1e-4:
                        merged_knots.append(q_k.copy())
            if is_periodic and len(merged_knots) >= 2 and float(np.max(np.abs(merged_knots[-1] - merged_knots[0]))) > 1e-4:
                merged_knots.append(merged_knots[0].copy())
            run_speed = min((s.speed for s in run if s.speed is not None), default=speed)
            samples, dur = self._time_sync_joint_path(
                merged_knots,
                speed=run_speed,
                blend_radius_m=0.02,
                periodic=is_periodic,
            )
            # Re-check the subsampled/blended trajectory conservatively with _check_path_collision.
            clear = self._check_path_collision(samples, q_obs)
            return TrajectorySegment(waypoints=samples, label="loop_periodic" if is_periodic else "blended", speed=run_speed), dur, clear

        loop_start_seg = 0
        if int(repeat) != 1 and not ping_pong and segments:
            q_end = segments[-1].waypoints[-1]
            loop_body = segments[loop_start_seg:]
            can_merge_loop = len(loop_body) >= 2 and all(
                not s.stop_on_contact and s.label != "wait" for s in loop_body
            )
            if can_merge_loop:
                merged_seg, merged_dur, merged_clear = _merge_run(loop_body, is_periodic=True)
                prefix = segments[:loop_start_seg]
                segments = prefix + [merged_seg]
                total_dur = sum(s.waypoints.shape[0] / self.control_hz for s in prefix) + merged_dur
                min_clear = min(min_clear, merged_clear)
            else:
                q_loop_start = segments[loop_start_seg].waypoints[0]
                if float(np.max(np.abs(q_end - q_loop_start))) > 0.03:
                    close_samples, close_dur = self._time_sync_joint_path([q_end.copy(), q_loop_start.copy()], speed=speed)
                    close_clear = self._check_path_collision(close_samples, q_obs)
                    segments.append(TrajectorySegment(waypoints=close_samples, label="loop_close", speed=speed))
                    total_dur += close_dur
                    min_clear = min(min_clear, close_clear)
        elif len(segments) >= 2:
            # Merge contiguous non-wait, non-stop_on_contact runs into one smooth S-curve trajectory
            new_segments: list[TrajectorySegment] = []
            run: list[TrajectorySegment] = []

            def _flush_run() -> None:
                nonlocal min_clear
                if len(run) >= 2:
                    mseg, _, mclear = _merge_run(run, is_periodic=False)
                    new_segments.append(mseg)
                    min_clear = min(min_clear, mclear)
                else:
                    new_segments.extend(run)
                run.clear()

            for seg in segments:
                if not seg.stop_on_contact and seg.label != "wait":
                    if run and seg.speed is not None and run[-1].speed is not None and abs(seg.speed - run[-1].speed) > 1e-3:
                        _flush_run()
                    run.append(seg)
                else:
                    _flush_run()
                    new_segments.append(seg)
            _flush_run()
            segments = new_segments
            total_dur = sum(s.waypoints.shape[0] / self.control_hz for s in segments)

        return PlannedTrajectory(
            segments=segments,
            duration_s=total_dur,
            min_clearance_m=min_clear,
            recruited_shared_ancestor=any_torso,
            repeat=int(repeat),
            ping_pong=bool(ping_pong),
            loop_start_seg=loop_start_seg,
        )

    def _plan_look_at(
        self,
        q_cur: np.ndarray,
        *,
        part: str,
        position: Iterable[float],
        frame: str = "base",
        speed: float = 0.5,
        stop_on_contact: bool = False,
        q_obs: dict[str, float] | None = None,
    ) -> PlannedTrajectory:
        if part not in self.tree.parts:
            raise PlanError("unknown_part", f"unknown part {part!r}")
        step_frame = str(frame or "base").strip()
        fk_cur = self.tree.forward_kinematics(q_cur, q_obs)
        p_cur_head, R_cur_head = self.tree.part_pose(part, fk_cur)
        target_m, _, _ = self.frames.transform_pose_to_base(
            step_frame,
            [float(x) for x in np.asarray(position, dtype=float).reshape(3)],
            None,
            current_pos=p_cur_head,
            current_R=R_cur_head,
        )
        sr = self.solver.solve_ik(
            q_cur, [TaskTarget(part=part, mode="look_at", position=target_m)], q_obs=q_obs, allow_shared_ancestors=False
        )
        clamped_gaze = False
        if not sr.converged:
            # If target is in the forward hemisphere (<75 deg residual), look as far as joint limits allow
            # (e.g. "look up" at the ceiling) instead of refusing to move; reject targets behind the robot.
            if sr.feasible and sr.max_rot_err_rad < math.radians(75.0):
                clamped_gaze = True
            else:
                raise PlanError(
                    "out_of_reach",
                    f"look_at target unreachable for part {part!r} (rot_err={sr.max_rot_err_rad:.3f} rad)",
                    part=part,
                    hint="target lies behind the part's gaze hemisphere; turn base/torso first",
                )
        samples, dur = self._time_sync_joint_path([q_cur.copy(), sr.q_next], speed=speed)
        min_clear = self._check_path_collision(samples, q_obs)
        meta = {"clamped_to_gaze_limit": True, "gaze_residual_rad": round(sr.max_rot_err_rad, 3)} if clamped_gaze else {}
        return PlannedTrajectory(
            segments=[TrajectorySegment(waypoints=samples, stop_on_contact=stop_on_contact, label=f"look_at:{part}", speed=speed)],
            duration_s=dur,
            min_clearance_m=min_clear,
            meta=meta,
        )

    def _plan_single_step(
        self,
        q_cur: np.ndarray,
        step: dict[str, Any],
        *,
        default_speed: float,
        default_frame: str = "base",
        q_obs: dict[str, float] | None,
    ) -> PlannedTrajectory:
        stype = str(step.get("type") or "").strip().lower()
        step_speed = _opt_float(step.get("speed"), default_speed, "step.speed")
        raw_soc = step.get("stop_on_contact", False)
        if isinstance(raw_soc, str):
            step_soc = raw_soc.strip().lower() in ("true", "1", "yes", "on")
        else:
            step_soc = bool(raw_soc)
        if stype == "wait":
            raw_dur = step.get("duration_s") if step.get("duration_s") is not None else step.get("duration")
            dur = max(0.0, _opt_float(raw_dur, 0.0, "wait.duration_s"))
            n = max(1, int(math.ceil(dur * self.control_hz)))
            pts = np.repeat(q_cur.reshape(1, -1), n, axis=0)
            return PlannedTrajectory(segments=[TrajectorySegment(waypoints=pts, label="wait")], duration_s=dur)
        if stype == "move":
            if not step.get("part"):
                raise PlanError(
                    "missing_field",
                    "move step requires 'part'",
                    template={"type": "move", "part": "<part>", "frame": "base", "position": [0.4, -0.2, 1.0]},
                )
            return self.plan_move(
                q_cur,
                part=str(step["part"]),
                frame=str(step.get("frame", default_frame)),
                position=step.get("position"),
                quat_xyzw=step.get("quat_xyzw"),
                elbow_position=step.get("elbow_position"),
                motion=str(step.get("motion", "auto")),
                speed=step_speed,
                stop_on_contact=step_soc,
                q_obs=q_obs,
            )
        if stype == "movej":
            if not step.get("part") or step.get("target") is None:
                raise PlanError(
                    "missing_field",
                    "movej step requires 'part' and 'target'",
                    template={"type": "movej", "part": "<part>", "mode": "absolute", "target": {"<joint>": 0.0}},
                )
            plan = self.plan_movej(
                q_cur,
                part=str(step["part"]),
                target=step["target"],
                mode=str(step.get("mode", "absolute")),
                speed=step_speed,
                q_obs=q_obs,
            )
            if step_soc:
                for seg in plan.segments:
                    seg.stop_on_contact = True
            return plan
        if stype == "arc":
            if not step.get("part") or step.get("center") is None:
                raise PlanError(
                    "missing_field",
                    "arc step requires 'part' and 'center' (plus optional radius, plane, angle_deg, pitch_m)",
                    template={"type": "arc", "part": "<part>", "frame": "base", "center": [0.4, -0.2, 1.0], "radius": 0.1, "plane": "yz", "angle_deg": 360},
                )
            plan = self.plan_arc(
                q_cur,
                part=str(step["part"]),
                center=step["center"],
                radius=_opt_float(step.get("radius"), None, "arc.radius"),
                plane=str(step.get("plane", "yz")),
                angle_deg=_opt_float(step.get("angle_deg"), 360.0, "arc.angle_deg"),
                pitch_m=_opt_float(step.get("pitch_m"), 0.0, "arc.pitch_m"),
                frame=str(step.get("frame", default_frame)),
                speed=step_speed,
                q_obs=q_obs,
            )
            if step_soc:
                for seg in plan.segments:
                    seg.stop_on_contact = True
            return plan
        if stype == "spline":
            if not step.get("part") or not step.get("waypoints"):
                raise PlanError(
                    "missing_field",
                    "spline step requires 'part' and non-empty 'waypoints'",
                    template={"type": "spline", "part": "<part>", "frame": "base", "waypoints": [[0.4, -0.2, 1.0], [0.45, -0.1, 1.05]]},
                )
            plan = self.plan_spline(
                q_cur,
                part=str(step["part"]),
                waypoints=list(step["waypoints"]),
                frame=str(step.get("frame", default_frame)),
                speed=step_speed,
                q_obs=q_obs,
            )
            if step_soc:
                for seg in plan.segments:
                    seg.stop_on_contact = True
            return plan
        if stype == "aperture":
            if not step.get("part") or step.get("value") is None:
                raise PlanError(
                    "missing_field",
                    "aperture step requires 'part' and numeric 'value'",
                    template={"type": "aperture", "part": "<aperture_part>", "value": 0.5},
                )
            part = str(step["part"])
            if part not in self.tree.parts:
                raise PlanError("unknown_part", f"unknown part {part!r}")
            val = float(step["value"])
            q_goal = q_cur.copy()
            for idx in self.tree.parts[part].act_indices:
                q_goal[idx] = max(self.tree.act_lower[idx], min(self.tree.act_upper[idx], val))
            samples, dur = self._time_sync_joint_path([q_cur.copy(), q_goal], speed=step_speed)
            min_clear = self._check_path_collision(samples, q_obs)
            return PlannedTrajectory(
                segments=[TrajectorySegment(waypoints=samples, stop_on_contact=step_soc, label=f"aperture:{part}", speed=step_speed)],
                duration_s=dur,
                min_clearance_m=min_clear,
            )
        raise PlanError(
            "unknown_step_type",
            f"unsupported step type {stype!r}; each step dict must set 'type' to move|movej|arc|spline|wait|aperture",
            example={"type": "move", "part": "right_arm", "frame": "base", "position": [0.4, -0.2, 1.0]},
        )

    def _plan_parallel_group(
        self,
        q_cur: np.ndarray,
        sub_steps: list[dict[str, Any]],
        *,
        lock_relative_pose: bool,
        default_speed: float,
        default_frame: str = "base",
        q_obs: dict[str, float] | None,
    ) -> PlannedTrajectory:
        if not sub_steps:
            raise PlanError("empty_parallel", "parallel step group cannot be empty")
        fk0 = self.tree.forward_kinematics(q_cur, q_obs)

        # Build joint coupled targets across all sub-steps in this parallel group
        tasks: list[TaskTarget] = []
        starts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        goals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
        elbow_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        arc_specs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray]] = {}
        joint_interp: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        pose_parts: list[str] = []

        for sub in sub_steps:
            stype = str(sub.get("type") or "").strip().lower()
            pname = str(sub.get("part") or "")
            if pname not in self.tree.parts:
                raise PlanError("unknown_part", f"unknown part {pname!r} in parallel group")
            if stype == "move":
                pspec = self.tree.parts[pname]
                p0, R0 = self.tree.part_pose(pname, fk0)
                if pspec.task_kind == "look_at":
                    raw_t = sub.get("position")
                    if raw_t is None:
                        raise PlanError("missing_target", f"parallel move on look_at part {pname!r} requires position")
                    t_m, _, _ = self.frames.transform_pose_to_base(
                        str(sub.get("frame", default_frame)),
                        [float(x) for x in np.asarray(raw_t, dtype=float).reshape(3)],
                        None,
                        current_pos=p0,
                        current_R=R0,
                    )
                    tasks.append(TaskTarget(part=pname, mode="look_at", position=t_m))
                else:
                    sub_frame = str(sub.get("frame", default_frame))
                    p_des, p_mask, R_des = self.frames.transform_pose_to_base(
                        sub_frame, sub.get("position"), sub.get("quat_xyzw"), current_pos=p0, current_R=R0
                    )
                    p_eb0, p_eb_des = self._parse_elbow_position(
                        sub_frame, sub.get("elbow_position"), part=pname, fk0=fk0, current_R=R0
                    )
                    if p_eb0 is not None and p_eb_des is not None:
                        elbow_pairs[pname] = (p_eb0, p_eb_des)
                    if pspec.task_kind == "pose":
                        axis_names = ("x", "y", "z")
                        for ax_i in range(3):
                            if p_mask[ax_i] and axis_names[ax_i] not in pspec.controllable_axes:
                                if abs(float(p_des[ax_i] - p0[ax_i])) > 0.01:
                                    raise PlanError(
                                        "uncontrollable_axis",
                                        f"part {pname!r} cannot control axis {axis_names[ax_i]!r} (controllable_axes={list(pspec.controllable_axes)})",
                                        part=pname,
                                        controllable_axes=list(pspec.controllable_axes),
                                        hint=f"pass null for uncontrollable axes, e.g. position=[null, null, {p_des[2]:.3f}]",
                                    )
                    starts[pname] = (p0, R0)
                    goals[pname] = (p_des, p_mask, R_des)
                    pose_parts.append(pname)
                    tasks.append(
                        TaskTarget(
                            part=pname,
                            mode="pose",
                            position=p_des,
                            pos_mask=p_mask,
                            rotation=R_des,
                            elbow_position=p_eb_des,
                        )
                    )
            elif stype == "arc":
                p0, R0 = self.tree.part_pose(pname, fk0)
                arc_obj = sub.get("arc") if isinstance(sub.get("arc"), dict) else sub
                arc_tpl = {
                    "type": "arc",
                    "part": pname,
                    "frame": "base",
                    "center": [round(float(v), 3) for v in p0],
                    "radius": 0.08,
                    "plane": "yz",
                    "angle_deg": 360,
                }
                raw_c = arc_obj.get("center")
                if raw_c is None:
                    raise PlanError(
                        "missing_field",
                        f"parallel arc for {pname!r} requires center=[x,y,z] and radius>0",
                        template=arc_tpl,
                    )
                c_b, _, _ = self.frames.transform_pose_to_base(str(sub.get("frame", default_frame)), raw_c, None, current_pos=p0, current_R=R0)
                raw_r = arc_obj.get("radius", arc_obj.get("radius_m"))
                if raw_r is None or isinstance(raw_r, (bool, list, dict)):
                    raise PlanError(
                        "invalid_radius",
                        f"parallel arc for {pname!r} requires positive scalar radius (m)",
                        template=arc_tpl,
                    )
                radius = float(raw_r)
                if not math.isfinite(radius) or radius <= 1e-4:
                    raise PlanError(
                        "invalid_radius",
                        f"parallel arc radius must be > 0 (got {radius})",
                        template=arc_tpl,
                    )
                plane = str(arc_obj.get("plane", sub.get("plane", "yz"))).lower()
                if plane == "xy":
                    u_ax, v_ax, n_ax = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
                elif plane == "xz":
                    u_ax, v_ax, n_ax = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
                else:
                    u_ax, v_ax, n_ax = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
                rel0 = p0 - c_b
                theta0 = math.atan2(float(np.dot(rel0, v_ax)), float(np.dot(rel0, u_ax)))
                raw_ang = arc_obj.get("angle_deg", sub.get("angle_deg", 360.0))
                raw_pitch = arc_obj.get("pitch_m", sub.get("pitch_m", 0.0))
                if isinstance(raw_ang, (bool, list, dict)) or isinstance(raw_pitch, (bool, list, dict)):
                    raise PlanError(
                        "invalid_argument",
                        f"parallel arc angle_deg and pitch_m must be scalar numbers",
                        template=arc_tpl,
                    )
                ang_rad = math.radians(float(raw_ang))
                pitch_m = float(raw_pitch)
                p_end = c_b + radius * (math.cos(theta0 + ang_rad) * u_ax + math.sin(theta0 + ang_rad) * v_ax) + pitch_m * n_ax
                arc_specs[pname] = (c_b, u_ax, v_ax, radius, theta0, ang_rad, pitch_m * n_ax)
                starts[pname] = (p0, R0)
                pose_parts.append(pname)
                tasks.append(TaskTarget(part=pname, mode="pose", position=p_end))
            elif stype == "movej":
                if sub.get("target") is None:
                    raise PlanError(
                        "missing_field",
                        f"parallel movej step for {pname!r} requires 'target'",
                        template={"type": "movej", "part": pname, "mode": "absolute", "target": {"<joint>": 0.0}},
                    )
                q_jgoal, _ = self._resolve_movej_goal(
                    q_cur,
                    part=pname,
                    target=sub["target"],
                    mode=str(sub.get("mode", "absolute")),
                )
                p_idx = list(self.tree.parts[pname].act_indices)
                q_s_part = np.array([q_cur[i] for i in p_idx], dtype=float)
                q_g_part = np.array([q_jgoal[i] for i in p_idx], dtype=float)
                j_mask = np.ones(len(p_idx), dtype=bool)
                joint_interp[pname] = (q_s_part, q_g_part, j_mask)
                tasks.append(TaskTarget(part=pname, mode="joint", joint_values=q_g_part, joint_mask=j_mask))
            elif stype == "aperture":
                if sub.get("value") is None:
                    raise PlanError(
                        "missing_field",
                        f"parallel aperture step for {pname!r} requires numeric 'value'",
                        template={"type": "aperture", "part": pname, "value": 0.5},
                    )
                tasks.append(TaskTarget(part=pname, mode="aperture", aperture_value=float(sub["value"])))
            else:
                raise PlanError("unsupported_parallel_step", f"parallel step type {stype!r} not supported in coupled group")

        lock_pair = None
        if lock_relative_pose and len(pose_parts) >= 2:
            pa, pb = pose_parts[0], pose_parts[1]
            p_a0, R_a0 = starts[pa]
            p_b0, R_b0 = starts[pb]
            rel_p = R_b0.T @ (p_a0 - p_b0)
            rel_R = R_b0.T @ R_a0
            lock_pair = (pa, pb, rel_p, rel_R)

        # Fast end-goal reachability precheck so obviously unreachable parallel targets fail in <1s
        # instead of burning through 12 Cartesian waypoints first.
        has_look_at_only_clamped = False
        sr_goal_pre: Any = None
        def _parallel_fail_details(q_ref: np.ndarray) -> dict[str, Any]:
            det: dict[str, Any] = {}
            fk_ref = self.tree.forward_kinematics(q_ref, q_obs)
            per_part: dict[str, float] = {}
            reached_parts: dict[str, list[float]] = {}
            pose_pts: list[tuple[str, np.ndarray]] = []
            for t in tasks:
                if t.mode == "pose" and t.part in goals:
                    p_act, _ = self.tree.part_pose(t.part, fk_ref)
                    p_des, p_mask, _ = goals[t.part]
                    err_v = (p_des - p_act) * p_mask.astype(float)
                    per_part[t.part] = round(float(np.linalg.norm(err_v)), 4)
                    reached_parts[t.part] = [round(float(v), 4) for v in p_act]
                    pose_pts.append((t.part, p_des))
            if per_part:
                det["part_errors_m"] = per_part
            if reached_parts:
                det["reached_positions_m"] = reached_parts
            block_col = self._blocking_collision_info(fk_ref)
            if block_col is not None:
                det["blocking_collision"] = block_col
            for i_a in range(len(pose_pts)):
                for i_b in range(i_a + 1, len(pose_pts)):
                    pa, va = pose_pts[i_a]
                    pb, vb = pose_pts[i_b]
                    sep = float(np.linalg.norm(va - vb))
                    if sep < 0.12:
                        det["collision_hint"] = (
                            f"targets for {pa} and {pb} are only {sep * 100:.1f} cm apart; "
                            "increase separation to avoid self-collision"
                        )
                        break
            return det

        if not arc_specs:
            sr_goal_pre = self.solver.solve_ik(
                q_cur,
                tasks,
                q_obs=q_obs,
                allow_shared_ancestors=False,
                max_iters=80,
                pos_tol_m=0.010,
                restarts=1,
                time_budget_s=0.8,
            )
            has_look_at_only_clamped = (
                not sr_goal_pre.converged
                and sr_goal_pre.feasible
                and sr_goal_pre.max_pos_err_m < 0.015
                and any(t.mode == "look_at" for t in tasks)
                and sr_goal_pre.max_rot_err_rad < math.radians(75.0)
            )
            if not sr_goal_pre.converged and not has_look_at_only_clamped:
                raise PlanError(
                    "parallel_ik_failed",
                    f"parallel goal unreachable (pos_err={sr_goal_pre.max_pos_err_m:.4f} m, rot_err={sr_goal_pre.max_rot_err_rad:.3f} rad)",
                    **_parallel_fail_details(sr_goal_pre.q_next),
                )

        # Interpolate synchronously so bimanual relative pose / arcs hold throughout the path
        n_steps = 16 if arc_specs else 12
        knots = [q_cur.copy()]
        q_iter = q_cur.copy()
        any_torso = False
        cartesian_ok = True
        fail_msg = ""
        for s in range(1, n_steps + 1):
            a = s / float(n_steps)
            step_tasks: list[TaskTarget] = []
            for t in tasks:
                if t.mode == "pose" and t.part in arc_specs:
                    c_b, u_ax, v_ax, radius, theta0, ang_rad, pitch_vec = arc_specs[t.part]
                    th = theta0 + a * ang_rad
                    p_mid = c_b + radius * (math.cos(th) * u_ax + math.sin(th) * v_ax) + a * pitch_vec
                    step_tasks.append(TaskTarget(part=t.part, mode="pose", position=p_mid))
                elif t.mode == "pose" and t.part in starts:
                    p0, R0 = starts[t.part]
                    p_des, p_mask, R_des = goals[t.part]
                    p_mid = (1.0 - a) * p0 + a * p_des
                    R_mid = _slerp(R0, R_des, a) if R_des is not None else None
                    eb_mid = (
                        (1.0 - a) * elbow_pairs[t.part][0] + a * elbow_pairs[t.part][1]
                        if t.part in elbow_pairs
                        else None
                    )
                    step_tasks.append(
                        TaskTarget(
                            part=t.part,
                            mode="pose",
                            position=p_mid,
                            pos_mask=p_mask,
                            rotation=R_mid,
                            elbow_position=eb_mid,
                        )
                    )
                elif t.mode == "joint" and t.part in joint_interp:
                    qs_p, qg_p, jm_p = joint_interp[t.part]
                    step_tasks.append(TaskTarget(part=t.part, mode="joint", joint_values=(1.0 - a) * qs_p + a * qg_p, joint_mask=jm_p))
                else:
                    step_tasks.append(t)
            sr = self.solver.solve_ik(
                q_iter,
                step_tasks,
                q_obs=q_obs,
                allow_shared_ancestors=False,
                max_iters=60,
                pos_tol_m=0.010,
                lock_relative_pair=lock_pair,
                restarts=0,
            )
            tol_ok = (
                sr.converged
                or (s < n_steps and sr.max_pos_err_m < 0.015 and sr.max_rot_err_rad < 0.08)
                or (
                    sr.feasible
                    and sr.max_pos_err_m < 0.015
                    and any(t.mode == "look_at" for t in tasks)
                    and sr.max_rot_err_rad < math.radians(75.0)
                )
            )
            if not tol_ok:
                cartesian_ok = False
                fail_msg = f"coupled parallel step failed at {s}/{n_steps} (pos_err={sr.max_pos_err_m:.4f} m, rot_err={sr.max_rot_err_rad:.3f} rad)"
                break
            q_iter = sr.q_next
            any_torso = any_torso or sr.recruited_shared_ancestor
            knots.append(q_iter.copy())

        if not cartesian_ok:
            # When relative pose is not locked and no arc is requested, fall back to coupled joint-space
            # interpolation (matching single-arm plan_move auto fallback, e.g. lifting from straight-arm zero).
            if lock_relative_pose or arc_specs:
                raise PlanError("parallel_ik_failed", fail_msg, **_parallel_fail_details(q_iter))
            sr_goal = sr_goal_pre if sr_goal_pre is not None else self.solver.solve_ik(
                q_cur, tasks, q_obs=q_obs, allow_shared_ancestors=False, max_iters=80, pos_tol_m=0.010, restarts=2
            )
            if not sr_goal.converged and not has_look_at_only_clamped:
                raise PlanError(
                    "parallel_ik_failed",
                    f"{fail_msg}; joint-space fallback also unreachable (pos_err={sr_goal.max_pos_err_m:.4f} m, rot_err={sr_goal.max_rot_err_rad:.3f} rad)",
                    **_parallel_fail_details(sr_goal.q_next),
                )
            knots = [q_cur.copy(), sr_goal.q_next]
            any_torso = sr_goal.recruited_shared_ancestor

        samples, dur = self._time_sync_joint_path(knots, speed=default_speed)
        min_clear = self._check_path_collision(samples, q_obs)
        any_soc = any(bool(sub.get("stop_on_contact", False)) for sub in sub_steps)
        par_speed = min(
            (_opt_float(sub.get("speed"), default_speed, "parallel.speed") for sub in sub_steps),
            default=default_speed,
        )
        return PlannedTrajectory(
            segments=[TrajectorySegment(waypoints=samples, stop_on_contact=any_soc, label="parallel", speed=par_speed)],
            duration_s=dur,
            min_clearance_m=min_clear,
            recruited_shared_ancestor=any_torso,
        )
