"""Whole-Body Task-Space QP Solver (Pink / Mink paradigm, pure NumPy).

Solves velocity-level inverse kinematics in dimensionally normalized joint
space (commensurable across ``m/s`` prismatic rails, ``rad/s`` revolute chains,
and ``ratio/s`` grippers):

    min_{qd}  sum_k w_k || J_k(q) qd - v_k_des ||^2
            + lambda || qd ||^2_{W_tilde}
            + k_post || qd - k_n (q_nom - q) ||^2
    s.t.      qd_lo <= qd <= qd_hi        (joint limits, velocity limits, locked axes, assist_scope)
              A_ineq qd >= b_ineq         (CBF collision barriers, CoM support polygon)

Supports:
- ``pose`` (3D/6D with arbitrary ``null`` axis masks)
- ``velocity`` (6D twist)
- ``delta`` (6D pose increment)
- ``look_at`` (2D head gaze tracking)
- ``aperture`` (1D gripper scalar)
- ``joint`` (direct joint-space streaming)
- ``lock_relative_pose`` (high-weight bimanual relative transform constraint J_L - J_R)
- Conditional torso upright constraint (auto-skipped for vertical prismatic rails)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Iterable

import numpy as np

from .collision import CollisionChecker
from .kinematics import KinematicTree, rotation_error_vec, shortest_angular_diff


@dataclass
class TaskTarget:
    part: str
    mode: str  # pose | velocity | delta | look_at | aperture | joint
    position: np.ndarray | None = None
    pos_mask: np.ndarray | None = None  # 3-bool mask
    rotation: np.ndarray | None = None  # 3x3 target R
    linear_vel: np.ndarray | None = None
    angular_vel: np.ndarray | None = None
    aperture_value: float | None = None
    joint_values: np.ndarray | None = None
    joint_mask: np.ndarray | None = None
    elbow_position: np.ndarray | None = None


@dataclass
class QPSolveResult:
    qd: np.ndarray
    q_next: np.ndarray
    converged: bool
    max_pos_err_m: float
    max_rot_err_rad: float
    min_clearance_m: float
    recruited_shared_ancestor: bool
    feasible: bool = True


def _solve_box_ineq_qp(
    H: np.ndarray,
    g: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    A_ineq: np.ndarray | None = None,
    b_ineq: np.ndarray | None = None,
    *,
    max_iters: int = 40,
) -> tuple[np.ndarray, bool]:
    """Hard-constraint convex QP solver for small (<=40 DoF) box+inequality QPs.

    Minimizes 0.5 x^T H x + g^T x s.t. lb <= x <= ub, A_ineq x >= b_ineq.
    Returns ``(x, feasible)``. Never silently returns a constraint-violating
    solution as feasible: if constraints cannot be satisfied within tolerance
    (1e-3), returns ``(zeros, False)`` so callers fail closed.
    """
    n = H.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float), True

    free = (ub - lb) > 1e-12
    x_fixed = np.clip(np.zeros(n, dtype=float), lb, ub)
    if not np.any(free):
        in_ineq = True
        if A_ineq is not None and A_ineq.shape[0] > 0:
            in_ineq = bool(np.all(A_ineq @ x_fixed >= b_ineq - 1e-3))
        return x_fixed, in_ineq

    H_reg = 0.5 * (H + H.T) + 1e-9 * np.eye(n, dtype=float)
    idx = np.where(free)[0]

    # Fast path: exact unconstrained solve on free variables
    try:
        x_free = np.linalg.solve(H_reg[np.ix_(idx, idx)], -g[idx])
        x_try = x_fixed.copy()
        x_try[idx] = x_free
        in_box = bool(np.all(x_try[idx] >= lb[idx] - 1e-9) and np.all(x_try[idx] <= ub[idx] + 1e-9))
        in_ineq = True
        if A_ineq is not None and A_ineq.shape[0] > 0:
            in_ineq = bool(np.all(A_ineq @ x_try >= b_ineq - 1e-6))
        if in_box and in_ineq:
            return np.clip(x_try, lb, ub), True
    except np.linalg.LinAlgError:
        pass

    # Unified KKT active-set over BOTH linear inequalities AND box bounds on free vars.
    # For n <= 40, this takes ~3-8 small NumPy solves (<0.15 ms on Jetson) instead of
    # thousands of scalar Python coordinate-descent iterations.
    has_ineq = A_ineq is not None and A_ineq.shape[0] > 0
    m = A_ineq.shape[0] if has_ineq else 0
    n_f = len(idx)
    H_ff = H_reg[np.ix_(idx, idx)]
    g_f = g[idx]

    # Stack all constraints as C @ xf >= d: [A_f; I; -I] >= [b_f; lb_f; -ub_f]
    I_f = np.eye(n_f, dtype=float)
    C_blocks = [I_f, -I_f]
    d_blocks = [lb[idx], -ub[idx]]
    if has_ineq:
        A_f = A_ineq[:, idx]
        b_f = b_ineq - A_ineq @ x_fixed + A_f @ x_fixed[idx]
        C_blocks.insert(0, A_f)
        d_blocks.insert(0, b_f)
    C_all = np.vstack(C_blocks)
    d_all = np.concatenate(d_blocks)

    act: list[int] = []
    x_k = x_fixed.copy()
    kkt_solved = False
    for _ in range(min(3 * (n_f + m) + 6, 48)):
        try:
            if not act:
                xf = np.linalg.solve(H_ff, -g_f)
                mu = np.zeros(0, dtype=float)
            else:
                C_a = C_all[act]
                d_a = d_all[act]
                k = len(act)
                KKT = np.block([[H_ff, -C_a.T], [C_a, np.zeros((k, k), dtype=float)]])
                rhs = np.concatenate([-g_f, d_a])
                sol = np.linalg.solve(KKT, rhs)
                xf = sol[:n_f]
                mu = sol[n_f:]
        except np.linalg.LinAlgError:
            break
        viol = d_all - C_all @ xf
        worst = int(np.argmax(viol))
        if viol[worst] > 1e-5:
            if worst not in act:
                act.append(worst)
                continue
            break
        if len(mu) > 0 and float(np.min(mu)) < -1e-6:
            act.pop(int(np.argmin(mu)))
            continue
        x_k[idx] = xf
        kkt_solved = True
        break

    if kkt_solved and np.all(np.isfinite(x_k)):
        x_out = np.clip(x_k, lb, ub)
        if not has_ineq or float(np.max(b_ineq - A_ineq @ x_out)) <= 1e-3:
            return x_out, True

    # Fallback: compact projected ALM (only when KKT hits linearly dependent active constraints)
    lam = np.zeros(m, dtype=float)
    rho = 100.0
    x = x_fixed.copy()
    for _outer in range(8 if has_ineq else 1):
        H_eff = H_reg.copy()
        g_eff = g.copy()
        if has_ineq:
            viol = b_ineq - A_ineq @ x
            active = (viol > 0.0) | (lam > 0.0)
            if np.any(active):
                A_act = A_ineq[active]
                b_act = b_ineq[active]
                l_act = lam[active]
                H_eff += rho * (A_act.T @ A_act)
                g_eff -= A_act.T @ (l_act + rho * b_act)

        diag = np.maximum(np.diag(H_eff), 1e-9)
        for _ in range(min(max_iters, 20)):
            max_step = 0.0
            for i in idx:
                r_i = float(np.dot(H_eff[i, :], x) + g_eff[i])
                x_new = max(lb[i], min(ub[i], x[i] - r_i / diag[i]))
                delta = abs(x_new - x[i])
                if delta > max_step:
                    max_step = delta
                x[i] = x_new
            if max_step < 1e-6:
                break

        if has_ineq:
            viol = b_ineq - A_ineq @ x
            if float(np.max(viol)) <= 1e-3:
                return np.clip(x, lb, ub), True
            lam = np.maximum(0.0, lam + rho * viol)
            rho = min(rho * 3.0, 1e6)

    x = np.clip(x, lb, ub)
    if has_ineq:
        max_viol = float(np.max(b_ineq - A_ineq @ x))
        if max_viol > 1e-3 or not np.all(np.isfinite(x)):
            return np.clip(np.zeros(n, dtype=float), lb, ub), False
    return x, bool(np.all(np.isfinite(x)))


class WholeBodyQPSolver:
    """Dimensionally normalized Whole-Body Task-Space QP solver."""

    def __init__(
        self,
        tree: KinematicTree,
        collision: CollisionChecker | None = None,
        *,
        damping: float = 2e-3,
        posture_weight: float = 0.003,
        upright_weight: float = 0.03,
        com_xy_limit_m: float | None = None,
    ):
        self.tree = tree
        self.collision = collision
        self.damping = float(damping)
        self.posture_weight = float(posture_weight)
        self.upright_weight = float(upright_weight)
        self.com_xy_limit_m = float(com_xy_limit_m) if com_xy_limit_m is not None else tree.support_radius_m

    def _inertia_barrier_weights(
        self,
        q: np.ndarray,
        fk: dict[str, np.ndarray],
        *,
        base_inertia: np.ndarray | None = None,
    ) -> np.ndarray:
        """Parameter-free physical weighting: URDF kinetic-energy inertia M_ii(q)
        multiplied by a smooth logarithmic joint-limit barrier 1 / (4 u (1 - u)).
        Floors distal joint inertia within each part (>= 15% of part median) so
        ultra-light distal wrist joints do not whip wildly in 3-DoF null space.
        """
        w = base_inertia.copy() if base_inertia is not None else self.tree.joint_effective_inertia(fk)
        for pspec in self.tree.parts.values():
            if len(pspec.act_indices) >= 3:
                p_vals = np.array([w[idx] for idx in pspec.act_indices], dtype=float)
                p_floor = 0.15 * float(np.median(p_vals))
                if p_floor > 0.0:
                    for idx in pspec.act_indices:
                        if w[idx] < p_floor:
                            w[idx] = p_floor
        for i in range(self.tree.dof):
            if self.tree.act_types[i] == "continuous" or self.tree.act_locked[i]:
                continue
            lo, hi = self.tree.act_lower[i], self.tree.act_upper[i]
            span = hi - lo
            if span <= 1e-6:
                continue
            u = max(0.02, min(0.98, (float(q[i]) - lo) / span))
            barrier = min(15.0, 1.0 / (4.0 * u * (1.0 - u)))
            w[i] *= barrier
        return w

    def step(
        self,
        q: np.ndarray,
        tasks: list[TaskTarget],
        *,
        dt: float,
        q_obs: dict[str, float] | None = None,
        allow_shared_ancestors: bool = False,
        speed_scale: float = 1.0,
        lock_relative_pair: tuple[str, str, np.ndarray, np.ndarray] | None = None,
        pos_gain: float = 8.0,
        rot_gain: float = 6.0,
        base_inertia: np.ndarray | None = None,
    ) -> QPSolveResult:
        """Compute one QP velocity step ``qd`` and integrated ``q_next``."""
        n = self.tree.dof
        dt = max(1e-4, float(dt))
        speed_scale = float(speed_scale)
        if not math.isfinite(speed_scale):
            speed_scale = 1.0
        speed_scale = max(0.05, min(1.5, speed_scale))
        fk = self.tree.forward_kinematics(q, q_obs)

        # Strictly move only the explicitly commanded part(s)' own joints unless
        # allow_shared_ancestors=True (used for read-only reachability probes).
        task_parts = [t.part for t in tasks if t.part in self.tree.parts]
        allowed = self.tree.active_indices_for_parts(task_parts, include_shared=allow_shared_ancestors)

        # Velocity & joint-position box bounds
        v_cap = self.tree.act_max_vel * speed_scale
        lb = np.zeros(n, dtype=float)
        ub = np.zeros(n, dtype=float)
        for i in range(n):
            if i not in allowed or self.tree.act_locked[i]:
                lb[i] = 0.0
                ub[i] = 0.0
                continue
            if self.tree.act_types[i] == "continuous":
                lb[i] = -v_cap[i]
                ub[i] = v_cap[i]
            else:
                lo_v = (self.tree.act_lower[i] - q[i]) / dt
                hi_v = (self.tree.act_upper[i] - q[i]) / dt
                lb[i] = max(-v_cap[i], lo_v)
                ub[i] = min(v_cap[i], hi_v)
                if lb[i] > ub[i]:
                    # Observed q is slightly outside joint limits: gently pull back
                    # strictly within [-v_cap, +v_cap] (never exceed descriptor velocity).
                    pull = float(np.clip(0.5 * (lo_v + hi_v), -v_cap[i], v_cap[i]))
                    lb[i] = ub[i] = pull

        # Adaptive singularity-aware damping (Sugihara / Nakamura) computed
        # strictly on the active constrained task rows so partial-axis tasks
        # (e.g. Z-only torso) are never falsely penalized for unconstrained axes.
        eff_damping = self.damping
        if tasks:
            first_t = tasks[0]
            if first_t.part in self.tree.parts and first_t.mode in ("pose", "delta", "velocity"):
                ps = self.tree.parts[first_t.part]
                J0 = self.tree.link_jacobian(ps.tip_link, fk)[:3, :]
                rows = np.where(first_t.pos_mask)[0] if first_t.pos_mask is not None else np.array([0, 1, 2])
                act_cols = sorted(allowed)
                if act_cols and len(rows) > 0:
                    sv = np.linalg.svd(J0[np.ix_(rows, act_cols)], compute_uv=False)
                    s_min = float(sv[-1]) if sv.size > 0 else 0.0
                    if s_min < 0.05:
                        eff_damping += 0.015 * math.exp(-((s_min / 0.025) ** 2))

        # Dimensionally normalized kinetic-energy + joint-limit barrier metric.
        # Normalize w_phys across the active `allowed` set so directly commanding a heavy
        # torso/lift part is not over-damped 50x relative to arms, while preserving relative
        # inertia ratios when both torso and arms are active together.
        s = np.maximum(self.tree.act_max_vel, 1e-3)
        w_phys = self._inertia_barrier_weights(q, fk, base_inertia=base_inertia)
        if allowed:
            act_list = sorted(allowed)
            mean_w = float(np.mean(w_phys[act_list]))
            if mean_w > 1e-6:
                w_phys = w_phys / mean_w
        W_reg = np.diag(eff_damping * w_phys / (s * s))
        H = W_reg.copy()
        g = np.zeros(n, dtype=float)

        # Gentle posture regularization toward q_nom (unscaled by 1/s^2 so slower torso
        # joints do not suffer an 8x restoring spring that biases move(torso, z) short of target).
        if self.posture_weight > 0.0:
            qd_post = np.zeros(n, dtype=float)
            for i in range(n):
                if i in allowed:
                    diff = (
                        shortest_angular_diff(self.tree.q_nom[i], q[i])
                        if self.tree.act_types[i] == "continuous"
                        else (self.tree.q_nom[i] - q[i])
                    )
                    qd_post[i] = 0.5 * diff
            W_post = np.diag(np.full(n, self.posture_weight, dtype=float))
            H += W_post
            g -= W_post @ qd_post

        # Conditional torso upright constraint (auto-skipped for vertical prismatic rails!)
        if self.tree.has_rotational_torso_pitch and self.upright_weight > 0.0:
            err_up, J_up = self.tree.torso_upright_error_and_jacobian(fk)
            if float(np.linalg.norm(J_up)) > 1e-8:
                v_up = 3.0 * err_up
                H += self.upright_weight * (J_up.T @ J_up)
                g -= self.upright_weight * (J_up.T @ v_up)

        max_pos_err = 0.0
        max_rot_err = 0.0

        # Accumulate task objectives
        for task in tasks:
            if task.part not in self.tree.parts:
                continue
            pspec = self.tree.parts[task.part]
            wt = 1.0

            if task.mode == "aperture":
                if task.aperture_value is not None and pspec.act_indices:
                    for idx in pspec.act_indices:
                        v_des = pos_gain * (float(task.aperture_value) - q[idx])
                        H[idx, idx] += wt / (s[idx] * s[idx])
                        g[idx] -= wt * v_des / (s[idx] * s[idx])

            elif task.mode == "joint":
                if task.joint_values is not None:
                    mask = task.joint_mask if task.joint_mask is not None else np.ones(len(pspec.act_indices), dtype=bool)
                    for k, idx in enumerate(pspec.act_indices):
                        if k < len(task.joint_values) and mask[k]:
                            diff = (
                                shortest_angular_diff(task.joint_values[k], q[idx])
                                if self.tree.act_types[idx] == "continuous"
                                else (float(task.joint_values[k]) - q[idx])
                            )
                            v_des = pos_gain * diff
                            H[idx, idx] += wt / (s[idx] * s[idx])
                            g[idx] -= wt * v_des / (s[idx] * s[idx])

            elif task.mode == "look_at":
                if task.position is not None:
                    J_g, err_g = self.tree.gaze_jacobian_and_error(task.part, task.position, fk)
                    max_rot_err = max(max_rot_err, float(np.linalg.norm(err_g)))
                    v_g = rot_gain * err_g
                    H += wt * (J_g.T @ J_g)
                    g -= wt * (J_g.T @ v_g)

            elif task.mode == "velocity":
                J = self.tree.link_jacobian(pspec.tip_link, fk)
                if task.linear_vel is not None:
                    Jp = J[:3, :]
                    H += wt * (Jp.T @ Jp)
                    g -= wt * (Jp.T @ task.linear_vel)
                if task.angular_vel is not None:
                    Jr = J[3:, :]
                    H += (0.5 * wt) * (Jr.T @ Jr)
                    g -= (0.5 * wt) * (Jr.T @ task.angular_vel)

            elif task.mode in ("pose", "delta"):
                p_cur, R_cur = self.tree.part_pose(task.part, fk)
                J = self.tree.link_jacobian(pspec.tip_link, fk)
                if task.position is not None:
                    pmask = task.pos_mask if task.pos_mask is not None else np.ones(3, dtype=bool)
                    rows = np.where(pmask)[0]
                    if len(rows) > 0:
                        e_p = task.position[rows] - p_cur[rows]
                        max_pos_err = max(max_pos_err, float(np.linalg.norm(e_p)))
                        Jp = J[rows, :]
                        H += wt * (Jp.T @ Jp)
                        g -= wt * (Jp.T @ (pos_gain * e_p))
                if task.rotation is not None:
                    e_r = rotation_error_vec(R_cur, task.rotation)
                    max_rot_err = max(max_rot_err, float(np.linalg.norm(e_r)))
                    Jr = J[3:, :]
                    w_r = 0.6 * wt
                    H += w_r * (Jr.T @ Jr)
                    g -= w_r * (Jr.T @ (rot_gain * e_r))
                if task.elbow_position is not None:
                    mid_link = self.tree.part_mid_link(task.part)
                    if mid_link is not None and mid_link in fk:
                        p_mid = fk[mid_link][:3, 3]
                        J_mid = self.tree.link_jacobian(mid_link, fk)[:3, :]
                        e_elbow = task.elbow_position - p_mid
                        e_norm = float(np.linalg.norm(e_elbow))
                        if e_norm > 0.15:
                            e_elbow = e_elbow * (0.15 / e_norm)
                        # Soft nullspace guidance: strong vs joint damping (~10x) yet bounded
                        # vs primary pose weight so end-effector accuracy stays within tolerance.
                        w_elbow = 0.02 * wt
                        H += w_elbow * (J_mid.T @ J_mid)
                        g -= w_elbow * (J_mid.T @ (pos_gain * e_elbow))

        # Bimanual relative-pose hard lock: T_B^-1 T_A == const (keep p_A - p_B and R_A R_B^T fixed)
        if lock_relative_pair is not None:
            part_a, part_b, rel_p_des, rel_R_des = lock_relative_pair
            if part_a in self.tree.parts and part_b in self.tree.parts:
                p_a, R_a = self.tree.part_pose(part_a, fk)
                p_b, R_b = self.tree.part_pose(part_b, fk)
                J_a = self.tree.link_jacobian(self.tree.parts[part_a].tip_link, fk)
                J_b = self.tree.link_jacobian(self.tree.parts[part_b].tip_link, fk)
                # Keep world-frame relative vector p_a - p_b equal to R_b @ rel_p_des
                p_rel_des_w = R_b @ rel_p_des
                e_rel_p = p_rel_des_w - (p_a - p_b)
                # Derivative of (p_a - p_b - R_b rel_p) = J_pa - J_pb + [R_b rel_p]_x J_wb
                skew = np.array([
                    [0.0, -p_rel_des_w[2], p_rel_des_w[1]],
                    [p_rel_des_w[2], 0.0, -p_rel_des_w[0]],
                    [-p_rel_des_w[1], p_rel_des_w[0], 0.0],
                ], dtype=float)
                J_rel_p = J_a[:3, :] - J_b[:3, :] + skew @ J_b[3:, :]
                w_lock = 25.0
                H += w_lock * (J_rel_p.T @ J_rel_p)
                g -= w_lock * (J_rel_p.T @ (pos_gain * e_rel_p))

                R_a_des = R_b @ rel_R_des
                e_rel_r = rotation_error_vec(R_a, R_a_des)
                J_rel_r = J_a[3:, :] - J_b[3:, :]
                H += (0.5 * w_lock) * (J_rel_r.T @ J_rel_r)
                g -= (0.5 * w_lock) * (J_rel_r.T @ (rot_gain * e_rel_r))

        # Linear inequalities: CBF collision barriers + CoM XY support polygon
        A_list: list[np.ndarray] = []
        b_list: list[np.ndarray] = []
        min_clear = float("inf")

        if self.collision is not None and (self.collision.enabled or self.collision.floor_z_m is not None):
            _, min_clear, close_pairs = self.collision.evaluate(fk)
            A_cbf, b_cbf = self.collision.cbf_inequalities(fk, close_pairs=close_pairs, active_cols=allowed)
            if A_cbf.shape[0] > 0:
                A_list.append(A_cbf)
                b_list.append(b_cbf)

        # Radial CoM XY stability barrier ONLY when driver explicitly declares support_radius_m.
        # Enforces ||com_xy|| <= lim across ALL commanded joints (both torso and arm-only streaming).
        if self.com_xy_limit_m is not None:
            com, J_com, mass = self.tree.com_position_and_jacobian(fk)
            # Zero out columns for locked / uncommanded joints so frozen limbs do not distort the constraint
            J_active = np.zeros_like(J_com[:2, :])
            for j in allowed:
                J_active[:, j] = J_com[:2, j]
            if mass > 1.0 and float(np.linalg.norm(J_active)) > 1e-6:
                gamma_com = 3.0
                lim = self.com_xy_limit_m
                r_cur = math.hypot(float(com[0]), float(com[1]))
                if r_cur > 1e-4:
                    n_rad = np.array([com[0] / r_cur, com[1] / r_cur], dtype=float)
                    A_com = (-(n_rad @ J_active)).reshape(1, -1)
                    b_com = np.array([-gamma_com * (lim - r_cur)], dtype=float)
                else:
                    # Inscribed square inside the circle when CoM is at the origin (r_cur ~= 0)
                    lim_in = lim * 0.7071067811865475
                    A_com = np.vstack([J_active[0, :], -J_active[0, :], J_active[1, :], -J_active[1, :]])
                    b_com = np.array([-gamma_com * lim_in] * 4, dtype=float)
                A_list.append(A_com)
                b_list.append(b_com)

        A_ineq = np.vstack(A_list) if A_list else None
        b_ineq = np.concatenate(b_list) if b_list else None

        qd, feasible = _solve_box_ineq_qp(H, g, lb, ub, A_ineq, b_ineq)
        if not feasible:
            qd = np.zeros(n, dtype=float)
        q_next = q + qd * dt
        for i in range(n):
            if self.tree.act_types[i] != "continuous":
                q_next[i] = max(self.tree.act_lower[i], min(self.tree.act_upper[i], q_next[i]))

        recruited = any(
            abs(float(qd[i])) * dt > 1e-4 for i in self.tree.shared_ancestor_indices
        )
        converged = feasible and (max_pos_err < 0.008) and (max_rot_err < 0.04)
        return QPSolveResult(
            qd=qd,
            q_next=q_next,
            converged=converged,
            max_pos_err_m=max_pos_err,
            max_rot_err_rad=max_rot_err,
            min_clearance_m=min_clear,
            recruited_shared_ancestor=recruited,
            feasible=feasible,
        )

    def _run_ik_from_seed(
        self,
        q_start: np.ndarray,
        tasks: list[TaskTarget],
        *,
        q_obs: dict[str, float] | None,
        allow_shared_ancestors: bool,
        max_iters: int,
        pos_tol_m: float,
        rot_tol_rad: float,
        dt: float,
        lock_relative_pair: tuple[str, str, np.ndarray, np.ndarray] | None,
    ) -> QPSolveResult:
        q = np.asarray(q_start, dtype=float).copy()
        res: QPSolveResult | None = None
        any_torso = False
        # Cache inertia weights once per IK solve (huge Jetson speedup: avoids ~2000 Jacobians/move)
        fk0 = self.tree.forward_kinematics(q, q_obs)
        base_inertia = self.tree.joint_effective_inertia(fk0)
        best_metric = float("inf")
        stagnant = 0
        has_elbow = any(t.elbow_position is not None for t in tasks)
        elbow_settle_iters = 0
        for _ in range(max_iters):
            res = self.step(
                q,
                tasks,
                dt=dt,
                q_obs=q_obs,
                allow_shared_ancestors=allow_shared_ancestors,
                speed_scale=1.5,
                lock_relative_pair=lock_relative_pair,
                base_inertia=base_inertia,
            )
            q = res.q_next
            any_torso = any_torso or res.recruited_shared_ancestor
            if res.feasible and res.max_pos_err_m <= pos_tol_m and res.max_rot_err_rad <= rot_tol_rad:
                if not has_elbow or float(np.linalg.norm(res.qd)) < 0.03 or elbow_settle_iters >= 15:
                    return QPSolveResult(
                        qd=res.qd,
                        q_next=q,
                        converged=True,
                        max_pos_err_m=res.max_pos_err_m,
                        max_rot_err_rad=res.max_rot_err_rad,
                        min_clearance_m=res.min_clearance_m,
                        recruited_shared_ancestor=any_torso,
                        feasible=res.feasible,
                    )
                elbow_settle_iters += 1
                continue
            metric = res.max_pos_err_m + 0.2 * res.max_rot_err_rad
            if metric < best_metric - 2e-4:
                best_metric = metric
                stagnant = 0
            else:
                stagnant += 1
                if stagnant >= 8:
                    break
        assert res is not None
        return QPSolveResult(
            qd=res.qd,
            q_next=q,
            converged=(res.feasible and res.max_pos_err_m <= pos_tol_m and res.max_rot_err_rad <= rot_tol_rad),
            max_pos_err_m=res.max_pos_err_m,
            max_rot_err_rad=res.max_rot_err_rad,
            min_clearance_m=res.min_clearance_m,
            recruited_shared_ancestor=any_torso,
            feasible=res.feasible,
        )

    def solve_ik(
        self,
        q_seed: np.ndarray,
        tasks: list[TaskTarget],
        *,
        q_obs: dict[str, float] | None = None,
        allow_shared_ancestors: bool = False,
        max_iters: int = 80,
        pos_tol_m: float = 0.005,
        rot_tol_rad: float = 0.03,
        dt: float = 0.05,
        lock_relative_pair: tuple[str, str, np.ndarray, np.ndarray] | None = None,
        restarts: int = 3,
        time_budget_s: float = 1.5,
    ) -> QPSolveResult:
        """Iterative whole-body IK with bounded singularity-escape multi-start."""
        t0 = time.monotonic()
        q0 = np.asarray(q_seed, dtype=float).copy()
        best = self._run_ik_from_seed(
            q0, tasks, q_obs=q_obs, allow_shared_ancestors=allow_shared_ancestors, max_iters=max_iters,
            pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, dt=dt, lock_relative_pair=lock_relative_pair,
        )
        if best.converged or restarts <= 0 or (time.monotonic() - t0) >= time_budget_s:
            return best

        # Build generic interior-escape seeds strictly on active joints
        task_parts = [t.part for t in tasks if t.part in self.tree.parts]
        allowed = sorted(self.tree.active_indices_for_parts(task_parts, include_shared=allow_shared_ancestors))
        if not allowed:
            return best

        q_mid = q0.copy()
        q_zero = q0.copy()
        for i in allowed:
            if self.tree.act_types[i] != "continuous":
                q_mid[i] = 0.5 * (self.tree.act_lower[i] + self.tree.act_upper[i])
                q_zero[i] = np.clip(0.0, self.tree.act_lower[i], self.tree.act_upper[i])
            else:
                q_zero[i] = 0.0

        rng = np.random.default_rng(7)
        escape_seeds: list[np.ndarray] = [
            q_zero,
            q0 + 0.15 * (q_mid - q0),
            q0 + 0.35 * (q_mid - q0),
        ]
        for _ in range(2):
            q_rand = q0.copy()
            for i in allowed:
                if self.tree.act_types[i] == "continuous":
                    q_rand[i] = q0[i] + float(rng.uniform(-0.35, 0.35))
                else:
                    span = self.tree.act_upper[i] - self.tree.act_lower[i]
                    q_rand[i] = np.clip(
                        q0[i] + float(rng.uniform(-0.25, 0.25)) * span,
                        self.tree.act_lower[i],
                        self.tree.act_upper[i],
                    )
            escape_seeds.append(q_rand)

        converged_candidates: list[QPSolveResult] = []
        for seed in escape_seeds[: max(0, int(restarts))]:
            if (time.monotonic() - t0) >= time_budget_s:
                break
            cand = self._run_ik_from_seed(
                seed, tasks, q_obs=q_obs, allow_shared_ancestors=allow_shared_ancestors, max_iters=max_iters,
                pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, dt=dt, lock_relative_pair=lock_relative_pair,
            )
            if cand.converged:
                converged_candidates.append(cand)
                if len(converged_candidates) >= 2:
                    break
            elif (cand.max_pos_err_m + cand.max_rot_err_rad) < (best.max_pos_err_m + best.max_rot_err_rad):
                best = cand

        if converged_candidates:
            # Pick converged solution with smallest normalized displacement from q0
            s = np.maximum(self.tree.act_max_vel, 1e-3)
            return min(converged_candidates, key=lambda c: float(np.linalg.norm((c.q_next - q0) / s)))
        return best
