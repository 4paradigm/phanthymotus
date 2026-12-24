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
    weight: float = 1.0


@dataclass
class QPSolveResult:
    qd: np.ndarray
    q_next: np.ndarray
    converged: bool
    max_pos_err_m: float
    max_rot_err_rad: float
    min_clearance_m: float
    recruited_shared_torso: bool


def _solve_box_ineq_qp(
    H: np.ndarray,
    g: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    A_ineq: np.ndarray | None = None,
    b_ineq: np.ndarray | None = None,
    *,
    max_iters: int = 25,
) -> np.ndarray:
    """Fast pure-NumPy QP solver for small (<=40 DoF) convex box+inequality QPs.

    Minimizes 0.5 x^T H x + g^T x s.t. lb <= x <= ub, A_ineq x >= b_ineq.
    Uses exact unconstrained Cholesky/solve fast path when interior, falling
    back to projected active-set / augmented-Lagrangian updates when bounds or
    CBF inequalities are active.
    """
    n = H.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float)

    # Identify fixed variables (lb == ub, e.g. locked joints or excluded assist_scope)
    free = (ub - lb) > 1e-12
    x = np.clip(np.zeros(n, dtype=float), lb, ub)
    if not np.any(free):
        return x

    # Regularize H slightly for guaranteed SPD
    H_reg = 0.5 * (H + H.T) + 1e-9 * np.eye(n, dtype=float)

    # Try exact solve on free variables first
    idx = np.where(free)[0]
    try:
        x_free = np.linalg.solve(H_reg[np.ix_(idx, idx)], -g[idx])
        x_try = x.copy()
        x_try[idx] = x_free
        in_box = bool(np.all(x_try[idx] >= lb[idx] - 1e-9) and np.all(x_try[idx] <= ub[idx] + 1e-9))
        in_ineq = True
        if A_ineq is not None and A_ineq.shape[0] > 0:
            in_ineq = bool(np.all(A_ineq @ x_try >= b_ineq - 1e-7))
        if in_box and in_ineq:
            return np.clip(x_try, lb, ub)
    except np.linalg.LinAlgError:
        pass

    # Projected Nesterov/coordinate-descent with penalty for active inequalities
    has_ineq = A_ineq is not None and A_ineq.shape[0] > 0
    lam = np.zeros(A_ineq.shape[0], dtype=float) if has_ineq else np.zeros(0, dtype=float)
    rho = 50.0

    # Initialize with clipped unconstrained solution
    x = np.clip(x, lb, ub)
    for _outer in range(4 if has_ineq else 1):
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
        for _ in range(max_iters):
            max_step = 0.0
            for i in idx:
                r_i = float(np.dot(H_eff[i, :], x) + g_eff[i])
                x_new = max(lb[i], min(ub[i], x[i] - r_i / diag[i]))
                delta = abs(x_new - x[i])
                if delta > max_step:
                    max_step = delta
                x[i] = x_new
            if max_step < 1e-7:
                break

        if has_ineq:
            viol = b_ineq - A_ineq @ x
            lam = np.maximum(0.0, lam + rho * viol)
            if float(np.max(viol)) <= 1e-4:
                break
            rho = min(rho * 2.5, 2000.0)

    return np.clip(x, lb, ub)


class WholeBodyQPSolver:
    """Dimensionally normalized Whole-Body Task-Space QP solver."""

    def __init__(
        self,
        tree: KinematicTree,
        collision: CollisionChecker | None = None,
        *,
        damping: float = 1e-3,
        posture_weight: float = 0.002,
        upright_weight: float = 0.03,
        com_xy_limit_m: float | None = None,
    ):
        self.tree = tree
        self.collision = collision
        self.damping = float(damping)
        self.posture_weight = float(posture_weight)
        self.upright_weight = float(upright_weight)
        self.com_xy_limit_m = float(com_xy_limit_m) if com_xy_limit_m is not None else tree.support_radius_m

    def _inertia_barrier_weights(self, q: np.ndarray, fk: dict[str, np.ndarray]) -> np.ndarray:
        """Parameter-free physical weighting: URDF kinetic-energy inertia M_ii(q)
        multiplied by a smooth logarithmic joint-limit barrier 1 / (4 u (1 - u)).

        - In the comfortable interior, lightweight distal joints have tiny M_ii(q)
          while heavy shared torso/lift joints naturally carry 20x-100x higher
          kinetic-energy cost (zero hand-tuned per-robot ratios).
        - As any joint approaches its physical limit (u -> 0 or 1), its barrier
          cost rises smoothly, seamlessly handing motion off to torso/lift.
        """
        w = self.tree.joint_effective_inertia(fk)
        for i in range(self.tree.dof):
            if self.tree.act_types[i] == "continuous" or self.tree.act_locked[i]:
                continue
            lo, hi = self.tree.act_lower[i], self.tree.act_upper[i]
            span = hi - lo
            if span <= 1e-6:
                continue
            u = max(0.02, min(0.98, (float(q[i]) - lo) / span))
            # 1.0 at mid-range (u=0.5), rises smoothly up to ~12.7 near limits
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
        assist_scope: str = "upper_body",
        speed_scale: float = 1.0,
        lock_relative_pair: tuple[str, str, np.ndarray, np.ndarray] | None = None,
        pos_gain: float = 8.0,
        rot_gain: float = 6.0,
    ) -> QPSolveResult:
        """Compute one QP velocity step ``qd`` and integrated ``q_next``."""
        n = self.tree.dof
        dt = max(1e-4, float(dt))
        speed_scale = max(0.05, min(2.0, float(speed_scale)))
        fk = self.tree.forward_kinematics(q, q_obs)

        # Allowed joint indices under assist_scope
        task_parts = [t.part for t in tasks if t.part in self.tree.parts]
        allowed = self.tree.active_indices_for_scope(task_parts, assist_scope)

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
                    mid = 0.5 * (lb[i] + ub[i])
                    lb[i] = ub[i] = mid

        # Adaptive singularity-aware damping (Sugihara / Nakamura) computed
        # strictly on the active constrained task rows so partial-axis tasks
        # (e.g. Z-only torso) are never falsely penalized for unconstrained axes.
        eff_damping = self.damping
        if tasks:
            first_t = tasks[0]
            if first_t.part in self.tree.parts and first_t.mode in ("pose", "delta", "velocity"):
                ps = self.tree.parts[first_t.part]
                J0 = self.tree.link_jacobian(ps.tip_link, fk, ps.tcp_offset)[:3, :]
                rows = np.where(first_t.pos_mask)[0] if first_t.pos_mask is not None else np.array([0, 1, 2])
                act_cols = sorted(allowed)
                if act_cols and len(rows) > 0:
                    sv = np.linalg.svd(J0[np.ix_(rows, act_cols)], compute_uv=False)
                    s_min = float(sv[-1]) if sv.size > 0 else 0.0
                    if s_min < 0.05:
                        eff_damping += 0.015 * math.exp(-((s_min / 0.025) ** 2))

        # Dimensionally normalized kinetic-energy + joint-limit barrier metric:
        # W_tilde_ii = M_ii(q) * barrier(q_i) / s_i^2
        s = np.maximum(self.tree.act_max_vel, 1e-3)
        w_phys = self._inertia_barrier_weights(q, fk)
        W_reg = np.diag(eff_damping * w_phys / (s * s))
        H = W_reg.copy()
        g = np.zeros(n, dtype=float)

        # Nullspace posture regularization toward q_nom (also normalized by s^2)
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
            W_post = np.diag(self.posture_weight / (s * s))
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
            wt = max(1e-4, float(task.weight))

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
                J = self.tree.link_jacobian(pspec.tip_link, fk, pspec.tcp_offset)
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
                J = self.tree.link_jacobian(pspec.tip_link, fk, pspec.tcp_offset)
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

        # Bimanual relative-pose hard lock: T_B^-1 T_A == const (keep p_A - p_B and R_A R_B^T fixed)
        if lock_relative_pair is not None:
            part_a, part_b, rel_p_des, rel_R_des = lock_relative_pair
            if part_a in self.tree.parts and part_b in self.tree.parts:
                p_a, R_a = self.tree.part_pose(part_a, fk)
                p_b, R_b = self.tree.part_pose(part_b, fk)
                J_a = self.tree.link_jacobian(self.tree.parts[part_a].tip_link, fk, self.tree.parts[part_a].tcp_offset)
                J_b = self.tree.link_jacobian(self.tree.parts[part_b].tip_link, fk, self.tree.parts[part_b].tcp_offset)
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

        if self.collision is not None and self.collision.enabled:
            _, min_clear, _ = self.collision.evaluate(fk)
            A_cbf, b_cbf = self.collision.cbf_inequalities(fk)
            if A_cbf.shape[0] > 0:
                A_list.append(A_cbf)
                b_list.append(b_cbf)

        # CoM XY stability barrier when inertial mass is declared & torso is active
        if self.tree.shared_ancestor_indices and (allowed & set(self.tree.shared_ancestor_indices)):
            com, J_com, mass = self.tree.com_position_and_jacobian(fk)
            if mass > 1.0 and float(np.linalg.norm(J_com[:2, :])) > 1e-6:
                gamma_com = 3.0
                lim = self.com_xy_limit_m
                # -lim <= com_x + dt * J_x qd <= lim  =>  J_x qd >= -gamma*(com_x + lim) and -J_x qd >= -gamma*(lim - com_x)
                A_com = np.vstack([J_com[0, :], -J_com[0, :], J_com[1, :], -J_com[1, :]])
                b_com = np.array([
                    -gamma_com * (com[0] + lim),
                    -gamma_com * (lim - com[0]),
                    -gamma_com * (com[1] + lim),
                    -gamma_com * (lim - com[1]),
                ], dtype=float)
                A_list.append(A_com)
                b_list.append(b_com)

        A_ineq = np.vstack(A_list) if A_list else None
        b_ineq = np.concatenate(b_list) if b_list else None

        qd = _solve_box_ineq_qp(H, g, lb, ub, A_ineq, b_ineq)
        q_next = q + qd * dt
        for i in range(n):
            if self.tree.act_types[i] != "continuous":
                q_next[i] = max(self.tree.act_lower[i], min(self.tree.act_upper[i], q_next[i]))

        recruited = any(
            abs(float(qd[i])) * dt > 1e-4 for i in self.tree.shared_ancestor_indices
        )
        converged = (max_pos_err < 0.008) and (max_rot_err < 0.04)
        return QPSolveResult(
            qd=qd,
            q_next=q_next,
            converged=converged,
            max_pos_err_m=max_pos_err,
            max_rot_err_rad=max_rot_err,
            min_clearance_m=min_clear,
            recruited_shared_torso=recruited,
        )

    def _run_ik_from_seed(
        self,
        q_start: np.ndarray,
        tasks: list[TaskTarget],
        *,
        q_obs: dict[str, float] | None,
        assist_scope: str,
        max_iters: int,
        pos_tol_m: float,
        rot_tol_rad: float,
        dt: float,
        lock_relative_pair: tuple[str, str, np.ndarray, np.ndarray] | None,
    ) -> QPSolveResult:
        q = np.asarray(q_start, dtype=float).copy()
        res: QPSolveResult | None = None
        any_torso = False
        for _ in range(max_iters):
            res = self.step(
                q,
                tasks,
                dt=dt,
                q_obs=q_obs,
                assist_scope=assist_scope,
                speed_scale=1.5,
                lock_relative_pair=lock_relative_pair,
            )
            q = res.q_next
            any_torso = any_torso or res.recruited_shared_torso
            if res.max_pos_err_m <= pos_tol_m and res.max_rot_err_rad <= rot_tol_rad:
                return QPSolveResult(
                    qd=res.qd,
                    q_next=q,
                    converged=True,
                    max_pos_err_m=res.max_pos_err_m,
                    max_rot_err_rad=res.max_rot_err_rad,
                    min_clearance_m=res.min_clearance_m,
                    recruited_shared_torso=any_torso,
                )
        assert res is not None
        return QPSolveResult(
            qd=res.qd,
            q_next=q,
            converged=(res.max_pos_err_m <= pos_tol_m * 2.0 and res.max_rot_err_rad <= rot_tol_rad * 2.0),
            max_pos_err_m=res.max_pos_err_m,
            max_rot_err_rad=res.max_rot_err_rad,
            min_clearance_m=res.min_clearance_m,
            recruited_shared_torso=any_torso,
        )

    def solve_ik(
        self,
        q_seed: np.ndarray,
        tasks: list[TaskTarget],
        *,
        q_obs: dict[str, float] | None = None,
        assist_scope: str = "upper_body",
        max_iters: int = 80,
        pos_tol_m: float = 0.005,
        rot_tol_rad: float = 0.03,
        dt: float = 0.05,
        lock_relative_pair: tuple[str, str, np.ndarray, np.ndarray] | None = None,
    ) -> QPSolveResult:
        """Iterative whole-body IK with generic singularity-escape multi-start.

        When local differential IK from ``q_seed`` stalls at a kinematic
        singularity (e.g. fully straight leg/knee, straight elbow, or wrist
        gimbal lock), deterministically retries from interior-biased seeds
        derived purely from URDF joint limits (zero per-joint hardcoding),
        picking the closest converged solution to ``q_seed``.
        """
        q0 = np.asarray(q_seed, dtype=float).copy()
        best = self._run_ik_from_seed(
            q0, tasks, q_obs=q_obs, assist_scope=assist_scope, max_iters=max_iters,
            pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, dt=dt, lock_relative_pair=lock_relative_pair,
        )
        if best.converged:
            return best

        # Build generic interior-escape seeds strictly on active joints
        task_parts = [t.part for t in tasks if t.part in self.tree.parts]
        allowed = sorted(self.tree.active_indices_for_scope(task_parts, assist_scope))
        if not allowed:
            return best

        q_mid = q0.copy()
        for i in allowed:
            if self.tree.act_types[i] != "continuous":
                q_mid[i] = 0.5 * (self.tree.act_lower[i] + self.tree.act_upper[i])

        rng = np.random.default_rng(7)
        escape_seeds: list[np.ndarray] = [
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
        for seed in escape_seeds:
            cand = self._run_ik_from_seed(
                seed, tasks, q_obs=q_obs, assist_scope=assist_scope, max_iters=max_iters,
                pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, dt=dt, lock_relative_pair=lock_relative_pair,
            )
            if cand.converged:
                converged_candidates.append(cand)
            elif (cand.max_pos_err_m + cand.max_rot_err_rad) < (best.max_pos_err_m + best.max_rot_err_rad):
                best = cand

        if converged_candidates:
            # Pick converged solution with smallest normalized displacement from q0
            s = np.maximum(self.tree.act_max_vel, 1e-3)
            return min(converged_candidates, key=lambda c: float(np.linalg.norm((c.q_next - q0) / s)))
        return best
