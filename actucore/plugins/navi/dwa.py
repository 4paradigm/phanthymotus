"""Vectorized Dynamic Window Approach (DWA) local trajectory planner.

Local trajectory planner for `navigate_to_place` (saved-map waypoint tracking).
Visual-target mode (`navigate_to`) keeps its calibrated gap-heading controller.

Coordinate convention matches `reactive.py` (robot nose frame):
  - `f` (axis 0): forward from robot nose (m), nose at f=0, tail at f=-rear.
  - `r` (axis 1): right of robot centerline (m), r > 0 right, r < 0 left.
  - `yaw` / `wz`: left-positive (rad, rad/s).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DwaResult:
    vx: float
    wz: float
    min_clearance_m: float
    end_heading_err: float
    vy: float = 0.0


def _subsample_obstacles(obstacles: np.ndarray, max_range_m: float, max_points: int = 256) -> np.ndarray:
    """Keep obstacle points within local planning range, prioritizing closest points."""
    if obstacles is None or not len(obstacles):
        return np.empty((0, 2), dtype=np.float32)
    pts = np.asarray(obstacles, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float32)
    pts = pts[:, :2]
    d2 = pts[:, 0] * pts[:, 0] + pts[:, 1] * pts[:, 1]
    mask = np.isfinite(d2) & (d2 <= float(max_range_m * max_range_m))
    if not mask.any():
        return np.empty((0, 2), dtype=np.float32)
    pts = pts[mask]
    d2 = d2[mask]
    if len(pts) > max_points:
        idx = np.argpartition(d2, max_points - 1)[:max_points]
        pts = pts[idx]
    return pts


def solve(
    obstacles: np.ndarray,
    goal_yaw: float,
    goal_dist: float,
    *,
    v_cur: float = 0.0,
    w_cur: float = 0.0,
    v_max: float = 0.3,
    w_max: float = 1.0,
    vy_max: float = 0.0,
    v_floor: float = 0.0,
    w_floor: float = 0.0,
    vy_floor: float = 0.0,
    half_width: float = 0.28,
    rear: float = 0.56,
    margin: float = 0.03,
    braking: float = 0.45,
    hold: float = 0.25,
    stop_line: float = 0.60,
    horizon_s: float = 1.2,
    steps: int = 8,
    nominal_v: float | None = None,
    nominal_w: float | None = None,
    side_coverage: tuple[float, float] = (1.0, 1.0),
    dv_max: float | None = None,
    dw_max: float | None = None,
) -> DwaResult | None:
    """Select the lowest-cost collision-free forward arc (vx, wz) via vectorized DWA.

    Returns None when no forward arc is collision-free (e.g. obstacle directly
    blocking all forward arcs or goal requires pure in-place rotation).
    """
    v_max = max(0.0, float(v_max))
    w_max = max(0.0, float(w_max))
    if v_max <= 1e-4 or goal_dist <= 0.02 or abs(goal_yaw) > 1.35:
        return None
    v_min_exec = max(0.02, float(v_floor))
    if v_min_exec > v_max + 1e-6:
        return None

    # Physical chassis half-width + safety margin for swept nose & body checks.
    body_r = float(half_width) + float(margin)
    half_rear = 0.5 * float(rear)

    # Dynamic window around current measured/previous velocity.
    max_dv = float(dv_max) if dv_max is not None else max(0.35, v_max)
    max_dw = float(dw_max) if dw_max is not None else max(0.85, w_max)

    v_lo = max(v_min_exec, float(v_cur) - max_dv)
    v_hi = min(v_max, max(v_min_exec, float(v_cur) + max_dv))
    if v_lo > v_hi:
        v_lo = v_hi = v_min_exec
    vs_list = [v_hi] if v_hi - v_lo <= 1e-4 else list(np.linspace(v_lo, v_hi, 5))
    if nominal_v is not None and v_min_exec <= nominal_v <= v_max:
        vs_list.append(float(nominal_v))
    vs = np.unique(np.array(vs_list, dtype=np.float64))

    w_lo = max(-w_max, float(w_cur) - max_dw)
    w_hi = min(w_max, float(w_cur) + max_dw)
    ws_list = list(np.linspace(w_lo, w_hi, 15))
    ws_list.append(0.0)
    if w_floor > 0.0 and w_floor <= w_max:
        ws_list.extend((-float(w_floor), float(w_floor)))
    if nominal_w is not None and -w_max <= nominal_w <= w_max:
        ws_list.append(float(nominal_w))
    else:
        ws_list.append(float(max(-w_max, min(w_max, 1.4 * goal_yaw))))
    ws = np.unique(np.array(ws_list, dtype=np.float64))
    ws = ws[(ws >= -w_max - 1e-9) & (ws <= w_max + 1e-9)]

    vy_cap = max(0.0, float(vy_max))
    if vy_cap > 1e-4:
        vs_omni = np.unique(np.concatenate(([0.0], vs)))
        vys_list = [0.0, -vy_cap, -0.5 * vy_cap, 0.5 * vy_cap, vy_cap]
        vys = np.unique(np.array(vys_list, dtype=np.float64))
        if vy_floor > 0.0:
            vys = vys[(vys == 0.0) | (np.abs(vys) >= float(vy_floor) - 1e-6)]
        vv, ww, vvy = np.meshgrid(vs_omni, ws, vys, indexing="ij")
        v_cand = vv.ravel().astype(np.float32)
        w_cand = ww.ravel().astype(np.float32)
        vy_cand = vvy.ravel().astype(np.float32)
        # Keep non-zero planar motion within v_max.
        sp = np.hypot(v_cand, vy_cand)
        keep_sp = (sp > np.float32(1e-4)) & (sp <= np.float32(v_max + 1e-4))
        v_cand, w_cand, vy_cand = v_cand[keep_sp], w_cand[keep_sp], vy_cand[keep_sp]
    else:
        vv, ww = np.meshgrid(vs, ws, indexing="ij")
        v_cand = vv.ravel().astype(np.float32)
        w_cand = ww.ravel().astype(np.float32)
        vy_cand = np.zeros_like(v_cand)
    if w_floor > 0.0:
        small_w = (np.abs(w_cand) > 0.0) & (np.abs(w_cand) < np.float32(w_floor) - np.float32(1e-5))
        if small_w.any():
            w_cand = np.where(small_w, np.float32(0.0), w_cand)

    # Roll out true (v_cand, vy_cand, w_cand) over eff_horizon, then continue straight
    # along the rotated travel vector up to min_probe_m. At brisk cruise speed (v_cur),
    # probe further ahead (up to 2.20 m) so open-corridor obstacles trigger early smooth
    # detours; never inflate probe distance from v_max when moving slowly or stopped.
    base_probe_m = max(1.15, float(stop_line) + 0.55)
    speed_probe_m = min(2.20, 2.2 * max(0.0, float(v_cur)))
    eff_probe_m = max(base_probe_m, speed_probe_m)
    goal_probe_m = max(0.25, float(goal_dist) + 0.15)
    min_probe_m = min(eff_probe_m, goal_probe_m)
    eff_horizon = float(horizon_s)
    speed_cand = np.hypot(v_cand, vy_cand)
    max_arc_len = max(min_probe_m, float(v_hi) * eff_horizon)
    n_steps = max(int(steps), int(math.ceil(max_arc_len / 0.08)))
    u = np.linspace(1.0 / n_steps, 1.0, n_steps, dtype=np.float32)  # (S,)

    # Arc travel over eff_horizon + straight tangent extension up to min_probe_m.
    arc_dist = speed_cand * np.float32(eff_horizon)  # (M,)
    extra = np.maximum(np.float32(0.0), np.float32(min_probe_m) - arc_dist)  # (M,)
    total_dist = arc_dist + extra  # (M,)
    s_cur = total_dist[:, None] * u[None, :]  # (M, S)
    in_arc = s_cur <= arc_dist[:, None] + np.float32(1e-6)
    t_cur = np.where(in_arc, s_cur / np.maximum(speed_cand[:, None], np.float32(1e-4)), np.float32(eff_horizon))
    s_ext = np.maximum(np.float32(0.0), s_cur - arc_dist[:, None])

    # Exact constant-twist SE(2) rollout pivoted at base center (-half_rear, 0);
    # note body vy is left-positive while r is right-positive (r = -y_left).
    wt = w_cand[:, None] * t_cur
    straight = np.abs(w_cand)[:, None] < 1e-4
    safe_w = np.where(straight, np.float32(1.0), w_cand[:, None])
    cos_wt = np.cos(wt)
    sin_wt = np.sin(wt)
    vx_2d = v_cand[:, None]
    vy_2d = vy_cand[:, None]
    df_arc = np.where(straight, vx_2d * t_cur, (vx_2d * sin_wt - vy_2d * (np.float32(1.0) - cos_wt)) / safe_w)
    dr_arc = np.where(straight, -vy_2d * t_cur, -(vx_2d * (np.float32(1.0) - cos_wt) + vy_2d * sin_wt) / safe_w)
    # Extend straight along the rotated body velocity unit vector (matches (cos_wt, -sin_wt) when vy == 0).
    inv_sp = np.float32(1.0) / np.maximum(speed_cand[:, None], np.float32(1e-4))
    ux = vx_2d * inv_sp
    uy = vy_2d * inv_sp
    f_ctr = np.float32(-half_rear) + df_arc + s_ext * (ux * cos_wt - uy * sin_wt)
    r_ctr = dr_arc - s_ext * (ux * sin_wt + uy * cos_wt)
    f_nose = f_ctr + np.float32(half_rear) * cos_wt
    r_nose = r_ctr - np.float32(half_rear) * sin_wt
    f_tail = f_ctr - np.float32(half_rear) * cos_wt
    r_tail = r_ctr + np.float32(half_rear) * sin_wt

    # Short-horizon endpoint for goal scoring: cap t_eval so the rollout never
    # overshoots goal_dist (which would flip ang_to_goal backward and induce S-waves).
    t_eval = np.float32(min(0.65, float(horizon_s), max(0.30, 0.5 * float(goal_dist) / max(0.15, v_max))))
    wt_e = w_cand * t_eval
    st_e = np.abs(w_cand) < 1e-4
    sw_e = np.where(st_e, np.float32(1.0), w_cand)
    cos_e = np.cos(wt_e)
    sin_e = np.sin(wt_e)
    df_e = np.where(st_e, v_cand * t_eval, (v_cand * sin_e - vy_cand * (np.float32(1.0) - cos_e)) / sw_e)
    dr_e = np.where(st_e, -vy_cand * t_eval, -(v_cand * (np.float32(1.0) - cos_e) + vy_cand * sin_e) / sw_e)
    f_end = np.float32(-half_rear) + df_e + np.float32(half_rear) * cos_e
    r_end = dr_e - np.float32(half_rear) * sin_e
    th_end = wt_e

    max_reach = float(np.max(total_dist) + half_rear + body_r + 0.45)
    obs = _subsample_obstacles(obstacles, max_range_m=max_reach, max_points=256)

    if len(obs):
        m_cand, n_s = f_nose.shape
        obs_t = np.ascontiguousarray(obs.T, dtype=np.float32)  # (2, N)
        obs_norm2 = obs[:, 0] * obs[:, 0] + obs[:, 1] * obs[:, 1]  # (N,)

        # Evaluate nose, base-center, and rear-tail distances via a single 2D BLAS
        # matmul: ||p - o||^2 = ||p||^2 + ||o||^2 - 2 p·o, avoiding 3D temporaries.
        stride = m_cand * n_s
        pts = np.empty((3 * stride, 2), dtype=np.float32)
        pts[:stride, 0] = f_nose.ravel()
        pts[:stride, 1] = r_nose.ravel()
        pts[stride:2 * stride, 0] = f_ctr.ravel()
        pts[stride:2 * stride, 1] = r_ctr.ravel()
        pts[2 * stride:, 0] = f_tail.ravel()
        pts[2 * stride:, 1] = r_tail.ravel()

        pts_norm2 = pts[:, 0] * pts[:, 0] + pts[:, 1] * pts[:, 1]
        d2 = pts @ obs_t  # (3*M*S, N)
        d2 *= np.float32(-2.0)
        d2 += pts_norm2[:, None]
        d2 += obs_norm2[None, :]
        np.maximum(d2, np.float32(0.0), out=d2)
        min_d2 = np.min(d2, axis=1)
        min_d2_step = np.minimum(
            np.minimum(
                min_d2[:stride].reshape(m_cand, n_s),
                min_d2[stride:2 * stride].reshape(m_cand, n_s),
            ),
            min_d2[2 * stride:].reshape(m_cand, n_s),
        )
        min_d_step = np.sqrt(min_d2_step)  # (M, S)
        min_d_arc = np.min(min_d_step, axis=1)  # (M,)
        clearance = min_d_arc - np.float32(body_r)
        step_clearance = min_d_step - np.float32(body_r)

        # CBF clearance-improving feasibility: compute exact t=0 hull (capsule) distance
        # to each obstacle point. For obstacles already grazing the inflated margin at
        # t=0 (e.g. a doorframe beside the robot), forbid moving closer while allowing
        # arcs whose clearance is non-decreasing so the robot pulls smoothly away into
        # an open corridor instead of deadlocking.
        f0_clamped = np.clip(obs[:, 0], np.float32(-2.0 * half_rear), np.float32(0.0))
        d0_obs = np.hypot(obs[:, 0] - f0_clamped, obs[:, 1])  # (N,)
        strict_r = np.float32(body_r + 0.005)
        escape_r = np.maximum(np.float32(float(half_width) + 0.005), d0_obs - np.float32(0.015))
        req_r = np.where(d0_obs <= strict_r, escape_r, strict_r)
        req_r2 = req_r * req_r  # (N,)
        ok_flat = np.all(d2 >= req_r2[None, :], axis=1)
        ok_arc = (
            ok_flat[:stride].reshape(m_cand, n_s).all(axis=1)
            & ok_flat[stride:2 * stride].reshape(m_cand, n_s).all(axis=1)
            & ok_flat[2 * stride:].reshape(m_cand, n_s).all(axis=1)
        )
        # Reject arcs that turn more than ~66 deg away from goal (unwrapped, so tight
        # small-radius loops cannot wrap around 2*pi to dodge a dead-end wall).
        arc_turn = np.abs(wt[:, -1] - np.float32(goal_yaw))
        feasible = ok_arc & (arc_turn <= np.float32(1.15))
        if not np.any(feasible):
            if min_probe_m > base_probe_m + 1e-3:
                return solve(
                    obstacles, goal_yaw, goal_dist,
                    v_cur=min(float(v_cur), 0.50), w_cur=w_cur,
                    v_max=min(float(v_max), 0.50), w_max=w_max, vy_max=vy_max,
                    v_floor=v_floor, w_floor=w_floor, vy_floor=vy_floor,
                    half_width=half_width, rear=rear, margin=margin,
                    braking=braking, hold=hold, stop_line=stop_line,
                    horizon_s=horizon_s, steps=steps,
                    nominal_v=(min(float(nominal_v), 0.50) if nominal_v is not None else None),
                    nominal_w=nominal_w, side_coverage=side_coverage,
                    dv_max=dv_max, dw_max=dw_max,
                )
            return None
        # Braking-distance check against actual travel before any obstacle inside body_r.
        stop_dist = (v_cand * v_cand) / np.float32(2.0 * max(0.1, braking)) + v_cand * np.float32(hold)
        arc_len = total_dist + np.maximum(np.float32(0.0), clearance)
        feasible &= stop_dist <= arc_len + np.float32(0.05)
        if not np.any(feasible):
            return None
    else:
        clearance = np.full(len(v_cand), np.float32(2.0), dtype=np.float32)
        step_clearance = np.full((len(v_cand), n_steps), np.float32(2.0), dtype=np.float32)
        feasible = np.ones(len(v_cand), dtype=bool)

    # Open-space fast path: if the nominal PD-damped tracking command
    # (nominal_v, nominal_w) is collision-free with comfortable clearance
    # (>= 0.22 m beyond body_r), preserve exact straight-line PD tracking!
    if nominal_v is not None and nominal_w is not None and v_min_exec <= nominal_v <= v_max:
        nom_mask = (feasible
                    & (np.abs(v_cand - np.float32(nominal_v)) <= np.float32(1e-3))
                    & (np.abs(w_cand - np.float32(nominal_w)) <= np.float32(1e-3))
                    & (np.abs(vy_cand) <= np.float32(1e-4)))
        if nom_mask.any():
            ni = int(np.flatnonzero(nom_mask)[0])
            if float(clearance[ni]) >= 0.22:
                return DwaResult(
                    vx=min(v_max, max(0.0, float(nominal_v))),
                    wz=max(-w_max, min(w_max, float(nominal_w))),
                    min_clearance_m=float(clearance[ni]),
                    end_heading_err=0.0,
                    vy=0.0,
                )

    idx_ok = np.flatnonzero(feasible)
    v_ok = v_cand[idx_ok]
    vy_ok = vy_cand[idx_ok]
    w_ok = w_cand[idx_ok]
    cl_ok = clearance[idx_ok]
    f_e = f_end[idx_ok]
    r_e = r_end[idx_ok]
    th_e = th_end[idx_ok]

    gx = float(goal_dist) * math.cos(float(goal_yaw))
    gy = -float(goal_dist) * math.sin(float(goal_yaw))
    dx_g = np.float32(gx) - f_e
    dy_g = np.float32(gy) - r_e
    # Compare rollout end heading directly against goal_yaw (singularity-free
    # even when goal_dist is short, preventing S-curve phase flips).
    g_yaw = np.float32(goal_yaw)
    head_err = np.abs(np.arctan2(np.sin(g_yaw - th_e), np.cos(g_yaw - th_e)))
    dist_norm = np.hypot(dx_g, dy_g) / np.float32(max(0.25, float(goal_dist)))

    # Exponential clearance cost with a tight 0.14 m decay: strongly pulls away
    # from close doorframes/posts (< 0.22 m) without pushing the robot off-center
    # in a 1.5 m hallway where walls/cabinets are > 0.35 m clear.
    clear_cost = np.mean(np.exp(-np.clip(step_clearance[idx_ok], 0.0, 1.5) / np.float32(0.14)), axis=1)

    # Penalize turning toward an unobservable blind side (low side_coverage).
    left_cov, right_cov = float(side_coverage[0]), float(side_coverage[1])
    blind_cost = np.zeros_like(w_ok)
    if left_cov < 0.35:
        blind_cost = np.where(w_ok > 0.0, blind_cost + np.float32(1.5 * (0.35 - left_cov)) * w_ok, blind_cost)
    if right_cov < 0.35:
        blind_cost = np.where(w_ok < 0.0, blind_cost + np.float32(1.5 * (0.35 - right_cov)) * (-w_ok), blind_cost)

    vel_cost = np.float32(1.0) - v_ok / np.float32(max(1e-4, v_max))
    dv_norm = (v_ok - np.float32(v_cur)) / np.float32(max(0.1, v_max))
    w_scale = np.float32(max(0.2, w_max))
    dw_norm = (w_ok - np.float32(w_cur)) / w_scale
    w_ref = np.float32(nominal_w if nominal_w is not None else 0.0)
    w_ref_err = (w_ok - w_ref) / w_scale
    # Track PD-damped nominal_w instead of heavy dw^2 (which adds phase lag & S-waves).
    smooth_cost = (
        np.float32(0.20) * (dv_norm * dv_norm)
        + np.float32(0.10) * (dw_norm * dw_norm)
        + np.float32(0.60) * (w_ref_err * w_ref_err)
    )

    vy_cost = (
        np.float32(0.15) * (vy_ok / np.float32(max(1e-4, vy_cap))) ** 2
        if vy_cap > 1e-4 else np.float32(0.0)
    )
    total_cost = (
        np.float32(1.60) * head_err
        + np.float32(1.50) * dist_norm
        + np.float32(1.35) * clear_cost
        + np.float32(0.30) * vel_cost
        + vy_cost
        + blind_cost
        + smooth_cost
    )
    best_i = int(np.argmin(total_cost))
    vx_out = min(v_max, max(0.0, float(v_ok[best_i])))
    vy_out = max(-vy_cap, min(vy_cap, float(vy_ok[best_i]))) if vy_cap > 1e-4 else 0.0
    wz_out = max(-w_max, min(w_max, float(w_ok[best_i])))
    return DwaResult(
        vx=vx_out,
        wz=wz_out,
        min_clearance_m=float(cl_ok[best_i]),
        end_heading_err=float(head_err[best_i]),
        vy=vy_out,
    )
