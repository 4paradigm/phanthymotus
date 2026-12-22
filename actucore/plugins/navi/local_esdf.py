"""Zero-dependency 3 m x 3 m rolling local ESDF costmap + vectorized arc planner.

Maintains a body-centered 60x60 (5 cm) rolling obstacle grid propagated by
odometry and decayed over time (2.5 s) so narrow-FOV RGB-D robots retain
recently-seen side/doorframe obstacles even without 2D LiDAR, while dynamic
people clear automatically.  Evaluates curvature-regulated forward arcs over a
1.2 s horizon in < 1 ms (pure NumPy + optional cv2.distanceTransform).
"""
from __future__ import annotations

import math
import numpy as np


_GRID_N = 60
_HALF = _GRID_N // 2
_RES_M = 0.05
_MAX_DIST_M = 1.50
_MAX_DIST_CELLS = int(round(_MAX_DIST_M / _RES_M))


def _esdf_meters(occupied: np.ndarray) -> np.ndarray:
    """Exact 2D Euclidean distance field (meters) to nearest occupied cell."""
    if not occupied.any():
        return np.full(occupied.shape, _MAX_DIST_M, dtype=np.float32)
    try:
        import cv2
        if hasattr(cv2, "distanceTransform"):
            free = (~occupied).astype(np.uint8)
            dist = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            return np.minimum(dist * np.float32(_RES_M), np.float32(_MAX_DIST_M))
    except Exception:
        pass
    # Pure-NumPy bounded 2D EDT fallback (exact up to _MAX_DIST_CELLS).
    h, w = occupied.shape
    r = _MAX_DIST_CELLS
    cap_sq = np.float32((r + 1) * (r + 1))
    g = np.full((h, w), cap_sq, dtype=np.float32)
    for dy in range(min(r, h - 1), 0, -1):
        d2 = np.float32(dy * dy)
        g[dy:][occupied[:-dy]] = d2
        g[:-dy][occupied[dy:]] = d2
    g[occupied] = np.float32(0.0)
    out = g.copy()
    for dx in range(1, min(r, w - 1) + 1):
        d2 = np.float32(dx * dx)
        np.minimum(out[:, dx:], g[:, :-dx] + d2, out=out[:, dx:])
        np.minimum(out[:, :-dx], g[:, dx:] + d2, out=out[:, :-dx])
    return np.minimum(np.sqrt(out) * np.float32(_RES_M), np.float32(_MAX_DIST_M))


class LocalEsdf:
    """Body-centered rolling occupancy + ESDF grid (forward=+x, left=+y)."""

    def __init__(self, *, decay_s: float = 2.5):
        self.decay_s = float(decay_s)
        self._stamps = np.full((_GRID_N, _GRID_N), -1e9, dtype=np.float64)
        self._esdf = np.full((_GRID_N, _GRID_N), _MAX_DIST_M, dtype=np.float32)
        self._last_t = 0.0
        self._mppi_u = None  # (H, 2) warm-started [vx, wz] control sequence
        self._mppi_rng = np.random.default_rng(42)

    def reset(self):
        self._stamps.fill(-1e9)
        self._esdf.fill(_MAX_DIST_M)
        self._last_t = 0.0
        self._mppi_u = None

    def update(self, body_points: np.ndarray | None, *,
               odom_delta: tuple[float, float, float] = (0.0, 0.0, 0.0),
               now_s: float | None = None):
        """Propagate remembered cells by `odom_delta` (dx, dy, dyaw), stamp live points, refresh ESDF."""
        t = float(now_s) if now_s is not None else (self._last_t + 0.1)
        self._last_t = t
        cutoff = t - self.decay_s
        dx, dy, dyaw = odom_delta

        # Propagate surviving cells into the new body frame: p_new = R(-dyaw) @ (p_old - [dx, dy]).
        alive = self._stamps >= cutoff
        if alive.any() and (abs(dx) > 1e-4 or abs(dy) > 1e-4 or abs(dyaw) > 1e-4):
            iy, ix = np.nonzero(alive)
            stamps_alive = self._stamps[iy, ix]
            ox = (ix - _HALF + 0.5) * _RES_M - dx
            oy = (iy - _HALF + 0.5) * _RES_M - dy
            c, s = math.cos(-dyaw), math.sin(-dyaw)
            nx = c * ox - s * oy
            ny = s * ox + c * oy
            nix = np.floor(nx / _RES_M + _HALF).astype(np.int32)
            niy = np.floor(ny / _RES_M + _HALF).astype(np.int32)
            in_bounds = (nix >= 0) & (nix < _GRID_N) & (niy >= 0) & (niy < _GRID_N)
            new_stamps = np.full((_GRID_N, _GRID_N), -1e9, dtype=np.float64)
            if in_bounds.any():
                np.maximum.at(new_stamps, (niy[in_bounds], nix[in_bounds]), stamps_alive[in_bounds])
            self._stamps = new_stamps
        elif not alive.any():
            self._stamps.fill(-1e9)
        else:
            self._stamps[~alive] = -1e9

        # Stamp current live obstacle points (body frame: col 0 = forward x, col 1 = left y).
        if body_points is not None and len(body_points):
            pts = np.asarray(body_points, dtype=np.float64)
            if pts.ndim == 2 and pts.shape[1] >= 2:
                finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
                pts = pts[finite]
                if len(pts):
                    px = np.floor(pts[:, 0] / _RES_M + _HALF).astype(np.int32)
                    py = np.floor(pts[:, 1] / _RES_M + _HALF).astype(np.int32)
                    ok = (px >= 0) & (px < _GRID_N) & (py >= 0) & (py < _GRID_N)
                    if ok.any():
                        self._stamps[py[ok], px[ok]] = t

        self._esdf = _esdf_meters(self._stamps >= cutoff)
        return self._esdf

    def best_smooth_arc(
        self,
        goal_dist_m: float,
        goal_yaw_rad: float,
        *,
        vx_max: float,
        wz_max: float,
        floor_vx: float = 0.0,
        floor_wz_moving: float = 0.0,
        radius_m: float = 0.30,
        safety_margin_m: float = 0.08,
        prev_vx: float = 0.0,
        prev_wz: float = 0.0,
        horizon_s: float = 1.5,
    ) -> tuple[float, float] | None:
        """Vectorized curvature-regulated MPPI/RPP arc rollout over the rolling ESDF.

        Returns smooth `(vx, wz)` if a collision-free forward/curving arc exists,
        else `None` (caller falls back to in-place pivot / sidestep / brake).
        """
        if vx_max <= 0.0 or goal_dist_m <= 0.05 or abs(goal_yaw_rad) > math.radians(85):
            return None

        # Build candidate (vx, wz) lattice: curvature-regulated speeds across steering angles.
        wz_grid = np.linspace(-wz_max, wz_max, 15, dtype=np.float64)
        if wz_max > 0.0 and 0.0 not in wz_grid:
            wz_grid = np.append(wz_grid, 0.0)
        cand_vx = []
        cand_wz = []
        for wz in wz_grid:
            awz = abs(float(wz))
            if 0.0 < awz < floor_wz_moving:
                continue
            # Regulated Pure Pursuit curvature slowdown: slow smoothly into sharper arcs.
            v_curv = vx_max / (1.0 + 1.4 * awz)
            v_goal = min(v_curv, max(floor_vx, 0.85 * goal_dist_m))
            for scale in (1.0, 0.65, 0.40):
                vx = v_goal * scale
                if vx < max(0.05, floor_vx):
                    continue
                cand_vx.append(vx)
                cand_wz.append(float(wz))
        if not cand_vx:
            return None

        vxs = np.asarray(cand_vx, dtype=np.float64)
        wzs = np.asarray(cand_wz, dtype=np.float64)
        n_steps = 10
        # Evaluate every curvature over the same lookahead arc length so slowing down
        # straight toward an obstacle never hides the obstacle ahead of the robot.
        arc_len = min(max(0.75, vx_max * horizon_s), max(0.35, goal_dist_m))
        s_grid = np.linspace(arc_len / n_steps, arc_len, n_steps, dtype=np.float64)[None, :]  # (1, T)
        kappa = wzs[:, None] / np.maximum(vxs[:, None], 1e-4)  # curvature rad/m
        theta = kappa * s_grid
        straight = np.abs(kappa) < 1e-4
        safe_k = np.where(straight, 1.0, kappa)
        xs = np.where(straight, s_grid, np.sin(theta) / safe_k)
        ys = np.where(straight, 0.0, (1.0 - np.cos(theta)) / safe_k)

        # Sample rolling ESDF along every rollout step.
        gx = np.floor(xs / _RES_M + _HALF).astype(np.int32)
        gy = np.floor(ys / _RES_M + _HALF).astype(np.int32)
        in_grid = (gx >= 0) & (gx < _GRID_N) & (gy >= 0) & (gy < _GRID_N)
        gx_c = np.clip(gx, 0, _GRID_N - 1)
        gy_c = np.clip(gy, 0, _GRID_N - 1)
        esdf_vals = np.where(in_grid, self._esdf[gy_c, gx_c], _MAX_DIST_M)
        min_clear = np.min(esdf_vals, axis=1)

        min_req = float(radius_m + safety_margin_m)
        feasible = min_clear >= min_req
        if not feasible.any():
            return None

        # Score feasible arcs: goal progress + heading alignment + ESDF clearance + smoothness.
        goal_x = min(goal_dist_m, 2.0) * math.cos(goal_yaw_rad)
        goal_y = min(goal_dist_m, 2.0) * math.sin(goal_yaw_rad)
        end_x = xs[:, -1]
        end_y = ys[:, -1]
        end_yaw = theta[:, -1]
        dist_now = math.hypot(goal_x, goal_y)
        dist_end = np.hypot(goal_x - end_x, goal_y - end_y)
        progress = dist_now - dist_end
        heading_err = np.abs(np.arctan2(np.sin(goal_yaw_rad - end_yaw), np.cos(goal_yaw_rad - end_yaw)))
        end_clear = esdf_vals[:, -1]
        clearance_bonus = 1.4 * np.minimum(0.60, min_clear - min_req) + 1.2 * np.minimum(0.60, end_clear - min_req)
        smooth_pen = 0.20 * np.abs(vxs - prev_vx) + 0.12 * np.abs(wzs - prev_wz)

        speed_bonus = 0.45 * (vxs / max(vx_max, 1e-3))
        scores = 2.0 * progress + speed_bonus - 0.35 * heading_err + clearance_bonus - smooth_pen
        scores = np.where(feasible, scores, -1e9)
        best = int(np.argmax(scores))
        if scores[best] <= -1e8:
            return None
        return float(vxs[best]), float(wzs[best])

    def mppi_step(
        self,
        goal_dist_m: float,
        goal_yaw_rad: float,
        *,
        vx_max: float,
        wz_max: float,
        floor_vx: float = 0.0,
        floor_wz_moving: float = 0.0,
        radius_m: float = 0.30,
        safety_margin_m: float = 0.08,
        prev_vx: float = 0.0,
        prev_wz: float = 0.0,
        dt: float = 0.12,
        horizon_steps: int = 12,
        n_samples: int = 192,
        temperature: float = 0.45,
    ) -> tuple[float, float] | None:
        """Vectorized Model Predictive Path Integral (MPPI) local controller over the rolling ESDF.

        Maintains a warm-started `(H, 2)` control sequence `[vx, wz]` across ticks for
        temporal continuity under narrow-FOV RGB-D perception, blends feasible rollouts
        with softmax weights, and guards against bimodal obstacle averaging.
        Returns smooth `(vx, wz)` if any collision-free trajectory exists, else `None`.
        """
        if vx_max <= 0.0 or goal_dist_m <= 0.05 or abs(goal_yaw_rad) > math.radians(88):
            self._mppi_u = None
            return None

        H = int(horizon_steps)
        K = int(n_samples)
        min_vx = max(0.05, float(floor_vx))
        if min_vx > vx_max:
            min_vx = vx_max
        min_req = float(radius_m + safety_margin_m)
        soft_margin = min_req + 0.55
        # Scale rollout step so the horizon spans at least ~1.1 m at nominal speed
        # (prevents slow straight rollouts from stopping short of a 0.7-1.0 m obstacle).
        eff_dt = max(float(dt), min(0.22, 1.15 / (max(vx_max, 0.20) * H)))

        # 1. Warm-start nominal control sequence shifted forward by one control tick.
        if self._mppi_u is None or self._mppi_u.shape != (H, 2):
            v_init = min(vx_max, max(min_vx, 0.85 * goal_dist_m))
            w_init = float(np.clip(goal_yaw_rad * 0.9, -wz_max, wz_max))
            u_nom = np.empty((H, 2), dtype=np.float64)
            u_nom[:, 0] = v_init
            u_nom[:, 1] = w_init
        else:
            u_nom = np.empty((H, 2), dtype=np.float64)
            u_nom[:-1] = self._mppi_u[1:]
            u_nom[-1] = self._mppi_u[-1]

        # 2. Sample Gaussian perturbations around nominal + deterministic left/right/straight
        #    escape seeds so symmetric front obstacles always have feasible escape rollouts.
        n_seeds = 24
        n_rand = max(16, K - n_seeds)
        noise = self._mppi_rng.normal(0.0, 1.0, size=(n_rand, H, 2))
        # Temporally smooth noise along horizon (1-pole IIR) for physically smooth curves.
        for t in range(1, H):
            noise[:, t, :] = 0.65 * noise[:, t - 1, :] + 0.76 * noise[:, t, :]
        U_rand = u_nom[None, :, :] + noise * np.array([0.35 * vx_max, 0.55 * max(wz_max, 0.2)])[None, None, :]

        seed_wzs = np.linspace(-wz_max, wz_max, n_seeds, dtype=np.float64)
        U_seed = np.empty((n_seeds, H, 2), dtype=np.float64)
        for i, sw in enumerate(seed_wzs):
            sv = vx_max / (1.0 + 1.3 * abs(float(sw)))
            sv = min(sv, max(min_vx, 0.9 * goal_dist_m))
            U_seed[i, :, 0] = max(min_vx, sv)
            # First half turns to clear obstacle, second half gently straightens toward goal.
            U_seed[i, : H // 2, 1] = sw
            U_seed[i, H // 2 :, 1] = 0.35 * sw

        U = np.concatenate((U_rand, U_seed), axis=0)
        U[:, :, 0] = np.clip(U[:, :, 0], min_vx, vx_max)
        U[:, :, 1] = np.clip(U[:, :, 1], -wz_max, wz_max)

        # 3. Vectorized kinematic rollout in body frame (forward=+x, left=+y).
        vxs = U[:, :, 0]
        wzs = U[:, :, 1]
        theta = np.cumsum(wzs * eff_dt, axis=1)
        xs = np.cumsum(vxs * np.cos(theta) * eff_dt, axis=1)
        ys = np.cumsum(vxs * np.sin(theta) * eff_dt, axis=1)

        # 4. Vectorized ESDF clearance lookup.
        gx = np.floor(xs / _RES_M + _HALF).astype(np.int32)
        gy = np.floor(ys / _RES_M + _HALF).astype(np.int32)
        in_grid = (gx >= 0) & (gx < _GRID_N) & (gy >= 0) & (gy < _GRID_N)
        esdf_vals = np.where(
            in_grid,
            self._esdf[np.clip(gy, 0, _GRID_N - 1), np.clip(gx, 0, _GRID_N - 1)],
            _MAX_DIST_M,
        )
        min_clear = np.min(esdf_vals, axis=1)
        feasible = min_clear >= min_req
        if not feasible.any():
            self._mppi_u = None
            return None

        # 5. Unified continuous cost (goal progress + heading + soft ESDF field + smoothness).
        goal_x = min(goal_dist_m, 2.2) * math.cos(goal_yaw_rad)
        goal_y = min(goal_dist_m, 2.2) * math.sin(goal_yaw_rad)
        dist_now = math.hypot(goal_x, goal_y)
        dist_end = np.hypot(goal_x - xs[:, -1], goal_y - ys[:, -1])
        progress = dist_now - dist_end
        heading_err = np.abs(np.arctan2(np.sin(goal_yaw_rad - theta[:, -1]), np.cos(goal_yaw_rad - theta[:, -1])))

        penetration = np.maximum(0.0, soft_margin - esdf_vals)
        obs_cost = 4.5 * np.mean(penetration * penetration, axis=1) + 1.8 * np.maximum(0.0, soft_margin - min_clear)
        du_v = np.abs(vxs[:, 0] - prev_vx)
        du_w = np.abs(wzs[:, 0] - prev_wz)
        jitter = np.mean(np.abs(np.diff(wzs, axis=1)), axis=1)
        smooth_cost = 0.35 * du_v + 0.18 * du_w + 0.25 * jitter
        speed_cost = -0.55 * np.mean(vxs / max(vx_max, 1e-3), axis=1)

        costs = -3.0 * progress + 0.45 * heading_err + obs_cost + smooth_cost + speed_cost
        costs = np.where(feasible, costs, np.inf)

        # 6. Softmax MPPI weighted average + bimodal collision guard.
        best_idx = int(np.argmin(costs))
        c_min = float(costs[best_idx])
        if not math.isfinite(c_min):
            self._mppi_u = None
            return None
        weights = np.where(feasible, np.exp(-np.clip((costs - c_min) / max(temperature, 1e-3), 0.0, 50.0)), 0.0)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            u_opt = U[best_idx].copy()
        else:
            u_opt = np.tensordot(weights / w_sum, U, axes=(0, 0))
            # Bimodal safety check: if blending left + right trajectories passes through
            # a front obstacle, fall back to the single best feasible trajectory.
            th_b = np.cumsum(u_opt[:, 1] * eff_dt)
            xb = np.cumsum(u_opt[:, 0] * np.cos(th_b) * eff_dt)
            yb = np.cumsum(u_opt[:, 0] * np.sin(th_b) * eff_dt)
            gxb = np.floor(xb / _RES_M + _HALF).astype(np.int32)
            gyb = np.floor(yb / _RES_M + _HALF).astype(np.int32)
            in_b = (gxb >= 0) & (gxb < _GRID_N) & (gyb >= 0) & (gyb < _GRID_N)
            clr_b = np.where(
                in_b,
                self._esdf[np.clip(gyb, 0, _GRID_N - 1), np.clip(gxb, 0, _GRID_N - 1)],
                _MAX_DIST_M,
            )
            if float(np.min(clr_b)) < min_req:
                u_opt = U[best_idx].copy()

        self._mppi_u = u_opt
        out_vx = float(np.clip(u_opt[0, 0], min_vx, vx_max))
        out_wz = float(np.clip(u_opt[0, 1], -wz_max, wz_max))
        if 0.0 < abs(out_wz) < floor_wz_moving:
            out_wz = math.copysign(floor_wz_moving, out_wz) if abs(out_wz) >= 0.5 * floor_wz_moving else 0.0
        return out_vx, out_wz
