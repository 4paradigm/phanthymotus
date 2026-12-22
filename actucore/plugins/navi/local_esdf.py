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

    def reset(self):
        self._stamps.fill(-1e9)
        self._esdf.fill(_MAX_DIST_M)
        self._last_t = 0.0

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
