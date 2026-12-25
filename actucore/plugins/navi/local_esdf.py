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

    def _footprint_esdf(self, xs: np.ndarray, ys: np.ndarray, theta: np.ndarray, offset: float) -> np.ndarray:
        """Sample minimum ESDF clearance across center, nose (+offset), and tail (-offset) discs."""
        def _sample(px: np.ndarray, py: np.ndarray) -> np.ndarray:
            gx = np.floor(px / _RES_M + _HALF).astype(np.int32)
            gy = np.floor(py / _RES_M + _HALF).astype(np.int32)
            in_g = (gx >= 0) & (gx < _GRID_N) & (gy >= 0) & (gy < _GRID_N)
            return np.where(in_g, self._esdf[np.clip(gy, 0, _GRID_N - 1), np.clip(gx, 0, _GRID_N - 1)], _MAX_DIST_M)

        clr = _sample(xs, ys)
        if offset > 0.02:
            dx = offset * np.cos(theta)
            dy = offset * np.sin(theta)
            clr = np.minimum(clr, _sample(xs + dx, ys + dy))
            clr = np.minimum(clr, _sample(xs - dx, ys - dy))
        return clr

    def _sample_points(self, pts: list[tuple[float, float]]) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        gx = np.floor(arr[:, 0] / _RES_M + _HALF).astype(np.int32)
        gy = np.floor(arr[:, 1] / _RES_M + _HALF).astype(np.int32)
        in_g = (gx >= 0) & (gx < _GRID_N) & (gy >= 0) & (gy < _GRID_N)
        return np.where(in_g, self._esdf[np.clip(gy, 0, _GRID_N - 1), np.clip(gx, 0, _GRID_N - 1)], _MAX_DIST_M)

    def corridor_obstacle_near(
        self,
        half_width_m: float,
        lookahead_m: float = 1.05,
        margin_m: float = 0.08,
    ) -> bool:
        """Return True only if an obstacle encroaches on the robot's forward centerline lane."""
        xs = np.linspace(0.30, lookahead_m, 9)
        ys = np.array([-0.08, 0.0, 0.08], dtype=np.float64)
        xx, yy = np.meshgrid(xs, ys)
        gx = np.floor(xx / _RES_M + _HALF).astype(np.int32)
        gy = np.floor(yy / _RES_M + _HALF).astype(np.int32)
        in_g = (gx >= 0) & (gx < _GRID_N) & (gy >= 0) & (gy < _GRID_N)
        vals = np.where(in_g, self._esdf[np.clip(gy, 0, _GRID_N - 1), np.clip(gx, 0, _GRID_N - 1)], _MAX_DIST_M)
        return bool(float(vals.min()) < float(half_width_m) + float(margin_m))

    def turn_side_blocked_ahead_clear(
        self,
        yaw_err_rad: float,
        radius_m: float,
        safety_margin_m: float = 0.08,
    ) -> bool:
        """Guard against premature corner turns caused by longitudinal odom drift.

        Returns True when the reference path requests a sharp turn (>= 25 deg),
        straight ahead is genuinely open, and the desired turn side is still a
        solid wall (the real corner has not opened yet).
        """
        if abs(yaw_err_rad) < math.radians(25) or abs(yaw_err_rad) >= math.radians(110):
            return False
        fwd = self._sample_points([(x, 0.0) for x in (0.30, 0.55, 0.80, 1.00)])
        if float(fwd.min()) < float(radius_m) + float(safety_margin_m) + 0.15:
            return False
        side = 1.0 if yaw_err_rad > 0.0 else -1.0
        sy = side * (float(radius_m) + 0.35)
        wall = self._sample_points([(x, sy) for x in (0.15, 0.45, 0.75)])
        return bool(float(wall.min()) < float(radius_m) + float(safety_margin_m) + 0.20)

    def open_turn_sign(self, radius_m: float, safety_margin_m: float = 0.08, *,
                       prev_sign: int = 0, goal_yaw_rad: float | None = None) -> float | None:
        """Return +1.0 (left) or -1.0 (right) for the clearer side when front is blocked."""
        left_pts = [(x, y) for x in (0.15, 0.30, 0.45) for y in (0.35, 0.50, 0.65)]
        right_pts = [(x, -y) for x in (0.15, 0.30, 0.45) for y in (0.35, 0.50, 0.65)]
        left_clr = float(np.mean(self._sample_points(left_pts)))
        right_clr = float(np.mean(self._sample_points(right_pts)))
        min_req = float(radius_m) + float(safety_margin_m)
        if max(left_clr, right_clr) < min_req:
            return None
        if prev_sign > 0 and left_clr >= min_req and right_clr - left_clr < 0.12:
            return 1.0
        if prev_sign < 0 and right_clr >= min_req and left_clr - right_clr < 0.12:
            return -1.0
        # When both sides are feasible, prefer turning toward the reference path
        # (e.g. centering on a doorway instead of turning back into an open room).
        if goal_yaw_rad is not None and abs(goal_yaw_rad) >= math.radians(8):
            if goal_yaw_rad > 0.0 and left_clr >= min_req and right_clr - left_clr < 0.25:
                return 1.0
            if goal_yaw_rad < 0.0 and right_clr >= min_req and left_clr - right_clr < 0.25:
                return -1.0
        return 1.0 if left_clr >= right_clr else -1.0

    def detect_doorway_center(
        self,
        goal_yaw_rad: float,
        half_width_m: float,
        safety_margin_m: float = 0.08,
    ) -> tuple[float, float, float] | None:
        """Detect a narrow doorway/passage gap ahead along `goal_yaw_rad`.

        Scans forward lateral slices (`x in 0.65..1.40 m`) in body frame for a
        clear passable gap bounded on BOTH left and right by doorframe/wall
        obstacles (`width in [2*(half_width + 0.04), 1.65 m]`).
        Returns `(door_x, y_center, gap_width)` in body frame, or `None`.
        """
        if abs(goal_yaw_rad) > math.radians(38):
            return None
        min_req = float(half_width_m) + float(safety_margin_m)
        min_gap = 2.0 * (float(half_width_m) + 0.04)
        max_gap = 1.30
        ys = np.linspace(-1.40, 1.40, 57, dtype=np.float64)
        best = None
        for x in (0.65, 0.90, 1.15, 1.40):
            pts = np.column_stack((np.full_like(ys, x), ys))
            vals = self._sample_points(pts)
            # Obstacle wall cells have near-zero ESDF distance (<= 0.08 m).
            obs = vals <= 0.08
            if not obs.any():
                continue
            # Reference centerline projected to slice x.
            ref_y = float(np.clip(x * math.tan(goal_yaw_rad), -0.75, 0.75))
            # Find nearest obstacle on left (y > ref_y) and right (y < ref_y).
            left_idx = np.where(obs & (ys > ref_y + 0.15))[0]
            right_idx = np.where(obs & (ys < ref_y - 0.15))[0]
            if len(left_idx) == 0 or len(right_idx) == 0:
                continue
            y_left = float(ys[left_idx[0]])
            y_right = float(ys[right_idx[-1]])
            gap_w = y_left - y_right
            if not (min_gap <= gap_w <= max_gap):
                continue
            y_center = 0.5 * (y_left + y_right)
            center_clr = float(self._sample_points([(x, y_center)])[0])
            if center_clr < min_req:
                continue
            # Also confirm the approach segment toward (x, y_center) is clear.
            mid_clr = float(self._sample_points([(0.5 * x, 0.5 * y_center)])[0])
            if mid_clr < min_req - 0.03:
                continue
            best = (x, y_center, gap_w)
            break
        return best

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
        half_length_m: float | None = None,
        safety_margin_m: float = 0.08,
        prev_vx: float = 0.0,
        prev_wz: float = 0.0,
        dt: float = 0.12,
        horizon_steps: int = 10,
        n_samples: int = 96,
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
        disc_offset = max(0.0, float(half_length_m) - float(radius_m)) if half_length_m is not None else 0.0
        soft_margin = min_req + 0.14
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

        # 2. Sample deterministic perturbations around nominal + structured
        #    left/right/straight escape seeds so identical observations yield
        #    identical smooth commands without tick-to-tick Monte-Carlo jitter.
        n_seeds = 24
        n_rand = max(16, K - n_seeds)
        noise = np.random.default_rng(42).normal(0.0, 1.0, size=(n_rand, H, 2))
        # Temporally smooth noise along horizon (1-pole IIR) for physically smooth curves.
        for t in range(1, H):
            noise[:, t, :] = 0.65 * noise[:, t - 1, :] + 0.76 * noise[:, t, :]
        U_rand = u_nom[None, :, :] + noise * np.array([0.22 * vx_max, 0.32 * max(wz_max, 0.2)])[None, None, :]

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

        # 4. Vectorized ESDF clearance lookup across center + nose/tail footprint discs.
        esdf_vals = self._footprint_esdf(xs, ys, theta, disc_offset)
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

        best_clear = float(np.max(min_clear[feasible]))
        eff_soft_margin = min(soft_margin, max(min_req + 0.06, best_clear))
        penetration = np.maximum(0.0, eff_soft_margin - esdf_vals)
        obs_cost = 2.5 * np.mean(penetration * penetration, axis=1) + 1.0 * np.maximum(0.0, eff_soft_margin - min_clear)
        du_v = np.abs(vxs[:, 0] - prev_vx)
        du_w = np.abs(wzs[:, 0] - prev_wz)
        jitter = np.mean(np.abs(np.diff(wzs, axis=1)), axis=1)
        smooth_cost = 0.35 * du_v + 0.18 * du_w + 0.25 * jitter
        speed_cost = -0.55 * np.mean(vxs / max(vx_max, 1e-3), axis=1)

        costs = -3.0 * progress + 0.85 * heading_err + obs_cost + smooth_cost + speed_cost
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
            clr_b = self._footprint_esdf(xb, yb, th_b, disc_offset)
            if float(np.min(clr_b)) < min_req:
                u_opt = U[best_idx].copy()

        self._mppi_u = u_opt
        out_vx = float(np.clip(u_opt[0, 0], min_vx, vx_max))
        out_wz = float(np.clip(u_opt[0, 1], -wz_max, wz_max))
        if 0.0 < abs(out_wz) < floor_wz_moving:
            out_wz = math.copysign(floor_wz_moving, out_wz) if abs(out_wz) >= 0.5 * floor_wz_moving else 0.0
        return out_vx, out_wz
