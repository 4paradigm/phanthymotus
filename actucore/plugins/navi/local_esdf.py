"""Zero-dependency 3 m x 3 m rolling local ESDF costmap.

Maintains a body-centered 60x60 (5 cm) rolling obstacle grid propagated by
odometry and decayed over time (2.5 s) so narrow-FOV RGB-D robots retain
recently-seen side/doorframe obstacles even without 2D LiDAR, while dynamic
people clear automatically.  Used to choose the clearer rotation side when
CBF-DWA cannot find a forward trajectory (pure NumPy + optional cv2 EDT).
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

    def _sample_points(self, pts: list[tuple[float, float]]) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        gx = np.floor(arr[:, 0] / _RES_M + _HALF).astype(np.int32)
        gy = np.floor(arr[:, 1] / _RES_M + _HALF).astype(np.int32)
        in_g = (gx >= 0) & (gx < _GRID_N) & (gy >= 0) & (gy < _GRID_N)
        return np.where(in_g, self._esdf[np.clip(gy, 0, _GRID_N - 1), np.clip(gx, 0, _GRID_N - 1)], _MAX_DIST_M)

    def open_turn_sign(self, radius_m: float, safety_margin_m: float = 0.08, *,
                       prev_sign: int = 0, goal_yaw_rad: float | None = None) -> float | None:
        """Return +1.0 (left) or -1.0 (right) for the clearer side when front is blocked."""
        r = max(0.15, float(radius_m))
        y0 = max(0.35, r + 0.07)
        xs = (0.15, 0.30, max(0.45, r + 0.15))
        ys = (y0, y0 + 0.15, y0 + 0.30)
        left_pts = [(x, y) for x in xs for y in ys]
        right_pts = [(x, -y) for x in xs for y in ys]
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
