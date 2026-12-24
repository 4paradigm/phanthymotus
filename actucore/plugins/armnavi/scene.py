"""Lightweight depth-based tabletop & obstacle perception for `armnavi` (ROS-free).

Runs purely on NumPy (~2–10 ms per depth frame on ARM/x86 CPUs without blocking
the 15 Hz control loop):
1. Strided back-projection of the aligned depth image into the robot control frame
   using live `Intrinsics` + `Extrinsics` (including dynamic head mounts).
2. Self-arm filtering: removes depth points near the robot's own shoulder-to-flange
   chain and end-effector envelope so the arm is never mistaken for an obstacle.
3. Automatic supporting tabletop detection (`table_z_m` + `table_front_x_m`):
   vectorized Z-histogram + 3x3 covariance flatness verification + rolling median
   smoothing. Eliminates manual `min_table_z_m` entry on upper-body frames
   (`torso_link`) and exposes the measured table front edge for safe pre-lift.
4. Above-table obstacle clustering + short-term occupancy memory (2.5 s TTL):
   merges above-table depth voxels and non-target VOP objects into compact
   bounding spheres (`<= 12`) that survive brief occlusion as the arm approaches.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

from .camera import CameraGeometryError, Extrinsics, Intrinsics, resolve_body_from_camera


@dataclass(frozen=True)
class TableSurface:
    """Detected supporting horizontal surface in the robot control frame."""

    z_m: float
    front_x_m: float
    back_x_m: float
    min_y_m: float
    max_y_m: float
    inliers: int
    confidence: float

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "z_m": round(float(self.z_m), 4),
            "front_x_m": round(float(self.front_x_m), 4),
            "back_x_m": round(float(self.back_x_m), 4),
            "min_y_m": round(float(self.min_y_m), 4),
            "max_y_m": round(float(self.max_y_m), 4),
            "inliers": int(self.inliers),
            "confidence": round(float(self.confidence), 3),
        }


@dataclass(frozen=True)
class ObstacleSphere:
    """Compact 3D obstacle bounding sphere in the robot control frame."""

    center: tuple[float, float, float]
    radius_m: float
    label: str = "depth"
    last_seen_s: float = 0.0

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "center": [round(float(v), 4) for v in self.center],
            "radius_m": round(float(self.radius_m), 4),
            "label": self.label,
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Latest estimated tabletop + environment obstacles in the control frame."""

    frame: str
    table: TableSurface | None = None
    obstacles: tuple[ObstacleSphere, ...] = ()
    stamp_ms: int = 0
    compute_ms: float = 0.0

    def to_wire_dict(self, *, max_obstacles: int = 12) -> dict[str, Any]:
        out: dict[str, Any] = {
            "frame": self.frame,
            "stamp_ms": int(self.stamp_ms),
            "obstacles": [obs.to_wire_dict() for obs in self.obstacles[:max_obstacles]],
        }
        if self.table is not None:
            out["table"] = self.table.to_wire_dict()
        return out


def point_to_segment_distances(pts: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Vectorized Euclidean distance from `(N, 3)` points `pts` to segment `[p0, p1]`."""
    ab = p1 - p0
    ab_sq = float(np.dot(ab, ab))
    ap = pts - p0
    if ab_sq <= 1e-12:
        return np.linalg.norm(ap, axis=1)
    t = np.clip(np.dot(ap, ab) / ab_sq, 0.0, 1.0)
    proj = p0 + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def segment_to_point_distance(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    """Exact distance from 3D point `p` to closed line segment `[a, b]`."""
    ab = b - a
    ab_sq = float(np.dot(ab, ab))
    if ab_sq <= 1e-12:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / ab_sq))
    closest = a + t * ab
    return float(np.linalg.norm(p - closest))


class SceneEstimator:
    """Stateful, fast depth tabletop + obstacle extractor with short-term memory."""

    def __init__(
        self,
        *,
        stride: int = 12,
        min_depth_m: float = 0.15,
        max_depth_m: float = 2.20,
        table_bin_m: float = 0.025,
        table_band_m: float = 0.030,
        min_table_inliers: int = 60,
        table_ttl_s: float = 15.0,
        obstacle_voxel_m: float = 0.05,
        min_voxel_points: int = 2,
        obstacle_ttl_s: float = 2.5,
        max_obstacles: int = 12,
    ):
        self._stride = max(2, int(stride))
        self._min_depth_m = float(min_depth_m)
        self._max_depth_m = float(max_depth_m)
        self._table_bin_m = float(table_bin_m)
        self._table_band_m = float(table_band_m)
        self._min_table_inliers = max(12, int(min_table_inliers))
        self._table_ttl_s = float(table_ttl_s)
        self._obstacle_voxel_m = float(obstacle_voxel_m)
        self._min_voxel_points = max(1, int(min_voxel_points))
        self._obstacle_ttl_s = float(obstacle_ttl_s)
        self._max_obstacles = max(1, int(max_obstacles))

        self._table_history: deque[TableSurface] = deque(maxlen=5)
        self._table_last_s: float = 0.0
        self._cached_table: TableSurface | None = None
        self._memory: list[ObstacleSphere] = []
        self._last_snapshot: SceneSnapshot | None = None

        # Precomputed pixel coordinate cache keyed by (h, w, sy, sx)
        self._grid_cache_key: tuple[int, int, int, int] | None = None
        self._grid_u: np.ndarray | None = None
        self._grid_v: np.ndarray | None = None

    def reset(self) -> None:
        self._table_history.clear()
        self._table_last_s = 0.0
        self._cached_table = None
        self._memory.clear()
        self._last_snapshot = None

    def configure(
        self,
        *,
        min_depth_m: float | None = None,
        max_depth_m: float | None = None,
    ) -> None:
        """Update valid depth range bounds in one place."""
        if min_depth_m is not None:
            self._min_depth_m = float(min_depth_m)
        if max_depth_m is not None:
            self._max_depth_m = float(max_depth_m)

    @property
    def last_snapshot(self) -> SceneSnapshot | None:
        return self._last_snapshot

    def _subgrid_uv(self, h: int, w: int) -> tuple[int, int, np.ndarray, np.ndarray]:
        # Keep sampled pixel budget <= ~2500 even for high-res depth images
        base = self._stride
        est_n = (h // base) * (w // base)
        if est_n > 2600:
            scale = math.sqrt(est_n / 2200.0)
            base = max(base, int(math.ceil(base * scale)))
        sy = sx = max(2, base)
        key = (h, w, sy, sx)
        if self._grid_cache_key != key:
            ys = np.arange(0, h, sy, dtype=np.float32)
            xs = np.arange(0, w, sx, dtype=np.float32)
            uu, vv = np.meshgrid(xs, ys)
            self._grid_u = uu.ravel()
            self._grid_v = vv.ravel()
            self._grid_cache_key = key
        assert self._grid_u is not None and self._grid_v is not None
        return sy, sx, self._grid_u, self._grid_v

    def _detect_table(
        self,
        pts: np.ndarray,
        *,
        workspace_lower: tuple[float, float, float],
        workspace_upper: tuple[float, float, float],
        target_pos_base: np.ndarray | None,
        target_clear_radius_m: float,
    ) -> TableSurface | None:
        if pts.shape[0] < self._min_table_inliers:
            return None
        # Search forward horizontal region where a tabletop can sit
        x_lo = max(0.12, workspace_lower[0])
        x_hi = max(x_lo + 0.30, workspace_upper[0] + 0.45)
        y_lo = workspace_lower[1] - 0.25
        y_hi = workspace_upper[1] + 0.25
        z_lo = workspace_lower[2] - 0.15
        z_hi = workspace_upper[2] - 0.02
        mask = (
            (pts[:, 0] >= x_lo)
            & (pts[:, 0] <= x_hi)
            & (pts[:, 1] >= y_lo)
            & (pts[:, 1] <= y_hi)
            & (pts[:, 2] >= z_lo)
            & (pts[:, 2] <= z_hi)
        )
        if target_pos_base is not None:
            # Exclude target object itself so the top of a tall box is not mistaken for the table
            d_tgt = np.linalg.norm(pts - target_pos_base[None, :], axis=1)
            mask &= d_tgt > max(0.06, float(target_clear_radius_m))
            # Supporting surface must lie strictly below the target center (>= 2.5 cm)
            # so a uniform depth sheet passing through target_z is never mistaken for a tabletop.
            mask &= pts[:, 2] <= float(target_pos_base[2]) - 0.025

        cand = pts[mask]
        if cand.shape[0] < self._min_table_inliers:
            return None

        zs = cand[:, 2]
        z_min, z_max = float(zs.min()), float(zs.max())
        if z_max - z_min < 1e-4:
            peak_centers = [z_min]
        else:
            nbins = max(4, min(160, int(math.ceil((z_max - z_min) / self._table_bin_m))))
            counts, edges = np.histogram(zs, bins=nbins, range=(z_min, z_max))
            # Inspect top-3 Z histogram peaks to find the best valid horizontal surface
            top_idx = np.argsort(counts)[::-1][:3]
            peak_centers = [
                0.5 * (float(edges[i]) + float(edges[i + 1]))
                for i in top_idx
                if int(counts[i]) >= max(10, self._min_table_inliers // 3)
            ]

        best: TableSurface | None = None
        best_score = -1.0
        for z0 in peak_centers:
            slab = cand[np.abs(zs - z0) <= self._table_band_m]
            n_in = int(slab.shape[0])
            if n_in < self._min_table_inliers:
                continue
            # Fast flatness + horizontal-normal check via 3x3 covariance SVD
            mean = slab.mean(axis=0)
            centered = slab - mean
            cov = (centered.T @ centered) / max(1, n_in)
            eigvals, eigvecs = np.linalg.eigh(cov)
            normal = eigvecs[:, 0]
            rms_z = math.sqrt(max(0.0, float(eigvals[0])))
            if abs(float(normal[2])) < 0.88 or rms_z > 0.035:
                continue
            xs = slab[:, 0]
            ys = slab[:, 1]
            front_x = float(np.percentile(xs, 5))
            back_x = float(np.percentile(xs, 95))
            min_y = float(np.percentile(ys, 5))
            max_y = float(np.percentile(ys, 95))
            if (back_x - front_x) < 0.14 or (max_y - min_y) < 0.18:
                continue
            if target_pos_base is not None:
                tx, ty = float(target_pos_base[0]), float(target_pos_base[1])
                # A supporting tabletop must actually extend under/near the target horizontally;
                # reject small background patches far behind or off to the side of a mid-air target.
                if (
                    front_x > tx + 0.08
                    or back_x < tx - 0.12
                    or min_y > ty + 0.18
                    or max_y < ty - 0.18
                ):
                    continue
            z_med = float(np.median(slab[:, 2]))
            # Score prefers dense flat surfaces; when target is known, prefer surfaces
            # closer below the target (supporting tabletop over floor far below).
            score = float(n_in)
            if target_pos_base is not None:
                dz_below = max(0.0, float(target_pos_base[2]) - z_med)
                if dz_below <= 0.28:
                    score *= 1.8
                elif dz_below > 0.55:
                    score *= 0.4
            if score > best_score:
                best_score = score
                conf = min(1.0, n_in / max(120.0, float(self._min_table_inliers * 3)))
                best = TableSurface(
                    z_m=z_med,
                    front_x_m=front_x,
                    back_x_m=back_x,
                    min_y_m=min_y,
                    max_y_m=max_y,
                    inliers=n_in,
                    confidence=conf,
                )
        return best

    def _smooth_table(
        self,
        fresh: TableSurface | None,
        now_s: float,
        *,
        target_pos_base: np.ndarray | None = None,
    ) -> TableSurface | None:
        if fresh is not None:
            # Reject single-frame wild jumps (> 12 cm) when history already converged
            if self._cached_table is not None and abs(fresh.z_m - self._cached_table.z_m) > 0.12:
                # Allow jump if fresh is very dense or cached is aging (> 1.5 s)
                if fresh.inliers < self._min_table_inliers * 2 and (now_s - self._table_last_s) < 1.5:
                    return self._cached_table
                self._table_history.clear()
            self._table_history.append(fresh)
            self._table_last_s = now_s
            hist = list(self._table_history)
            self._cached_table = TableSurface(
                z_m=float(np.median([t.z_m for t in hist])),
                front_x_m=float(np.median([t.front_x_m for t in hist])),
                back_x_m=float(np.median([t.back_x_m for t in hist])),
                min_y_m=float(np.median([t.min_y_m for t in hist])),
                max_y_m=float(np.median([t.max_y_m for t in hist])),
                inliers=fresh.inliers,
                confidence=fresh.confidence,
            )
            return self._cached_table
        if self._cached_table is not None and (now_s - self._table_last_s) <= self._table_ttl_s:
            # Invalidate a cached plane that sits at or above the confirmed target center
            # (e.g. a synthetic flat depth plane observed before the target was confirmed).
            if target_pos_base is not None and self._cached_table.z_m > float(target_pos_base[2]) - 0.02:
                self._cached_table = None
                self._table_history.clear()
                return None
            return self._cached_table
        self._cached_table = None
        self._table_history.clear()
        return None

    def _extract_obstacles(
        self,
        pts: np.ndarray,
        *,
        table: TableSurface | None,
        workspace_lower: tuple[float, float, float],
        workspace_upper: tuple[float, float, float],
        target_pos_base: np.ndarray | None,
        target_clear_radius_m: float,
        non_target_vop_obstacles: list[tuple[np.ndarray, float, str]] | None,
        self_arm_segments: list[tuple[np.ndarray, np.ndarray, float]] | None,
        now_s: float,
        corridor_p0: np.ndarray | None,
        corridor_p1: np.ndarray | None,
    ) -> tuple[ObstacleSphere, ...]:
        z_floor = (table.z_m + 0.035) if table is not None else (workspace_lower[2] + 0.03)
        x_lo = max(0.08, workspace_lower[0])
        x_hi = workspace_upper[0] + 0.15
        y_lo = workspace_lower[1] - 0.10
        y_hi = workspace_upper[1] + 0.10
        z_hi = workspace_upper[2]

        fresh_obs: list[ObstacleSphere] = []
        # Depth voxel obstacle clustering:
        # - When a tabletop plane is detected, cluster all foreground objects sitting ON the table.
        # - When NO table is detected (e.g. mid-air handover, shelf, open room), still cluster
        #   workspace-local 3D depth points along the arm's live-to-goal corridor (strictly in
        #   front of the target, never distant room walls behind it) so shelves, stands, or
        #   people near the path remain avoided.
        if pts.shape[0] > 0:
            if table is not None:
                z_floor = table.z_m + 0.035
                z_ceil = min(workspace_upper[2], table.z_m + 0.48)
                tx_lo = max(x_lo, table.front_x_m - 0.06)
                tx_hi = min(x_hi, table.back_x_m + 0.06)
                ty_lo = max(y_lo, table.min_y_m - 0.06)
                ty_hi = min(y_hi, table.max_y_m + 0.06)
                mask = (
                    (pts[:, 0] >= tx_lo)
                    & (pts[:, 0] <= tx_hi)
                    & (pts[:, 1] >= ty_lo)
                    & (pts[:, 1] <= ty_hi)
                    & (pts[:, 2] >= z_floor)
                    & (pts[:, 2] <= z_ceil)
                )
            elif corridor_p0 is not None and corridor_p1 is not None:
                # Include points along the corridor AND directly under/around the target
                # (`+0.08 m` past `corridor_p1.x`, with the target itself excluded by
                # `target_clear_radius_m`) so an un-fitted dark/narrow table edge under
                # the target still clusters as an obstacle while distant walls stay ignored.
                c_x_max = min(workspace_upper[0], max(float(corridor_p0[0]), float(corridor_p1[0])) + 0.08)
                c_x_min = max(0.14, workspace_lower[0])
                if c_x_max > c_x_min:
                    mask = (
                        (pts[:, 0] >= c_x_min)
                        & (pts[:, 0] <= c_x_max)
                        & (pts[:, 1] >= workspace_lower[1])
                        & (pts[:, 1] <= workspace_upper[1])
                        & (pts[:, 2] >= workspace_lower[2] + 0.03)
                        & (pts[:, 2] <= workspace_upper[2] - 0.03)
                    )
                else:
                    mask = np.zeros(pts.shape[0], dtype=bool)
            else:
                mask = np.zeros(pts.shape[0], dtype=bool)
            if target_pos_base is not None:
                d_tgt = np.linalg.norm(pts - target_pos_base[None, :], axis=1)
                mask &= d_tgt > max(0.075, float(target_clear_radius_m))
            obs_pts = pts[mask]
            # When no tabletop plane was detected, ignore a degenerate single-depth flat
            # sheet spanning the whole frame (e.g. uniform synthetic depth or blank wall).
            if table is None and pts.shape[0] > 400 and float(np.ptp(pts[:, 2])) < 0.015:
                obs_pts = obs_pts[:0]
            if obs_pts.shape[0] >= self._min_voxel_points:
                v = self._obstacle_voxel_m
                grid = np.floor(obs_pts / v).astype(np.int64)
                # Pack 3D integer voxel indices into 1D int64 keys for fast 1D np.unique
                # (~5-10x faster than 2D row-view np.unique(grid, axis=0) on ARM/CI).
                bias = 1 << 19
                keys = (
                    ((grid[:, 0] + bias) << 40)
                    | ((grid[:, 1] + bias) << 20)
                    | (grid[:, 2] + bias)
                )
                uniq_keys, first_idx, counts = np.unique(
                    keys, return_index=True, return_counts=True
                )
                keep = counts >= self._min_voxel_points
                if np.any(keep):
                    kept_grid = grid[first_idx[keep]]
                    voxel_centers = (kept_grid.astype(np.float64) + 0.5) * v
                    # Greedy merge of adjacent voxels (dist <= 2.2 * v) into compact spheres
                    clusters: list[tuple[np.ndarray, float, int]] = []
                    merge_d = v * 2.2
                    for vc in voxel_centers:
                        merged = False
                        for i, (cc, cr, cn) in enumerate(clusters):
                            dist = float(np.linalg.norm(vc - cc))
                            if dist <= max(merge_d, cr + v * 0.9):
                                new_n = cn + 1
                                new_c = (cc * cn + vc) / new_n
                                # Grow radius conservatively without exploding
                                new_r = min(0.16, max(cr, float(np.linalg.norm(vc - new_c)) + 0.65 * v))
                                clusters[i] = (new_c, new_r, new_n)
                                merged = True
                                break
                        if not merged:
                            clusters.append((vc.copy(), 0.65 * v, 1))
                            if len(clusters) >= self._max_obstacles * 3:
                                break
                    for cc, cr, _ in clusters:
                        if table is None and corridor_p0 is not None and corridor_p1 is not None:
                            if segment_to_point_distance(corridor_p0, corridor_p1, cc) > 0.28 + cr:
                                continue
                        fresh_obs.append(
                            ObstacleSphere(
                                center=(float(cc[0]), float(cc[1]), float(cc[2])),
                                radius_m=float(max(0.035, cr)),
                                label="depth",
                                last_seen_s=now_s,
                            )
                        )

        # Merge non-target VOP objects (skip anything colliding with target or self-arm)
        if non_target_vop_obstacles:
            for pos, rad, name in non_target_vop_obstacles:
                p = np.asarray(pos, dtype=np.float64)
                r = max(0.035, min(0.20, float(rad)))
                if target_pos_base is not None:
                    if float(np.linalg.norm(p - target_pos_base)) <= max(0.075, target_clear_radius_m) + r * 0.5:
                        continue
                if self_arm_segments:
                    if any(
                        segment_to_point_distance(s0, s1, p) <= sr + 0.02
                        for s0, s1, sr in self_arm_segments
                    ):
                        continue
                fresh_obs.append(
                    ObstacleSphere(
                        center=(float(p[0]), float(p[1]), float(p[2])),
                        radius_m=r,
                        label=str(name or "object"),
                        last_seen_s=now_s,
                    )
                )

        # Update short-term memory: drop stale, drop items overlapping current target/self-arm
        alive: list[ObstacleSphere] = []
        for old in self._memory:
            if (now_s - old.last_seen_s) > self._obstacle_ttl_s:
                continue
            op = np.array(old.center, dtype=np.float64)
            if target_pos_base is not None:
                if float(np.linalg.norm(op - target_pos_base)) <= max(0.075, target_clear_radius_m):
                    continue
            if self_arm_segments:
                if any(
                    segment_to_point_distance(s0, s1, op) <= sr
                    for s0, s1, sr in self_arm_segments
                ):
                    continue
            alive.append(old)

        for fo in fresh_obs:
            fp = np.array(fo.center, dtype=np.float64)
            matched = False
            for idx, old in enumerate(alive):
                op = np.array(old.center, dtype=np.float64)
                if float(np.linalg.norm(fp - op)) <= max(0.09, old.radius_m + fo.radius_m * 0.5):
                    # Smooth update & keep semantic label if VOP named it
                    alpha = 0.55
                    nc = alpha * fp + (1.0 - alpha) * op
                    nr = max(fo.radius_m, 0.7 * old.radius_m + 0.3 * fo.radius_m)
                    label = fo.label if fo.label != "depth" else old.label
                    alive[idx] = ObstacleSphere(
                        center=(float(nc[0]), float(nc[1]), float(nc[2])),
                        radius_m=float(min(0.18, nr)),
                        label=label,
                        last_seen_s=now_s,
                    )
                    matched = True
                    break
            if not matched:
                alive.append(fo)

        # Prioritize obstacles closest to the active approach corridor (or robot chest)
        def _priority_dist(obs: ObstacleSphere) -> float:
            p = np.array(obs.center, dtype=np.float64)
            if corridor_p0 is not None and corridor_p1 is not None:
                return segment_to_point_distance(corridor_p0, corridor_p1, p) - obs.radius_m
            if corridor_p1 is not None:
                return float(np.linalg.norm(p - corridor_p1)) - obs.radius_m
            return float(np.linalg.norm(p)) - obs.radius_m

        alive.sort(key=_priority_dist)
        self._memory = alive[: self._max_obstacles * 2]
        return tuple(alive[: self._max_obstacles])

    def update(
        self,
        *,
        depth_m: np.ndarray,
        intrinsics: Intrinsics,
        extrinsics: Extrinsics,
        frame: str,
        workspace_lower: tuple[float, float, float],
        workspace_upper: tuple[float, float, float],
        stamp_ms: int = 0,
        now_s: float | None = None,
        flange_matrix_base: np.ndarray | None = None,
        self_arm_segments: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
        target_pos_base: np.ndarray | None = None,
        target_clear_radius_m: float = 0.09,
        non_target_vop_obstacles: list[tuple[np.ndarray, float, str]] | None = None,
        corridor_p0: np.ndarray | None = None,
        corridor_p1: np.ndarray | None = None,
    ) -> SceneSnapshot:
        """Process one depth frame and return the updated `SceneSnapshot`."""
        t0 = time.perf_counter()
        t_now = time.monotonic() if now_s is None else float(now_s)
        if depth_m is None or depth_m.ndim != 2 or depth_m.size == 0:
            snap = SceneSnapshot(
                frame=frame,
                table=self._smooth_table(None, t_now),
                obstacles=tuple(
                    o for o in self._memory[: self._max_obstacles]
                    if (t_now - o.last_seen_s) <= self._obstacle_ttl_s
                ),
                stamp_ms=stamp_ms,
                compute_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self._last_snapshot = snap
            return snap

        h, w = depth_m.shape
        intr = intrinsics.scaled_to(w, h)
        sy, sx, uu, vv = self._subgrid_uv(h, w)
        z = depth_m[::sy, ::sx].ravel()
        valid = np.isfinite(z) & (z >= self._min_depth_m) & (z <= self._max_depth_m)
        if np.any(valid):
            zv = z[valid].astype(np.float64, copy=False)
            uv = uu[valid].astype(np.float64, copy=False)
            vv_f = vv[valid].astype(np.float64, copy=False)
            pts_cam = np.empty((zv.shape[0], 3), dtype=np.float64)
            pts_cam[:, 0] = (uv - intr.cx) * zv / intr.fx
            pts_cam[:, 1] = (vv_f - intr.cy) * zv / intr.fy
            pts_cam[:, 2] = zv

            try:
                T = resolve_body_from_camera(extrinsics, flange_matrix_base=flange_matrix_base)
            except CameraGeometryError:
                T = None
            if T is not None:
                pts_base = pts_cam @ T[:3, :3].T + T[:3, 3]
            else:
                pts_base = np.empty((0, 3), dtype=np.float64)

            # Self-filter out the robot's own arms/hands
            if self_arm_segments and pts_base.shape[0] > 0:
                keep = np.ones(pts_base.shape[0], dtype=bool)
                for p0, p1, rad in self_arm_segments:
                    if not np.any(keep):
                        break
                    dists = point_to_segment_distances(
                        pts_base[keep],
                        np.asarray(p0, dtype=np.float64),
                        np.asarray(p1, dtype=np.float64),
                    )
                    keep_idx = np.nonzero(keep)[0]
                    keep[keep_idx[dists <= float(rad)]] = False
                pts_base = pts_base[keep]
        else:
            pts_base = np.empty((0, 3), dtype=np.float64)

        fresh_table = self._detect_table(
            pts_base,
            workspace_lower=workspace_lower,
            workspace_upper=workspace_upper,
            target_pos_base=target_pos_base,
            target_clear_radius_m=target_clear_radius_m,
        )
        table = self._smooth_table(fresh_table, t_now, target_pos_base=target_pos_base)
        obstacles = self._extract_obstacles(
            pts_base,
            table=table,
            workspace_lower=workspace_lower,
            workspace_upper=workspace_upper,
            target_pos_base=target_pos_base,
            target_clear_radius_m=target_clear_radius_m,
            non_target_vop_obstacles=non_target_vop_obstacles,
            self_arm_segments=self_arm_segments,
            now_s=t_now,
            corridor_p0=corridor_p0,
            corridor_p1=corridor_p1,
        )
        snap = SceneSnapshot(
            frame=frame,
            table=table,
            obstacles=obstacles,
            stamp_ms=int(stamp_ms),
            compute_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        self._last_snapshot = snap
        return snap
