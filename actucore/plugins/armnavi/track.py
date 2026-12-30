"""3D metric target tracker in robot `base_link` coordinates (ROS-free).

Mirrors `actucore/plugins/navi/track.py` (SORT lifecycle + ByteTrack low-conf
sustain + physical speed clamping) in 3D Cartesian space:

- `tentative`: seen in fewer than `confirm_hits` of the last `confirm_window`
  frames. **Never drives the arm** — a single VOP false positive must not swing
  a manipulator.
- `confirmed`: stable 3D position in `base_link`, smoothed with velocity-clamped
  alpha-beta filtering and gated by 3D distance to reject depth-hole jumps.
- `coasting`: briefly occluded (e.g. arm crossing an eye-to-hand camera view),
  holding/extrapolating for up to `max_coast_s`.
- `reacquiring`: candidate fell inside the 3D gate while coasting, waiting for
  `confirm_hits` frames to re-confirm.
- `lost`: coast budget exhausted; caller stops motion or fails.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from .depth import ObjectGeometry3D

IDLE = "idle"
TENTATIVE = "tentative"
CONFIRMED = "confirmed"
COASTING = "coasting"
REACQUIRING = "reacquiring"
LOST = "lost"


@dataclass(frozen=True)
class Observation3D:
    """One candidate detection projected into `base_link`."""

    position_base: np.ndarray            # shape (3,), metres in base frame
    depth_m: float                       # distance along camera optical Z
    extent_m: tuple[float, float]        # (width_m, height_m)
    confidence: float
    bbox_norm: tuple[float, float, float, float] | None = None
    hue: float | None = None
    key: str = ""
    raw_object: dict = field(default_factory=dict)
    geometry_3d: ObjectGeometry3D | None = None


@dataclass
class TrackerConfig:
    confirm_hits: int = 3
    confirm_window: int = 5
    min_confidence: float = 0.35
    sustain_confidence: float = 0.15
    gate_radius_m: float = 0.15
    max_gate_radius_m: float = 0.28
    gate_growth_m_s: float = 0.10
    pos_alpha: float = 0.35
    vel_alpha: float = 0.15
    max_target_speed_m_s: float = 0.50
    max_coast_s: float = 1.0


class TargetTracker3D:
    """Single-target 3D tracker in robot `base_link`."""

    def __init__(self, config: TrackerConfig | None = None):
        self.cfg = config or TrackerConfig()
        self.reset()

    def reset(self) -> None:
        self.state: str = IDLE
        self.position: np.ndarray | None = None
        self.velocity: np.ndarray = np.zeros(3, dtype=np.float64)
        self.extent_m: tuple[float, float] | None = None
        self.geometry_3d: ObjectGeometry3D | None = None
        self.last_depth_m: float | None = None
        self.last_bbox: tuple[float, float, float, float] | None = None
        self.hue: float | None = None
        self.coasting_s: float = 0.0
        self._hits: deque[bool] = deque(maxlen=max(1, self.cfg.confirm_window))
        self._reacquire_hits: int = 0

    @property
    def is_live_confirmed(self) -> bool:
        return self.state == CONFIRMED and self.position is not None

    @property
    def is_drivable(self) -> bool:
        return self.state in (CONFIRMED, COASTING, REACQUIRING) and self.position is not None

    def _current_gate_radius(self) -> float:
        return min(
            self.cfg.max_gate_radius_m,
            self.cfg.gate_radius_m + self.cfg.gate_growth_m_s * self.coasting_s,
        )

    def _pick_best_initial(self, candidates: list[Observation3D]) -> Observation3D | None:
        strong = [c for c in candidates if c.confidence >= self.cfg.min_confidence]
        if not strong:
            return None
        return max(strong, key=lambda c: (round(c.confidence, 2), -c.depth_m))

    def _pick_gated(self, candidates: list[Observation3D], *, min_conf: float) -> Observation3D | None:
        if self.position is None:
            return None
        gate = self._current_gate_radius()
        scored = []
        for c in candidates:
            if c.confidence < min_conf:
                continue
            dist = float(np.linalg.norm(c.position_base - self.position))
            if dist > gate:
                continue
            cost = dist
            if self.hue is not None and c.hue is not None:
                dh = abs(self.hue - c.hue)
                dh = min(dh, 360.0 - dh)
                if dh > 45.0:
                    cost += 0.05
            scored.append((cost, -c.confidence, c))
        if not scored:
            return None
        scored.sort(key=lambda item: (item[0], item[1]))
        return scored[0][2]

    def _update_filter(self, obs: Observation3D, dt: float) -> None:
        if self.position is None:
            self.position = obs.position_base.copy()
            self.velocity = np.zeros(3, dtype=np.float64)
        else:
            prev = self.position
            a = max(0.05, min(1.0, self.cfg.pos_alpha))
            new_pos = prev + a * (obs.position_base - prev)
            if dt > 1e-4:
                inst_vel = (obs.position_base - prev) / dt
                speed = float(np.linalg.norm(inst_vel))
                if speed > self.cfg.max_target_speed_m_s and speed > 1e-9:
                    inst_vel = inst_vel * (self.cfg.max_target_speed_m_s / speed)
                va = max(0.0, min(1.0, self.cfg.vel_alpha))
                self.velocity = (1.0 - va) * self.velocity + va * inst_vel
            self.position = new_pos
        self.extent_m = obs.extent_m
        if obs.geometry_3d is not None:
            self._update_geometry(obs.geometry_3d)
        self.last_depth_m = obs.depth_m
        self.last_bbox = obs.bbox_norm
        if obs.hue is not None:
            self.hue = obs.hue

    def _update_geometry(self, geom: ObjectGeometry3D) -> None:
        prev = self.geometry_3d
        if prev is None:
            self.geometry_3d = geom
            return
        a = max(0.1, min(1.0, self.cfg.pos_alpha))
        # Hemisphere-aligned smoothing for unit principal axis (prevents +-180 deg sign jumps)
        p_ax = np.asarray(prev.major_axis_base, dtype=np.float64)
        n_ax = np.asarray(geom.major_axis_base, dtype=np.float64)
        if float(np.dot(p_ax, n_ax)) < 0.0:
            n_ax = -n_ax
        blended = (1.0 - a) * p_ax + a * n_ax
        bnorm = float(np.linalg.norm(blended))
        if bnorm > 1e-6:
            blended = blended / bnorm
        else:
            blended = n_ax

        closing: tuple[float, float, float] | None = geom.closing_axis_base
        if prev.closing_axis_base is not None and geom.closing_axis_base is not None:
            pc = np.asarray(prev.closing_axis_base, dtype=np.float64)
            nc = np.asarray(geom.closing_axis_base, dtype=np.float64)
            if float(np.dot(pc, nc)) < 0.0:
                nc = -nc
            bc = (1.0 - a) * pc + a * nc
            cnorm = float(np.linalg.norm(bc))
            if cnorm > 1e-6:
                bc = bc / cnorm
                closing = (float(bc[0]), float(bc[1]), float(bc[2]))

        ext = tuple(
            float((1.0 - a) * pe + a * ne)
            for pe, ne in zip(prev.extents_3d, geom.extents_3d)
        )
        hat = geom.height_above_table_m
        if prev.height_above_table_m is not None and geom.height_above_table_m is not None:
            hat = float((1.0 - a) * prev.height_above_table_m + a * geom.height_above_table_m)

        b_min = geom.bounds_min_base
        if prev.bounds_min_base is not None and geom.bounds_min_base is not None:
            b_min = (
                float((1.0 - a) * prev.bounds_min_base[0] + a * geom.bounds_min_base[0]),
                float((1.0 - a) * prev.bounds_min_base[1] + a * geom.bounds_min_base[1]),
                float((1.0 - a) * prev.bounds_min_base[2] + a * geom.bounds_min_base[2]),
            )
        b_max = geom.bounds_max_base
        if prev.bounds_max_base is not None and geom.bounds_max_base is not None:
            b_max = (
                float((1.0 - a) * prev.bounds_max_base[0] + a * geom.bounds_max_base[0]),
                float((1.0 - a) * prev.bounds_max_base[1] + a * geom.bounds_max_base[1]),
                float((1.0 - a) * prev.bounds_max_base[2] + a * geom.bounds_max_base[2]),
            )

        self.geometry_3d = ObjectGeometry3D(
            major_axis_base=(float(blended[0]), float(blended[1]), float(blended[2])),
            verticality=abs(float(blended[2])),
            elongation=float((1.0 - a) * prev.elongation + a * geom.elongation),
            extents_3d=(ext[0], ext[1], ext[2]),
            closing_axis_base=closing,
            height_above_table_m=hat,
            point_count=geom.point_count,
            bounds_min_base=b_min,
            bounds_max_base=b_max,
        )

    def seed_confirmed(self, position_base: np.ndarray, extent_m: tuple[float, float] | None = None) -> None:
        """Seed tracker in CONFIRMED state (e.g. from approach handoff for align_and_insert visual refine)."""
        self.reset()
        self.position = np.asarray(position_base, dtype=np.float64).reshape(3).copy()
        self.velocity = np.zeros(3, dtype=np.float64)
        self.extent_m = extent_m
        self.state = CONFIRMED
        for _ in range(self.cfg.confirm_hits):
            self._hits.append(True)

    def update(self, candidates: list[Observation3D], dt: float) -> None:
        """Advance tracker by one tick with all matched-name 3D observations."""
        dt = max(0.0, float(dt))

        # ── No existing confirmed track: acquire via confirm_hits / confirm_window ──
        if self.state in (IDLE, TENTATIVE, LOST):
            chosen = (
                self._pick_gated(candidates, min_conf=self.cfg.min_confidence)
                if self.position is not None and self.state == TENTATIVE
                else self._pick_best_initial(candidates)
            )
            if chosen is None and self.state == TENTATIVE:
                # Try re-seeding if candidate moved before confirmation
                chosen = self._pick_best_initial(candidates)
                if chosen is not None:
                    self.position = None
                    self._hits.clear()

            if chosen is None:
                self._hits.append(False)
                if self.state == TENTATIVE and not any(self._hits):
                    self.state = IDLE
                    self.position = None
                return

            self._update_filter(chosen, dt)
            self._hits.append(True)
            if sum(1 for h in self._hits if h) >= self.cfg.confirm_hits:
                self.state = CONFIRMED
                self.coasting_s = 0.0
                self._reacquire_hits = 0
            else:
                self.state = TENTATIVE
            return

        # ── Active track (CONFIRMED / COASTING / REACQUIRING) ───────────────
        if self.state == CONFIRMED:
            # Two-stage ByteTrack association: strong detections first, then low-conf sustain.
            chosen = self._pick_gated(candidates, min_conf=self.cfg.min_confidence)
            if chosen is None:
                chosen = self._pick_gated(candidates, min_conf=self.cfg.sustain_confidence)
            if chosen is not None:
                self._update_filter(chosen, dt)
                self.coasting_s = 0.0
                self._reacquire_hits = 0
                return
            self.state = COASTING
            self.coasting_s = dt
            self._reacquire_hits = 0
            if self.coasting_s > self.cfg.max_coast_s:
                self.state = LOST
                self.position = None
                self._hits.clear()
                self.velocity = np.zeros(3, dtype=np.float64)
            return

        # COASTING / REACQUIRING: hold smoothed position (damped velocity) and
        # require `confirm_hits` frames inside the gate to resurrect the track.
        self.coasting_s += dt
        if self.position is not None and dt > 0.0:
            # Decay velocity quickly during occlusion so static tabletop objects
            # never drift away on a noisy pre-occlusion derivative.
            self.velocity = self.velocity * math.exp(-dt * 4.0)
            self.position = self.position + self.velocity * dt

        chosen = self._pick_gated(candidates, min_conf=self.cfg.min_confidence)
        if chosen is not None:
            self._reacquire_hits += 1
            self._update_filter(chosen, dt)
            if self._reacquire_hits >= self.cfg.confirm_hits:
                self.state = CONFIRMED
                self.coasting_s = 0.0
                self._reacquire_hits = 0
            else:
                self.state = REACQUIRING
            return

        self._reacquire_hits = 0
        if self.coasting_s > self.cfg.max_coast_s:
            self.state = LOST
            self.position = None
            self._hits.clear()
            self.velocity = np.zeros(3, dtype=np.float64)
        else:
            self.state = COASTING

    def describe(self) -> dict:
        return {
            "state": self.state,
            "position_base": (
                [round(float(v), 4) for v in self.position]
                if self.position is not None
                else None
            ),
            "depth_m": self.last_depth_m,
            "extent_m": list(self.extent_m) if self.extent_m is not None else None,
            "geometry_3d": self.geometry_3d.to_dict() if self.geometry_3d is not None else None,
            "coasting_s": round(self.coasting_s, 3),
            "gate_radius_m": round(self._current_gate_radius(), 3),
        }
