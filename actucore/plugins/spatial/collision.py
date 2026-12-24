"""Conservative URDF capsule collision checker with CBF distance Jacobians.

Design guarantees:
- Outer-bounding conservative capsules for ``<box>``, ``<cylinder>``,
  ``<sphere>`` (never shrunk inward).
- No hardcoded arm-reach frame skipping.
- Supports self-collision, static ``workspace_z_min_m`` table plane,
  dynamic ``attached_objects`` (held cup/box bound to a link), and external
  spherical obstacles.
- Provides exact distance gradients ``J_d(q)`` for Task-Space QP CBF barriers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET
from typing import Iterable

import numpy as np

from .kinematics import KinematicTree, make_transform, rpy_to_matrix


@dataclass(frozen=True)
class Capsule:
    link: str
    p1_local: np.ndarray
    p2_local: np.ndarray
    radius: float


@dataclass(frozen=True)
class CollisionPairInfo:
    link_a: str
    link_b: str
    clearance_m: float
    point_a: np.ndarray
    point_b: np.ndarray
    normal_a_to_b: np.ndarray  # unit vector pointing from A to B


def segment_segment_closest_points(
    p1: np.ndarray,
    q1: np.ndarray,
    p2: np.ndarray,
    q2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact closest points between segments [p1, q1] and [p2, q2]."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))

    eps = 1e-12
    if a <= eps and e <= eps:
        return p1.copy(), p2.copy(), float(np.linalg.norm(p1 - p2))
    if a <= eps:
        s = 0.0
        t = max(0.0, min(1.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = max(0.0, min(1.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom > eps:
                s = max(0.0, min(1.0, (b * f - c * e) / denom))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - c) / a))

    c1 = p1 + s * d1
    c2 = p2 + t * d2
    return c1, c2, float(np.linalg.norm(c1 - c2))


class CollisionChecker:
    """Whole-body self-collision, table-plane, attached-object & external obstacle checker."""

    def __init__(
        self,
        tree: KinematicTree,
        *,
        margin_m: float = 0.02,
        workspace_z_min_m: float | None = None,
        enabled: bool = True,
    ):
        self.tree = tree
        self.margin_m = max(0.0, float(margin_m))
        self.workspace_z_min_m = float(workspace_z_min_m) if workspace_z_min_m is not None else None
        self.enabled = bool(enabled)

        self.capsules: list[Capsule] = self._parse_capsules(tree.urdf_xml)
        self.attached_objects: dict[str, Capsule] = {}
        self.external_spheres: list[tuple[str, np.ndarray, float]] = []

        # Build adjacent/fixed-connected exclusion set + initial nominal-pose contact filter
        self._excluded_pairs: set[tuple[str, str]] = self._build_excluded_pairs()
        self.check_pairs: list[tuple[int, int]] = []
        self._rebuild_pairs()

    def _parse_capsules(self, urdf_xml: str) -> list[Capsule]:
        root = ET.fromstring(urdf_xml)
        caps: list[Capsule] = []
        for link_el in root.findall("link"):
            lname = link_el.attrib.get("name", "").strip()
            if not lname:
                continue
            col_els = link_el.findall("collision")
            # Fallback to visual only if no collision tags exist on this link
            if not col_els:
                col_els = link_el.findall("visual")
            for cel in col_els:
                geom = cel.find("geometry")
                if geom is None:
                    continue
                orig = cel.find("origin")
                xyz = np.array(
                    [float(x) for x in (orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0").split()[:3]],
                    dtype=float,
                )
                rpy_v = [
                    float(x) for x in (orig.attrib.get("rpy", "0 0 0") if orig is not None else "0 0 0").split()[:3]
                ]
                R = rpy_to_matrix((rpy_v[0], rpy_v[1], rpy_v[2]))
                T = make_transform(R, xyz)

                box = geom.find("box")
                cyl = geom.find("cylinder")
                sph = geom.find("sphere")
                if sph is not None:
                    r = float(sph.attrib.get("radius", "0.03"))
                    if r > 1e-4:
                        caps.append(Capsule(lname, xyz.copy(), xyz.copy(), r))
                elif cyl is not None:
                    r = float(cyl.attrib.get("radius", "0.03"))
                    length = float(cyl.attrib.get("length", "0.05"))
                    half = max(0.0, 0.5 * length - r)
                    p1 = (T @ np.array([0.0, 0.0, -half, 1.0]))[:3]
                    p2 = (T @ np.array([0.0, 0.0, half, 1.0]))[:3]
                    caps.append(Capsule(lname, p1, p2, r))
                elif box is not None:
                    sx, sy, sz = [float(x) for x in box.attrib.get("size", "0.05 0.05 0.05").split()[:3]]
                    dims = [sx, sy, sz]
                    long_ax = int(np.argmax(dims))
                    other = [dims[k] for k in range(3) if k != long_ax]
                    # Conservative outer-bounding radius (0.5 * hypot, never shrunk inward)
                    r = 0.5 * math.hypot(other[0], other[1])
                    half = max(0.0, 0.5 * dims[long_ax] - r)
                    v = np.zeros(3, dtype=float)
                    v[long_ax] = half
                    p1 = (T @ np.array([-v[0], -v[1], -v[2], 1.0]))[:3]
                    p2 = (T @ np.array([v[0], v[1], v[2], 1.0]))[:3]
                    caps.append(Capsule(lname, p1, p2, r))
        return caps

    def _build_excluded_pairs(self) -> set[tuple[str, str]]:
        excluded: set[tuple[str, str]] = set()
        # Exclude parent-child and grandparent-grandchild links in URDF tree (hop <= 2)
        adj: dict[str, set[str]] = {}
        for uj in self.tree.joints.values():
            adj.setdefault(uj.parent, set()).add(uj.child)
            adj.setdefault(uj.child, set()).add(uj.parent)
        for link in adj:
            # 1-hop and 2-hop neighbors
            n1 = adj[link]
            n2: set[str] = set()
            for nb in n1:
                n2 |= adj.get(nb, set())
            for other in (n1 | n2 | {link}):
                a, b = sorted((link, other))
                excluded.add((a, b))
        return excluded

    def _rebuild_pairs(self) -> None:
        self.check_pairs.clear()
        fk_nom = self.tree.forward_kinematics(self.tree.q_nom)
        n = len(self.capsules)
        for i in range(n):
            ca = self.capsules[i]
            if ca.link not in fk_nom:
                continue
            for j in range(i + 1, n):
                cb = self.capsules[j]
                if cb.link not in fk_nom:
                    continue
                key = tuple(sorted((ca.link, cb.link)))
                if key in self._excluded_pairs:
                    continue
                # Skip pairs that already overlap in nominal URDF pose (e.g. tight housing)
                pa1, pa2 = self._world_seg(ca, fk_nom)
                pb1, pb2 = self._world_seg(cb, fk_nom)
                _, _, dist = segment_segment_closest_points(pa1, pa2, pb1, pb2)
                if dist - ca.radius - cb.radius < -0.005:
                    continue
                self.check_pairs.append((i, j))

    @staticmethod
    def _world_seg(cap: Capsule, fk: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        T = fk[cap.link]
        R = T[:3, :3]
        p = T[:3, 3]
        return p + R @ cap.p1_local, p + R @ cap.p2_local

    # ── Dynamic attached objects & external obstacles ────────────────────────

    def attach_object(self, object_id: str, link: str, size_xyz: Iterable[float], offset_xyz: Iterable[float] = (0, 0, 0)) -> None:
        sx, sy, sz = [float(x) for x in size_xyz]
        off = np.asarray(list(offset_xyz), dtype=float).reshape(3)
        dims = [sx, sy, sz]
        long_ax = int(np.argmax(dims))
        other = [dims[k] for k in range(3) if k != long_ax]
        r = 0.5 * math.hypot(other[0], other[1])
        half = max(0.0, 0.5 * dims[long_ax] - r)
        v = np.zeros(3, dtype=float)
        v[long_ax] = half
        self.attached_objects[str(object_id)] = Capsule(link, off - v, off + v, r)

    def detach_object(self, object_id: str) -> None:
        self.attached_objects.pop(str(object_id), None)

    def set_external_spheres(self, spheres: Iterable[tuple[str, Iterable[float], float]]) -> None:
        self.external_spheres = [
            (str(name), np.asarray(list(center), dtype=float).reshape(3), float(radius))
            for name, center, radius in spheres
        ]

    # ── Evaluation & CBF constraints ─────────────────────────────────────────

    def evaluate(
        self,
        fk: dict[str, np.ndarray],
        *,
        activation_dist_m: float = 0.08,
    ) -> tuple[bool, float, list[CollisionPairInfo]]:
        """Evaluate all active collision pairs + table plane + external spheres.

        Returns ``(is_safe, min_clearance_m, active_close_pairs)``.
        """
        if not self.enabled:
            return True, float("inf"), []

        min_clear = float("inf")
        close: list[CollisionPairInfo] = []

        # 1. Self-collision pairs
        for i, j in self.check_pairs:
            ca, cb = self.capsules[i], self.capsules[j]
            if ca.link not in fk or cb.link not in fk:
                continue
            pa1, pa2 = self._world_seg(ca, fk)
            pb1, pb2 = self._world_seg(cb, fk)
            c1, c2, dist = segment_segment_closest_points(pa1, pa2, pb1, pb2)
            clear = dist - ca.radius - cb.radius
            if clear < min_clear:
                min_clear = clear
            if clear < self.margin_m + activation_dist_m:
                diff = c2 - c1
                dn = float(np.linalg.norm(diff))
                nrm = diff / dn if dn > 1e-9 else np.array([0.0, 0.0, 1.0])
                close.append(CollisionPairInfo(ca.link, cb.link, clear, c1, c2, nrm))

        # 2. Attached objects vs robot links + table
        all_dynamic = list(self.attached_objects.values())
        for acap in all_dynamic:
            if acap.link not in fk:
                continue
            pa1, pa2 = self._world_seg(acap, fk)
            for cap in self.capsules:
                if cap.link == acap.link or cap.link not in fk:
                    continue
                if tuple(sorted((acap.link, cap.link))) in self._excluded_pairs:
                    continue
                pb1, pb2 = self._world_seg(cap, fk)
                c1, c2, dist = segment_segment_closest_points(pa1, pa2, pb1, pb2)
                clear = dist - acap.radius - cap.radius
                if clear < min_clear:
                    min_clear = clear
                if clear < self.margin_m + activation_dist_m:
                    diff = c2 - c1
                    dn = float(np.linalg.norm(diff))
                    nrm = diff / dn if dn > 1e-9 else np.array([0.0, 0.0, 1.0])
                    close.append(CollisionPairInfo(acap.link, cap.link, clear, c1, c2, nrm))

        # 3. Table plane (workspace_z_min_m) for arm/eef capsules & attached objects
        if self.workspace_z_min_m is not None:
            z_min = self.workspace_z_min_m
            arm_links = {p.tip_link for p in self.tree.parts.values() if p.cost_tier == 0}
            for cap in self.capsules + all_dynamic:
                if cap.link not in fk:
                    continue
                if cap.link not in arm_links and cap not in all_dynamic:
                    continue
                pa1, pa2 = self._world_seg(cap, fk)
                low_pt = pa1 if pa1[2] <= pa2[2] else pa2
                clear = float(low_pt[2]) - cap.radius - z_min
                if clear < min_clear:
                    min_clear = clear
                if clear < self.margin_m + activation_dist_m:
                    table_pt = np.array([low_pt[0], low_pt[1], z_min], dtype=float)
                    # Normal pointing from table to link (+Z) so separating velocity is +Z
                    close.append(CollisionPairInfo("workspace_table", cap.link, clear, table_pt, low_pt, np.array([0.0, 0.0, 1.0])))

        # 4. External spherical obstacles
        if self.external_spheres:
            for obs_name, obs_c, obs_r in self.external_spheres:
                for cap in self.capsules + all_dynamic:
                    if cap.link not in fk:
                        continue
                    pa1, pa2 = self._world_seg(cap, fk)
                    c1, _, dist = segment_segment_closest_points(pa1, pa2, obs_c, obs_c)
                    clear = dist - cap.radius - obs_r
                    if clear < min_clear:
                        min_clear = clear
                    if clear < self.margin_m + activation_dist_m:
                        diff = c1 - obs_c
                        dn = float(np.linalg.norm(diff))
                        nrm = diff / dn if dn > 1e-9 else np.array([0.0, 0.0, 1.0])
                        close.append(CollisionPairInfo(obs_name, cap.link, clear, obs_c, c1, nrm))

        is_safe = min_clear >= self.margin_m
        return is_safe, min_clear, close

    def cbf_inequalities(
        self,
        fk: dict[str, np.ndarray],
        *,
        gain_gamma: float = 4.0,
        activation_dist_m: float = 0.06,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build linear CBF constraints ``A @ qd >= b`` keeping clearance >= margin_m."""
        _, _, close = self.evaluate(fk, activation_dist_m=activation_dist_m)
        if not close:
            return np.zeros((0, self.tree.dof), dtype=float), np.zeros(0, dtype=float)

        rows: list[np.ndarray] = []
        rhs: list[float] = []
        for pair in close:
            # d_dot = nrm . (v_b - v_a) >= -gamma * (clear - margin_m)
            J_b = np.zeros((3, self.tree.dof), dtype=float)
            J_a = np.zeros((3, self.tree.dof), dtype=float)
            if pair.link_b in fk:
                T_b = fk[pair.link_b]
                loc_b = T_b[:3, :3].T @ (pair.point_b - T_b[:3, 3])
                J_b = self.tree.link_jacobian(pair.link_b, fk, loc_b)[:3, :]
            if pair.link_a in fk:
                T_a = fk[pair.link_a]
                loc_a = T_a[:3, :3].T @ (pair.point_a - T_a[:3, 3])
                J_a = self.tree.link_jacobian(pair.link_a, fk, loc_a)[:3, :]
            j_row = pair.normal_a_to_b @ (J_b - J_a)
            if float(np.linalg.norm(j_row)) < 1e-8:
                continue
            rows.append(j_row)
            rhs.append(-float(gain_gamma) * (pair.clearance_m - self.margin_m))

        if not rows:
            return np.zeros((0, self.tree.dof), dtype=float), np.zeros(0, dtype=float)
        return np.vstack(rows), np.asarray(rhs, dtype=float)
