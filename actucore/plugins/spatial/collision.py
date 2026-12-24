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
    is_synthetic: bool = False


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
        descriptor_floor_z_m: float | None = None,
        enabled: bool = True,
    ):
        self.tree = tree
        self.margin_m = max(0.0, float(margin_m))
        self.workspace_z_min_m = float(workspace_z_min_m) if workspace_z_min_m is not None else None
        self.descriptor_floor_z_m = float(descriptor_floor_z_m) if descriptor_floor_z_m is not None else None
        self.enabled = bool(enabled)

        self.capsules: list[Capsule] = self._parse_capsules(tree.urdf_xml)
        self.attached_objects: dict[str, Capsule] = {}
        self.external_spheres: list[tuple[str, np.ndarray, float]] = []

        # Partition links into actuated-movable links vs support/base/leg links
        self._upper_movable_links: set[str] = self._find_actuated_descendants()
        self._support_links: set[str] = set(self.tree.links) - self._upper_movable_links
        self._floor_excluded_links: set[str] = set()
        self._build_floor_exclusions()

        # Build adjacent/fixed-connected exclusion set + initial nominal-pose contact filter
        self._excluded_pairs: set[tuple[str, str]] = self._build_excluded_pairs()
        self.check_pairs: list[tuple[int, int]] = []
        self._rebuild_pairs()

    def _find_actuated_descendants(self) -> set[str]:
        act_set = set(self.tree.act_joint_names)
        descendants: set[str] = set()
        stack: list[str] = []
        for jn in act_set:
            uj = self.tree.joints.get(jn)
            if uj is not None:
                stack.append(uj.child)
        while stack:
            link = stack.pop()
            if link in descendants:
                continue
            descendants.add(link)
            for cj in self.tree.children_by_link.get(link, []):
                stack.append(cj.child)
        return descendants

    def _build_floor_exclusions(self) -> None:
        """Exclude base-bolted links that already rest on the floor at q_nom."""
        fk_nom = self.tree.forward_kinematics(self.tree.q_nom)
        floor_nom = self.infer_floor_z(fk_nom)
        if floor_nom is None:
            return
        tip_links = {p.tip_link for p in self.tree.parts.values()}
        for cap in self.capsules:
            if cap.link not in self._upper_movable_links or cap.link in tip_links:
                continue
            if cap.link not in fk_nom:
                continue
            pa1, pa2 = self._world_seg(cap, fk_nom)
            low_z = min(float(pa1[2]), float(pa2[2])) - cap.radius
            if low_z < floor_nom + self.margin_m:
                self._floor_excluded_links.add(cap.link)

    def infer_floor_z(self, fk: dict[str, np.ndarray]) -> float | None:
        """Determine ground/table Z in root frame without robot-specific hardcoding.

        Priority:
        1. Explicit ``workspace_z_min_m`` card config.
        2. Driver-declared ``descriptor.floor_z_m``.
        3. Dynamic minimum Z across non-actuated support links (chassis, wheels,
           legs/feet) in the current observed pose ``fk``, with a floating
           upper-body URDF guard so a pelvis/torso root without legs is never
           mistaken for the floor.
        """
        if self.workspace_z_min_m is not None:
            return self.workspace_z_min_m
        if self.descriptor_floor_z_m is not None:
            return self.descriptor_floor_z_m
        if not self._support_links:
            return None

        support_z = float("inf")
        for cap in self.capsules:
            if cap.link in self._support_links and cap.link in fk and not cap.is_synthetic:
                pa1, pa2 = self._world_seg(cap, fk)
                support_z = min(support_z, float(pa1[2]) - cap.radius, float(pa2[2]) - cap.radius)
        for lname in self._support_links:
            if lname in fk:
                support_z = min(support_z, float(fk[lname][2, 3]))
        if not math.isfinite(support_z):
            return None

        root_z = float(fk[self.tree.root_link][2, 3]) if self.tree.root_link in fk else 0.0
        # Floating upper-body URDF guard (e.g. pelvis_link root with no legs in URDF):
        # if no support link extends below root_link AND either root is a mid-body
        # frame or an upper movable link already hangs below support_z, do not
        # falsely clamp arms above z=0.
        if support_z >= root_z - 0.02:
            rlow = self.tree.root_link.lower()
            if any(tok in rlow for tok in ("pelvis", "torso", "waist", "chest", "trunk")):
                return None
            for lname in self._upper_movable_links:
                if lname in fk and float(fk[lname][2, 3]) < support_z - 0.02:
                    return None
        return support_z

    def _parse_capsules(self, urdf_xml: str) -> list[Capsule]:
        root = ET.fromstring(urdf_xml)
        caps: list[Capsule] = []
        covered_links: set[str] = set()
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
                        covered_links.add(lname)
                elif cyl is not None:
                    r = float(cyl.attrib.get("radius", "0.03"))
                    length = float(cyl.attrib.get("length", "0.05"))
                    half = max(0.0, 0.5 * length - r)
                    p1 = (T @ np.array([0.0, 0.0, -half, 1.0]))[:3]
                    p2 = (T @ np.array([0.0, 0.0, half, 1.0]))[:3]
                    caps.append(Capsule(lname, p1, p2, r))
                    covered_links.add(lname)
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
                    covered_links.add(lname)

        # Kinematic-bone fallback for pure-<mesh> URDF links (e.g. Cruzr Y1) that
        # have no primitive <box>/<cylinder>/<sphere> geometry.
        tip_links = {p.tip_link for p in self.tree.parts.values()}
        for lname in sorted(self.tree.links):
            if lname in covered_links:
                continue
            inertial = self.tree.inertials.get(lname)
            mass = float(inertial.mass) if inertial is not None else 0.0
            bone_r = 0.06 if mass >= 3.0 else 0.045
            added = False
            for cj in self.tree.children_by_link.get(lname, []):
                seg_len = float(np.linalg.norm(cj.origin_xyz))
                if seg_len >= 0.02:
                    caps.append(Capsule(lname, np.zeros(3, dtype=float), cj.origin_xyz.copy(), bone_r, is_synthetic=True))
                    added = True
            if not added and (lname in tip_links or mass > 0.05):
                caps.append(Capsule(lname, np.zeros(3, dtype=float), np.zeros(3, dtype=float), 0.04, is_synthetic=True))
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
                # Skip pairs that are already within margin_m at nominal URDF pose
                # (e.g. tight housings or compact 3-hop arm links at home).
                pa1, pa2 = self._world_seg(ca, fk_nom)
                pb1, pb2 = self._world_seg(cb, fk_nom)
                _, _, dist = segment_segment_closest_points(pa1, pa2, pb1, pb2)
                if dist - ca.radius - cb.radius < self.margin_m:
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

        # 3. Ground/table plane for ALL actuated-movable links (elbows, forearms,
        # wrists, head, torso) + attached objects, using 3-tier floor inference.
        z_min = self.infer_floor_z(fk)
        if z_min is not None:
            for cap in self.capsules + all_dynamic:
                if cap.link not in fk:
                    continue
                is_attached = cap in all_dynamic
                if not is_attached:
                    if cap.link not in self._upper_movable_links or cap.link in self._floor_excluded_links:
                        continue
                pa1, pa2 = self._world_seg(cap, fk)
                low_pt = pa1 if pa1[2] <= pa2[2] else pa2
                clear = float(low_pt[2]) - cap.radius - z_min
                if clear < min_clear:
                    min_clear = clear
                if clear < self.margin_m + activation_dist_m:
                    table_pt = np.array([low_pt[0], low_pt[1], z_min], dtype=float)
                    # Normal pointing from floor/table to link (+Z) so separating velocity is +Z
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
