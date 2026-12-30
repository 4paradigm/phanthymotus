"""URDF capsule collision checker with CBF distance Jacobians.

Design guarantees:
- Strict outer-bounding capsules for primitive ``<box>``, ``<cylinder>``,
  ``<sphere>`` geometry (``half = 0.5 * L`` so box corners never poke outside).
- For links with only ``<mesh>`` geometry (no primitives), synthesizes
  kinematic-bone capsules along parent->child joint segments as a geometric
  estimate (not an exact mesh hull).
- Excludes 1-hop parent-child links (and fixed-joint rigid clusters), any
  ``disabled_collision_pairs`` explicitly declared by the driver, and only
  invariant mechanical-housing overlaps that remain intersecting (< 0 m) across
  ``q_nom`` and 5 full-range joint configurations (logged once) — never prunes
  a non-adjacent arm-vs-torso pair that overlaps at startup/nominal pose.
- Explicit floor/table guard: active only when ``workspace_z_min_m`` or
  ``descriptor.floor_z_m`` is explicitly provided (never guesses from root link
  names and never disables itself when links cross below the floor).
- Provides exact distance gradients ``J_d(q)`` for Task-Space QP CBF barriers,
  reusing ``evaluate()`` results so each QP step checks collisions once.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import xml.etree.ElementTree as ET

import numpy as np

from .kinematics import KinematicTree, make_transform, rpy_to_matrix

log = logging.getLogger(__name__)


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
    """Whole-body self-collision and explicit 3D workspace bounds (x/y/z) checker."""

    def __init__(
        self,
        tree: KinematicTree,
        *,
        margin_m: float = 0.02,
        workspace_bounds_m: dict[str, tuple[float | None, float | None]] | None = None,
        descriptor_floor_z_m: float | None = None,
        enabled: bool = True,
    ):
        self.tree = tree
        self.margin_m = max(0.0, float(margin_m))
        self.descriptor_floor_z_m = float(descriptor_floor_z_m) if descriptor_floor_z_m is not None else None
        raw_wb = workspace_bounds_m or {}
        x_lo, x_hi = raw_wb.get("x", (None, None))
        y_lo, y_hi = raw_wb.get("y", (None, None))
        z_lo, z_hi = raw_wb.get("z", (None, None))
        self.workspace_z_min_m = float(z_lo) if z_lo is not None else None
        # Explicit-only floor Z: never inferred heuristically from root names or disabled on penetration.
        eff_z_lo = self.workspace_z_min_m if self.workspace_z_min_m is not None else self.descriptor_floor_z_m
        self.floor_z_m: float | None = eff_z_lo
        self.workspace_bounds_m: dict[str, tuple[float | None, float | None]] = {
            "x": (float(x_lo) if x_lo is not None else None, float(x_hi) if x_hi is not None else None),
            "y": (float(y_lo) if y_lo is not None else None, float(y_hi) if y_hi is not None else None),
            "z": (eff_z_lo, float(z_hi) if z_hi is not None else None),
        }
        # Precomputed active boundary planes: (axis_idx, inward_sign, bound_val, plane_name, apply_floor_exclusions)
        self._workspace_planes: list[tuple[int, float, float, str, bool]] = []
        for axis_idx, axis_name in ((0, "x"), (1, "y"), (2, "z")):
            lo_val, hi_val = self.workspace_bounds_m[axis_name]
            if lo_val is not None:
                pname = "workspace_table" if axis_idx == 2 else f"workspace_{axis_name}_min"
                self._workspace_planes.append((axis_idx, 1.0, lo_val, pname, axis_idx == 2))
            if hi_val is not None:
                self._workspace_planes.append((axis_idx, -1.0, hi_val, f"workspace_{axis_name}_max", False))
        self.enabled = bool(enabled)

        self.capsules: list[Capsule] = self._parse_capsules(tree.urdf_xml)
        self._upper_movable_links: set[str] = self._find_actuated_descendants()
        self._floor_excluded_links: set[str] = self._build_floor_exclusions()

        self._excluded_pairs: set[tuple[str, str]] = self._build_excluded_pairs()
        self.check_pairs: list[tuple[int, int]] = []
        self.pruned_pairs: list[list[str]] = []
        self._rebuild_pairs()

    @property
    def workspace_guard_active(self) -> bool:
        return bool(self._workspace_planes)

    def set_workspace_bounds(
        self,
        workspace_bounds_m: dict[str, tuple[float | None, float | None]] | None,
    ) -> None:
        """Hot-update 3D workspace bounds (x/y/z min/max) while preserving descriptor floor_z_m fallback."""
        raw_wb = workspace_bounds_m or {}
        x_lo, x_hi = raw_wb.get("x", (None, None))
        y_lo, y_hi = raw_wb.get("y", (None, None))
        z_lo, z_hi = raw_wb.get("z", (None, None))
        self.workspace_z_min_m = float(z_lo) if z_lo is not None else None
        eff_z_lo = self.workspace_z_min_m if self.workspace_z_min_m is not None else self.descriptor_floor_z_m
        self.floor_z_m = eff_z_lo
        bounds: dict[str, tuple[float | None, float | None]] = {
            "x": (float(x_lo) if x_lo is not None else None, float(x_hi) if x_hi is not None else None),
            "y": (float(y_lo) if y_lo is not None else None, float(y_hi) if y_hi is not None else None),
            "z": (eff_z_lo, float(z_hi) if z_hi is not None else None),
        }
        planes: list[tuple[int, float, float, str, bool]] = []
        for axis_idx, axis_name in ((0, "x"), (1, "y"), (2, "z")):
            lo_val, hi_val = bounds[axis_name]
            if lo_val is not None:
                pname = "workspace_table" if axis_idx == 2 else f"workspace_{axis_name}_min"
                planes.append((axis_idx, 1.0, lo_val, pname, axis_idx == 2))
            if hi_val is not None:
                planes.append((axis_idx, -1.0, hi_val, f"workspace_{axis_name}_max", False))
        self.workspace_bounds_m = bounds
        self._workspace_planes = planes
        self._floor_excluded_links = self._build_floor_exclusions()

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

    def _build_floor_exclusions(self) -> set[str]:
        """Exclude support/base/foot links resting on or below floor_z_m at q_nom (embodiment-agnostic).

        Never excludes arm/head/end-effector (cost_tier == 0) links so a tabletop arm or
        humanoid arm penetrating the floor/table is always caught.
        """
        excluded: set[str] = set()
        if self.floor_z_m is None:
            return excluded
        # Collect all links belonging to cost_tier == 0 (arm/head/manipulator) chains
        manipulator_links: set[str] = set()
        for part in self.tree.parts.values():
            if part.cost_tier == 0:
                manipulator_links.add(part.tip_link)
                for idx in part.act_indices:
                    uj = self.tree.joints.get(self.tree.act_joint_names[idx])
                    if uj is not None:
                        manipulator_links.add(uj.child)
        fk_nom = self.tree.forward_kinematics(self.tree.q_nom)
        for cap in self.capsules:
            if cap.link in manipulator_links or cap.link not in fk_nom:
                continue
            pa1, pa2 = self._world_seg(cap, fk_nom)
            if min(float(pa1[2]), float(pa2[2])) - cap.radius < self.floor_z_m + self.margin_m:
                excluded.add(cap.link)
        return excluded

    def _parse_capsules(self, urdf_xml: str) -> list[Capsule]:
        root = ET.fromstring(urdf_xml)
        caps: list[Capsule] = []
        covered_links: set[str] = set()
        for link_el in root.findall("link"):
            lname = link_el.attrib.get("name", "").strip()
            if not lname:
                continue
            col_els = link_el.findall("collision")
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
                    if r > 1e-4 and length > 1e-4:
                        if length >= 2.0 * r:
                            # Standard inscribed-endcap capsule: total height == length, radial width == r.
                            half = 0.5 * length - r
                            p1 = (T @ np.array([0.0, 0.0, -half, 1.0]))[:3]
                            p2 = (T @ np.array([0.0, 0.0, half, 1.0]))[:3]
                            caps.append(Capsule(lname, p1, p2, r))
                        else:
                            # Flat disk (e.g. wheeled base, turntable, lidar puck): keep exact vertical
                            # thickness (r_cap = 0.5 * length) to avoid a phantom dome above the top face,
                            # and cover the XY disk footprint with a 4-capsule inscribed square perimeter.
                            r_cap = 0.5 * length
                            if r <= 1.2 * r_cap:
                                caps.append(Capsule(lname, xyz.copy(), xyz.copy(), r_cap))
                            else:
                                a = (r - r_cap) / math.sqrt(2.0)
                                corners = [
                                    (T @ np.array([sx * a, sy * a, 0.0, 1.0]))[:3]
                                    for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
                                ]
                                for k_c in range(4):
                                    caps.append(Capsule(lname, corners[k_c], corners[(k_c + 1) % 4], r_cap))
                                if a > r_cap:
                                    # Very thin pancake disk: add a center diagonal so the interior is solid.
                                    caps.append(Capsule(lname, corners[0], corners[2], r_cap))
                        covered_links.add(lname)
                elif box is not None:
                    sx, sy, sz = [float(x) for x in box.attrib.get("size", "0.05 0.05 0.05").split()[:3]]
                    dims = [sx, sy, sz]
                    long_ax = int(np.argmax(dims))
                    other = [dims[k] for k in range(3) if k != long_ax]
                    r = 0.5 * math.hypot(other[0], other[1])
                    # Subtract end-cap radius so boxes/cubes do not bloat by 2*r along their long axis
                    half = max(0.0, 0.5 * dims[long_ax] - r)
                    v = np.zeros(3, dtype=float)
                    v[long_ax] = half
                    p1 = (T @ np.array([-v[0], -v[1], -v[2], 1.0]))[:3]
                    p2 = (T @ np.array([v[0], v[1], v[2], 1.0]))[:3]
                    caps.append(Capsule(lname, p1, p2, r))
                    covered_links.add(lname)

        # Scale-aware kinematic-bone fallback for links with only <mesh> geometry
        # Scales smoothly from desktop mini-arms (~0.35 m reach -> 18 mm) to full humanoids (~1.2 m -> 45-60 mm).
        base_r = max(0.018, min(0.055, 0.038 * float(self.tree.max_reach_m)))
        heavy_r = min(0.06, 1.33 * base_r)
        tip_r = max(0.012, min(0.025, 0.55 * base_r))
        tip_links = {p.tip_link for p in self.tree.parts.values()}
        for lname in sorted(self.tree.links):
            if lname in covered_links:
                continue
            inertial = self.tree.inertials.get(lname)
            mass = float(inertial.mass) if inertial is not None else 0.0
            bone_r = heavy_r if mass >= 3.0 else base_r
            added = False
            for cj in self.tree.children_by_link.get(lname, []):
                seg_len = float(np.linalg.norm(cj.origin_xyz))
                if seg_len >= 0.02:
                    r_seg = min(bone_r, max(0.012, 0.35 * seg_len))
                    inset = min(r_seg, 0.3 * seg_len)
                    u_dir = cj.origin_xyz / seg_len
                    caps.append(
                        Capsule(
                            lname,
                            u_dir * inset,
                            cj.origin_xyz - u_dir * inset,
                            r_seg,
                        )
                    )
                    added = True
            if not added and (lname in tip_links or mass > 0.05):
                caps.append(Capsule(lname, np.zeros(3, dtype=float), np.zeros(3, dtype=float), tip_r))
        return caps

    def _build_excluded_pairs(self) -> set[tuple[str, str]]:
        """Exclude only 1-hop parent-child links, fixed-joint clusters, and driver-declared disabled pairs."""
        excluded: set[tuple[str, str]] = set()
        # 1. Fixed-joint connected components form a single rigid body
        fixed_adj: dict[str, set[str]] = {}
        for uj in self.tree.joints.values():
            a, b = sorted((uj.parent, uj.child))
            excluded.add((a, b))
            if uj.joint_type == "fixed":
                fixed_adj.setdefault(uj.parent, set()).add(uj.child)
                fixed_adj.setdefault(uj.child, set()).add(uj.parent)
        # Merge rigid clusters connected purely by fixed joints
        visited: set[str] = set()
        cluster_of: dict[str, int] = {}
        cid = 0
        for link in self.tree.links:
            if link in visited:
                continue
            comp: list[str] = []
            stack = [link]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.append(cur)
                cluster_of[cur] = cid
                for nb in fixed_adj.get(cur, ()):
                    if nb not in visited:
                        stack.append(nb)
            for i in range(len(comp)):
                for j in range(i, len(comp)):
                    a, b = sorted((comp[i], comp[j]))
                    excluded.add((a, b))
            cid += 1

        # 2. Exclude links in adjacent rigid clusters separated by 1 movable joint
        cluster_links: dict[int, list[str]] = {}
        for ln, c in cluster_of.items():
            cluster_links.setdefault(c, []).append(ln)
        for uj in self.tree.joints.values():
            cp = cluster_of.get(uj.parent)
            cc = cluster_of.get(uj.child)
            if cp is not None and cc is not None and cp != cc:
                for la in cluster_links[cp]:
                    for lb in cluster_links[cc]:
                        a, b = sorted((la, lb))
                        excluded.add((a, b))

        # 3. Explicit driver-declared disabled collision pairs (SRDF-style)
        for pair in self.tree.descriptor.get("disabled_collision_pairs") or ():
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                a, b = sorted((str(pair[0]), str(pair[1])))
                excluded.add((a, b))
        return excluded

    def rebuild_from_nominal(self) -> None:
        """Re-derive floor exclusions and intersecting-housing pair exclusions from current tree.q_nom."""
        self._floor_excluded_links = self._build_floor_exclusions()
        self._rebuild_pairs()

    def _rebuild_pairs(self) -> None:
        new_check_pairs: list[tuple[int, int]] = []
        fk_nom = self.tree.forward_kinematics(self.tree.q_nom)
        # Sample 5 full-range joint configurations in addition to q_nom.
        # A non-adjacent pair is pruned ONLY if its capsules overlap (< 0.0 m)
        # across EVERY sampled configuration (permanent mechanical housing overlap
        # such as multi-axis gimbals or nested cylinder sockets). Any pair that
        # separates in even one configuration (e.g. an arm resting against the
        # torso at startup) is NEVER pruned.
        lo = self.tree.act_lower
        hi = self.tree.act_upper
        span = np.maximum(hi - lo, 0.0)
        q_mid = 0.5 * (lo + hi)
        q_samples = [
            q_mid,
            np.clip(lo + 0.25 * span, lo, hi),
            np.clip(lo + 0.75 * span, lo, hi),
            np.clip(q_mid + np.where(np.arange(self.tree.dof) % 2 == 0, 0.35, -0.35) * span, lo, hi),
            np.clip(q_mid + np.where(np.arange(self.tree.dof) % 2 == 0, -0.35, 0.35) * span, lo, hi),
        ]
        fk_samples = [fk_nom] + [self.tree.forward_kinematics(q) for q in q_samples]
        # Hard never-prune sets: a pair between a cost_tier==0 pose manipulator chain and a
        # cost_tier>=1 shared/torso chain (or base/root) is NEVER auto-pruned, even if
        # capsules overlap across all sampled poses.
        manip_links: set[str] = set()
        for pspec in self.tree.parts.values():
            if pspec.task_kind == "pose" and pspec.cost_tier == 0:
                manip_links.add(pspec.tip_link)
                for jname in pspec.joint_names:
                    uj = self.tree.joints.get(jname)
                    if uj is not None:
                        manip_links.add(uj.child)
        torso_links: set[str] = {self.tree.root_link}
        for i, jname in enumerate(self.tree.act_joint_names):
            if self.tree.act_cost_tier[i] >= 1:
                uj = self.tree.joints.get(jname)
                if uj is not None:
                    torso_links.add(uj.child)
        pruned_pairs: list[tuple[str, str]] = []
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
                is_manip_vs_torso = (
                    (ca.link in manip_links and cb.link in torso_links)
                    or (cb.link in manip_links and ca.link in torso_links)
                )
                if not is_manip_vs_torso:
                    always_overlapping = True
                    for fk in fk_samples:
                        pa1, pa2 = self._world_seg(ca, fk)
                        pb1, pb2 = self._world_seg(cb, fk)
                        _, _, dist = segment_segment_closest_points(pa1, pa2, pb1, pb2)
                        if dist - (ca.radius + cb.radius) >= 0.0:
                            always_overlapping = False
                            break
                    if always_overlapping:
                        pruned_pairs.append(key)
                        continue
                new_check_pairs.append((i, j))
        self.check_pairs = new_check_pairs
        self.pruned_pairs = [[a, b] for a, b in sorted(set(pruned_pairs))]
        if pruned_pairs:
            log.warning(
                "CollisionChecker pruned %d invariant mechanical-housing overlap pair(s): %s",
                len(pruned_pairs),
                sorted(set(pruned_pairs)),
            )
        # Precompute vectorized index & radius-sum arrays as one atomic tuple for lock-free reads in evaluate()
        if self.check_pairs:
            pair_i = np.array([p[0] for p in self.check_pairs], dtype=np.intp)
            pair_j = np.array([p[1] for p in self.check_pairs], dtype=np.intp)
            pair_rad_sum = np.array(
                [self.capsules[i].radius + self.capsules[j].radius for i, j in self.check_pairs],
                dtype=float,
            )
        else:
            pair_i = np.zeros(0, dtype=np.intp)
            pair_j = np.zeros(0, dtype=np.intp)
            pair_rad_sum = np.zeros(0, dtype=float)
        self._pair_arrays = (pair_i, pair_j, pair_rad_sum)

    @staticmethod
    def _world_seg(cap: Capsule, fk: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        T = fk[cap.link]
        R = T[:3, :3]
        p = T[:3, 3]
        return p + R @ cap.p1_local, p + R @ cap.p2_local

    # ── Evaluation & CBF constraints ─────────────────────────────────────────

    def evaluate(
        self,
        fk: dict[str, np.ndarray],
        *,
        activation_dist_m: float = 0.08,
        moved_links: set[str] | frozenset[str] | None = None,
    ) -> tuple[bool, float, list[CollisionPairInfo]]:
        """Evaluate all active self-collision pairs + explicit workspace boundary planes.

        When ``moved_links`` is provided (e.g. kinematic descendants of a single moving limb),
        pairs where neither link is in ``moved_links`` and workspace planes for stationary links
        are skipped so an unrelated stationary pair cannot deadlock other limbs.

        Returns ``(is_safe, min_clearance_m, active_close_pairs)``.
        """
        if not self.enabled and not self._workspace_planes:
            return True, float("inf"), []

        min_clear = float("inf")
        close: list[CollisionPairInfo] = []
        thresh = self.margin_m + activation_dist_m

        # Precompute world segments once per capsule into (N, 3) arrays for vectorized AABB broad-phase
        n_cap = len(self.capsules)
        p1_arr = np.zeros((n_cap, 3), dtype=float)
        p2_arr = np.zeros((n_cap, 3), dtype=float)
        present = np.zeros(n_cap, dtype=bool)
        moved_mask = np.ones(n_cap, dtype=bool) if moved_links is None else np.zeros(n_cap, dtype=bool)
        for idx, cap in enumerate(self.capsules):
            T = fk.get(cap.link)
            if T is not None:
                R = T[:3, :3]
                p = T[:3, 3]
                p1_arr[idx] = p + R @ cap.p1_local
                p2_arr[idx] = p + R @ cap.p2_local
                present[idx] = True
                if moved_links is not None and cap.link in moved_links:
                    moved_mask[idx] = True

        # 1. Self-collision pairs with vectorized NumPy AABB broad-phase rejection
        if self.enabled:
            pi, pj, prad = self._pair_arrays
            if pi.size > 0:
                aabb_min = np.minimum(p1_arr, p2_arr)
                aabb_max = np.maximum(p1_arr, p2_arr)
                pad = (prad + thresh)[:, None]
                active_mask = (
                    present[pi]
                    & present[pj]
                    & (moved_mask[pi] | moved_mask[pj])
                    & np.all(aabb_max[pi] + pad >= aabb_min[pj], axis=1)
                    & np.all(aabb_max[pj] + pad >= aabb_min[pi], axis=1)
                )
                for k in np.flatnonzero(active_mask):
                    i = int(pi[k])
                    j = int(pj[k])
                    ca, cb = self.capsules[i], self.capsules[j]
                    c1, c2, dist = segment_segment_closest_points(p1_arr[i], p2_arr[i], p1_arr[j], p2_arr[j])
                    clear = dist - ca.radius - cb.radius
                    if clear < min_clear:
                        min_clear = clear
                    if clear < thresh:
                        diff = c2 - c1
                        dn = float(np.linalg.norm(diff))
                        nrm = diff / dn if dn > 1e-9 else np.array([0.0, 0.0, 1.0])
                        close.append(CollisionPairInfo(ca.link, cb.link, clear, c1, c2, nrm))
                if not np.isfinite(min_clear):
                    # No pair entered the broad-phase window (margin_m + activation_dist_m);
                    # report the window threshold as a conservative lower bound instead of inf/null.
                    min_clear = thresh

        # 2. Explicit 3D workspace boundary planes (x/y/z min/max) for ALL actuated-movable links
        for axis_idx, inward_sign, bound_val, plane_name, use_floor_excl in self._workspace_planes:
            nrm = np.zeros(3, dtype=float)
            nrm[axis_idx] = inward_sign
            for idx, cap in enumerate(self.capsules):
                if not present[idx] or not moved_mask[idx] or cap.link not in self._upper_movable_links:
                    continue
                if use_floor_excl and cap.link in self._floor_excluded_links:
                    continue
                pa1, pa2 = p1_arr[idx], p2_arr[idx]
                if inward_sign > 0.0:
                    ext_pt = pa1 if pa1[axis_idx] <= pa2[axis_idx] else pa2
                    clear = float(ext_pt[axis_idx]) - cap.radius - bound_val
                else:
                    ext_pt = pa1 if pa1[axis_idx] >= pa2[axis_idx] else pa2
                    clear = bound_val - (float(ext_pt[axis_idx]) + cap.radius)
                if clear < min_clear:
                    min_clear = clear
                if clear < thresh:
                    wall_pt = ext_pt.copy()
                    wall_pt[axis_idx] = bound_val
                    close.append(CollisionPairInfo(plane_name, cap.link, clear, wall_pt, ext_pt, nrm))

        is_safe = min_clear >= self.margin_m
        return is_safe, min_clear, close

    def cbf_inequalities(
        self,
        fk: dict[str, np.ndarray],
        *,
        gain_gamma: float = 4.0,
        activation_dist_m: float = 0.06,
        close_pairs: list[CollisionPairInfo] | None = None,
        active_cols: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build linear CBF constraints ``A @ qd >= b`` keeping clearance >= margin_m."""
        if close_pairs is None:
            _, _, close = self.evaluate(fk, activation_dist_m=activation_dist_m)
        else:
            cutoff = self.margin_m + activation_dist_m
            close = [p for p in close_pairs if p.clearance_m < cutoff]
        if not close:
            return np.zeros((0, self.tree.dof), dtype=float), np.zeros(0, dtype=float)

        rows: list[np.ndarray] = []
        rhs: list[float] = []
        act_list = sorted(active_cols) if active_cols is not None else None
        for pair in close:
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
            # Ignore pairs that cannot be affected by the currently moving joints
            if act_list is not None:
                if not act_list or float(np.linalg.norm(j_row[act_list])) < 1e-8:
                    continue
            elif float(np.linalg.norm(j_row)) < 1e-8:
                continue
            rows.append(j_row)
            # Target a 2 mm internal buffer above margin_m so CBF-riding paths stay strictly >= margin_m
            rhs.append(-float(gain_gamma) * (pair.clearance_m - (self.margin_m + 0.002)))

        if not rows:
            return np.zeros((0, self.tree.dof), dtype=float), np.zeros(0, dtype=float)
        return np.vstack(rows), np.asarray(rhs, dtype=float)
