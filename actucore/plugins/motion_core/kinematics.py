"""Unified URDF kinematic tree for cross-embodiment whole-body control.

Supports all standard URDF joint types (``revolute``, ``continuous``,
``prismatic``, ``mimic``, ``fixed``) plus ``<inertial>`` center-of-mass
properties, cleanly separating:
- ``q_act``: actuated joints declared by downstream ``control_interface``
- ``q_obs``: passive/observed joints updated read-only from ``sensor/skeleton``

Zero per-robot hardcoding: shared ancestor chains (e.g. Cruzr Y1 vertical
prismatic rail or Kuavo 5-W 4-DoF revolute lower-body chain), locked axes
(``lower == upper``), controllable task axes, and body landmarks are all
derived directly from the URDF tree and downstream descriptor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import xml.etree.ElementTree as ET
from typing import Iterable

import numpy as np


# ── Quaternion / SE(3) math (xyzw convention, matching motus.control/1) ──────

def rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=float)


def axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle) < 1e-15:
        return np.eye(3, dtype=float)
    a = axis / norm
    x, y, z = float(a[0]), float(a[1]), float(a[2])
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=float)


def quat_xyzw_to_matrix(q: Iterable[float]) -> np.ndarray:
    qx, qy, qz, qw = [float(v) for v in q]
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        raise ValueError("quaternion must have non-zero norm")
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=float)


def matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=float)
    if q[3] < 0.0:
        q = -q
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=float)


def rotation_error_vec(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Orientation error in base frame as 3D axis-angle vector (rad)."""
    R_err = R_des @ R_cur.T
    cos_theta = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_err)) - 1.0)))
    theta = math.acos(cos_theta)
    if theta < 1e-7:
        return 0.5 * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ], dtype=float)
    if abs(math.pi - theta) < 1e-4:
        # Near 180 deg: extract axis from symmetric part (R_err + I) / 2
        M = 0.5 * (R_err + np.eye(3))
        col = int(np.argmax(np.diag(M)))
        axis = M[:, col]
        n = float(np.linalg.norm(axis))
        return (axis / n) * theta if n > 1e-9 else np.array([theta, 0.0, 0.0])
    s = 2.0 * math.sin(theta)
    return (theta / s) * np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ], dtype=float)


def make_transform(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def shortest_angular_diff(target: float, current: float) -> float:
    return (float(target) - float(current) + math.pi) % (2.0 * math.pi) - math.pi


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class UrdfJoint:
    name: str
    joint_type: str  # revolute | continuous | prismatic | fixed
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: tuple[float, float, float]
    axis: np.ndarray
    lower: float
    upper: float
    velocity: float
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0

    @property
    def unit(self) -> str:
        return "m" if self.joint_type == "prismatic" else "rad"

    @property
    def is_movable(self) -> bool:
        return self.joint_type in ("revolute", "continuous", "prismatic") and self.mimic_joint is None


@dataclass(frozen=True)
class LinkInertial:
    mass: float
    com_xyz: np.ndarray


@dataclass
class PartSpec:
    name: str
    resource: str
    unit: str
    joint_names: tuple[str, ...]
    act_indices: tuple[int, ...]
    tip_link: str
    task_kind: str  # pose | look_at | aperture
    cost_tier: int  # 0=local chain, 1=shared ancestor chain
    controllable_axes: tuple[str, ...] = ()
    joint_types: tuple[str, ...] = ()
    parent_part: str | None = None
    optical_axis_local: tuple[float, float, float] = (1.0, 0.0, 0.0)
    following_error_max: float | None = None


def _axis_str_to_vec(axis_str: str) -> np.ndarray:
    """Convert signed axis label ('+x', '-y', '+z', ...) to a 3D unit vector."""
    s = str(axis_str).strip().lower()
    mapping = {
        "+x": (1.0, 0.0, 0.0),
        "-x": (-1.0, 0.0, 0.0),
        "+y": (0.0, 1.0, 0.0),
        "-y": (0.0, -1.0, 0.0),
        "+z": (0.0, 0.0, 1.0),
        "-z": (0.0, 0.0, -1.0),
    }
    if s not in mapping:
        raise ValueError(f"invalid base axis specifier {axis_str!r}; expected one of +x/-x/+y/-y/+z/-z")
    return np.asarray(mapping[s], dtype=float)


# ── Unified URDF Kinematic Tree ──────────────────────────────────────────────

class KinematicTree:
    """Full URDF kinematic tree with actuated/observed joint separation."""

    def __init__(
        self,
        urdf_xml: str,
        descriptor: dict | None = None,
    ):
        self.urdf_xml = urdf_xml
        self.descriptor = dict(descriptor or {})
        self.joints: dict[str, UrdfJoint] = {}
        self.children_by_link: dict[str, list[UrdfJoint]] = {}
        self.parent_joint_by_link: dict[str, UrdfJoint] = {}
        self.inertials: dict[str, LinkInertial] = {}
        self.links: set[str] = set()
        self.root_link: str = ""
        self._topo_joints: list[UrdfJoint] = []

        self._parse_urdf(urdf_xml)

        # Actuated joint vector q_act from downstream control_interface
        raw_jnames = list(self.descriptor.get("joint_names") or [])
        if not raw_jnames:
            raw_jnames = [j.name for j in self._topo_joints if j.is_movable]
        self.act_joint_names: tuple[str, ...] = tuple(raw_jnames)
        self.act_index_by_name: dict[str, int] = {
            name: idx for idx, name in enumerate(self.act_joint_names)
        }
        self.dof: int = len(self.act_joint_names)

        # Limits, units, velocity scales for q_act
        limits_cfg = self.descriptor.get("limits") or {}
        desc_lower = limits_cfg.get("lower")
        desc_upper = limits_cfg.get("upper")
        desc_vel = limits_cfg.get("max_velocity")

        self.act_lower = np.zeros(self.dof, dtype=float)
        self.act_upper = np.zeros(self.dof, dtype=float)
        self.act_max_vel = np.ones(self.dof, dtype=float)
        self.act_units: list[str] = []
        self.act_types: list[str] = []
        self.act_locked = np.zeros(self.dof, dtype=bool)
        self.act_cost_tier = np.zeros(self.dof, dtype=int)

        # Build group map first so unit / resource overrides apply cleanly
        self.groups: list[dict] = self._normalize_groups(self.descriptor)
        unit_by_idx: dict[int, str] = {}
        resource_by_idx: dict[int, str] = {}
        tier_by_idx: dict[int, int] = {}
        for g in self.groups:
            off = int(g["offset"])
            cnt = int(g["count"])
            g_unit = str(g.get("unit") or "")
            g_res = str(g.get("resource") or "")
            g_tier = g.get("cost_tier")
            for k in range(off, min(off + cnt, self.dof)):
                if g_unit:
                    unit_by_idx[k] = g_unit
                if g_res:
                    resource_by_idx[k] = g_res
                if g_tier is not None:
                    tier_by_idx[k] = int(g_tier)

        for i, jname in enumerate(self.act_joint_names):
            uj = self.joints.get(jname)
            jtype = uj.joint_type if uj is not None else "revolute"
            self.act_types.append(jtype)
            self.act_units.append(unit_by_idx.get(i) or (uj.unit if uj is not None else "rad"))

            lo = float(desc_lower[i]) if desc_lower and i < len(desc_lower) else (uj.lower if uj else -math.pi)
            hi = float(desc_upper[i]) if desc_upper and i < len(desc_upper) else (uj.upper if uj else math.pi)
            if uj is not None and uj.joint_type != "continuous":
                lo = max(lo, uj.lower)
                hi = min(hi, uj.upper)
                if hi < lo - 1e-9:
                    raise ValueError(
                        f"disjoint joint limits for {jname!r}: descriptor/URDF intersection is empty (lo={lo:.4f} > hi={hi:.4f})"
                    )
                if hi < lo:
                    lo = hi = 0.5 * (lo + hi)
            self.act_lower[i] = lo
            self.act_upper[i] = hi
            self.act_locked[i] = (jtype != "continuous") and (hi <= lo + 1e-9)

            vel = (
                float(desc_vel[i])
                if desc_vel and i < len(desc_vel) and float(desc_vel[i]) > 0
                else (uj.velocity if uj and uj.velocity > 0 else (0.3 if self.act_units[i] == "m" else 1.0))
            )
            self.act_max_vel[i] = max(vel, 1e-3)

            self.act_cost_tier[i] = tier_by_idx.get(i, 0)

        # Nominal resting posture: initialize to a safe 10% interior point (avoiding
        # asymmetric boundary singularities offline), then update to the robot's
        # first measured posture at start() via set_nominal_pose().
        self.q_nom = np.zeros(self.dof, dtype=float)
        self.q_nom_source = "interior_fallback"
        for i in range(self.dof):
            lo, hi = self.act_lower[i], self.act_upper[i]
            if self.act_types[i] == "continuous" or self.act_locked[i]:
                self.q_nom[i] = 0.0 if self.act_types[i] == "continuous" else lo
            else:
                span = hi - lo
                margin = 0.10 * span
                inner_lo = lo + margin
                inner_hi = hi - margin
                if inner_lo <= 0.0 <= inner_hi:
                    self.q_nom[i] = 0.0
                else:
                    self.q_nom[i] = max(inner_lo, min(inner_hi, 0.0))

        # Precompute static 4x4 <origin xyz rpy> transforms once per joint (before _build_parts FK calls)
        self._origin_transforms: dict[str, np.ndarray] = {
            uj.name: make_transform(rpy_to_matrix(uj.origin_rpy), uj.origin_xyz)
            for uj in self._topo_joints
        }
        self.base_frame_info: dict = self._build_base_frame_info()
        self.base_forward_vec: np.ndarray = _axis_str_to_vec(self.base_frame_info["axes"]["forward"])
        self.base_left_vec: np.ndarray = _axis_str_to_vec(self.base_frame_info["axes"]["left"])
        self.base_up_vec: np.ndarray = _axis_str_to_vec(self.base_frame_info["axes"]["up"])
        self.parts: dict[str, PartSpec] = {}
        self.shared_ancestor_indices: tuple[int, ...] = ()
        self._build_parts()
        self.has_rotational_torso_pitch: bool = self._detect_rotational_torso_pitch()
        self.max_reach_m: float = self._estimate_max_reach_m()
        self.support_radius_m: float | None = self._descriptor_support_radius_m()
        # Precompute downstream link subtree for each actuated joint (for diagonal kinetic-energy inertia)
        self._subtree_links: list[tuple[str, ...]] = self._build_subtree_links()

    def set_nominal_pose(self, q_meas: np.ndarray) -> None:
        """Seed nominal posture regularizer from measured start pose."""
        q = np.asarray(q_meas, dtype=float)
        if q.shape == (self.dof,) and np.all(np.isfinite(q)):
            self.q_nom = q.copy()
            self.q_nom_source = "measured_start"

    # ── URDF Parsing ─────────────────────────────────────────────────────────

    def _parse_urdf(self, urdf_xml: str) -> None:
        if not isinstance(urdf_xml, str) or not urdf_xml or len(urdf_xml) > 2 * 1024 * 1024:
            raise ValueError("URDF XML must be a non-empty string <= 2 MiB")
        upper_xml = urdf_xml.upper()
        if "<!DOCTYPE" in upper_xml or "<!ENTITY" in upper_xml:
            raise ValueError("URDF XML must not contain DOCTYPE or ENTITY declarations")
        root = ET.fromstring(urdf_xml)
        child_links: set[str] = set()

        for link_el in root.findall("link"):
            lname = link_el.attrib.get("name", "").strip()
            if not lname:
                continue
            self.links.add(lname)
            inert_el = link_el.find("inertial")
            if inert_el is not None:
                mass_el = inert_el.find("mass")
                orig_el = inert_el.find("origin")
                mass = float(mass_el.attrib.get("value", "0")) if mass_el is not None else 0.0
                xyz_s = orig_el.attrib.get("xyz", "0 0 0") if orig_el is not None else "0 0 0"
                com = np.array([float(x) for x in xyz_s.split()[:3]], dtype=float)
                if mass > 0.0:
                    self.inertials[lname] = LinkInertial(mass=mass, com_xyz=com)

        for j_el in root.findall("joint"):
            jname = j_el.attrib.get("name", "").strip()
            jtype = j_el.attrib.get("type", "fixed").strip().lower()
            p_el = j_el.find("parent")
            c_el = j_el.find("child")
            if not jname or p_el is None or c_el is None:
                continue
            parent = p_el.attrib["link"]
            child = c_el.attrib["link"]
            self.links.add(parent)
            self.links.add(child)
            child_links.add(child)

            orig = j_el.find("origin")
            xyz = np.array(
                [float(x) for x in (orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0").split()[:3]],
                dtype=float,
            )
            rpy_vals = [
                float(x) for x in (orig.attrib.get("rpy", "0 0 0") if orig is not None else "0 0 0").split()[:3]
            ]
            rpy = (rpy_vals[0], rpy_vals[1], rpy_vals[2])

            ax_el = j_el.find("axis")
            axis = np.array(
                [float(x) for x in (ax_el.attrib.get("xyz", "0 0 1") if ax_el is not None else "0 0 1").split()[:3]],
                dtype=float,
            )
            anorm = float(np.linalg.norm(axis))
            if anorm > 1e-12:
                axis = axis / anorm

            lim = j_el.find("limit")
            if jtype == "continuous":
                lo, hi = -1e6, 1e6
            elif lim is not None:
                lo = float(lim.attrib.get("lower", str(-math.pi)))
                hi = float(lim.attrib.get("upper", str(math.pi)))
            else:
                lo, hi = -math.pi, math.pi
            vel = float(lim.attrib.get("velocity", "1.0")) if lim is not None else 1.0

            mimic_el = j_el.find("mimic")
            mimic_j = mimic_el.attrib.get("joint") if mimic_el is not None else None
            mimic_m = float(mimic_el.attrib.get("multiplier", "1.0")) if mimic_el is not None else 1.0
            mimic_o = float(mimic_el.attrib.get("offset", "0.0")) if mimic_el is not None else 0.0

            uj = UrdfJoint(
                name=jname,
                joint_type=jtype,
                parent=parent,
                child=child,
                origin_xyz=xyz,
                origin_rpy=rpy,
                axis=axis,
                lower=lo,
                upper=hi,
                velocity=vel,
                mimic_joint=mimic_j,
                mimic_multiplier=mimic_m,
                mimic_offset=mimic_o,
            )
            self.joints[jname] = uj
            self.children_by_link.setdefault(parent, []).append(uj)
            self.parent_joint_by_link[child] = uj

        roots = sorted(self.links - child_links)
        if "base_link" in roots:
            self.root_link = "base_link"
        elif roots:
            self.root_link = roots[0]
        elif self.links:
            self.root_link = sorted(self.links)[0]

        # Topological BFS order from root_link
        queue = [self.root_link]
        visited = {self.root_link}
        while queue:
            cur = queue.pop(0)
            for uj in self.children_by_link.get(cur, []):
                self._topo_joints.append(uj)
                if uj.child not in visited:
                    visited.add(uj.child)
                    queue.append(uj.child)

    def _normalize_groups(self, descriptor: dict) -> list[dict]:
        groups = descriptor.get("groups")
        if groups:
            return [dict(g) for g in groups]
        if self.dof > 0:
            return [{
                "name": "arm",
                "offset": 0,
                "count": self.dof,
                "unit": (descriptor.get("units") or {}).get("angle", "rad"),
                "resource": "arm",
            }]
        return []

    def _chain_to_root(self, link: str) -> list[UrdfJoint]:
        chain: list[UrdfJoint] = []
        cur = link
        seen: set[str] = set()
        while cur in self.parent_joint_by_link and cur not in seen:
            seen.add(cur)
            uj = self.parent_joint_by_link[cur]
            chain.append(uj)
            cur = uj.parent
        chain.reverse()
        return chain

    def _deepest_link_for_joints(self, joint_names: Iterable[str]) -> str:
        best_link = self.root_link
        best_depth = -1
        for jn in joint_names:
            uj = self.joints.get(jn)
            if uj is None:
                continue
            d = len(self._chain_to_root(uj.child))
            if d >= best_depth:
                best_depth = d
                best_link = uj.child
        # Follow single fixed-joint tip extensions (e.g. wrist -> eef / hand_eef)
        cur = best_link
        for _ in range(4):
            fixed_children = [
                j for j in self.children_by_link.get(cur, [])
                if j.joint_type == "fixed"
            ]
            if len(fixed_children) == 1:
                cur = fixed_children[0].child
            else:
                break
        return cur

    def _build_parts(self) -> None:
        arm_chains: list[list[int]] = []
        fk_nom = self.forward_kinematics(self.q_nom)
        for g in self.groups:
            gname = str(g["name"])
            off = int(g["offset"])
            cnt = int(g["count"])
            indices = tuple(range(off, min(off + cnt, self.dof)))
            jnames = tuple(self.act_joint_names[i] for i in indices)
            res = str(g.get("resource") or "").lower()
            unit = str(g.get("unit") or (self.act_units[indices[0]] if indices else "rad"))
            tier = int(g.get("cost_tier")) if g.get("cost_tier") is not None else (
                self.act_cost_tier[indices[0]] if indices else 0
            )
            explicit_tip = g.get("tip_link")
            if explicit_tip is not None:
                tip_str = str(explicit_tip).strip()
                if not tip_str or tip_str not in self.links:
                    raise ValueError(
                        f"descriptor.groups[{gname!r}].tip_link {explicit_tip!r} does not exist in URDF links"
                    )
                tip_link = tip_str
            else:
                tip_link = self._deepest_link_for_joints(jnames)

            raw_task_kind = g.get("task_kind")
            if raw_task_kind is not None:
                tk = str(raw_task_kind).strip().lower()
                if tk not in ("pose", "look_at", "aperture"):
                    raise ValueError(
                        f"descriptor.groups[{gname!r}].task_kind must be 'pose', 'look_at', or 'aperture' (got {raw_task_kind!r})"
                    )
                task_kind = tk
            elif res in ("gripper", "hand", "fingers") or unit in ("normalized", "ratio"):
                task_kind = "aperture"
            elif res == "head":
                task_kind = "look_at"
            else:
                task_kind = "pose"

            raw_ferr = g.get("following_error_max")
            following_error_max: float | None = None
            if raw_ferr is not None:
                if isinstance(raw_ferr, bool) or not isinstance(raw_ferr, (int, float)):
                    raise ValueError(
                        f"descriptor.groups[{gname!r}].following_error_max must be a positive number"
                    )
                f_val = float(raw_ferr)
                if not math.isfinite(f_val) or f_val <= 0.0:
                    raise ValueError(
                        f"descriptor.groups[{gname!r}].following_error_max must be finite and > 0"
                    )
                following_error_max = f_val

            raw_opt_axis = g.get("optical_axis")
            if raw_opt_axis is not None:
                if (
                    not isinstance(raw_opt_axis, (list, tuple))
                    or len(raw_opt_axis) != 3
                    or any(isinstance(v, bool) for v in raw_opt_axis)
                ):
                    raise ValueError(
                        f"descriptor.groups[{gname!r}].optical_axis must be a 3-element numeric vector"
                    )
                v_opt = np.asarray([float(v) for v in raw_opt_axis], dtype=float)
                n_opt = float(np.linalg.norm(v_opt))
                if not np.all(np.isfinite(v_opt)) or n_opt < 1e-6:
                    raise ValueError(
                        f"descriptor.groups[{gname!r}].optical_axis must be a finite non-zero 3-vector"
                    )
                v_opt = v_opt / n_opt
                optical_axis_local = (float(v_opt[0]), float(v_opt[1]), float(v_opt[2]))
            elif task_kind == "look_at" and tip_link in fk_nom:
                R_nom = fk_nom[tip_link][:3, :3]
                best_ax = (1.0, 0.0, 0.0)
                best_dot = -2.0
                for ax in (
                    (1.0, 0.0, 0.0),
                    (-1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, -1.0, 0.0),
                    (0.0, 0.0, 1.0),
                    (0.0, 0.0, -1.0),
                ):
                    d = float(np.dot(R_nom @ np.asarray(ax, dtype=float), self.base_forward_vec))
                    if d > best_dot + 1e-9:
                        best_dot = d
                        best_ax = ax
                optical_axis_local = best_ax
            else:
                optical_axis_local = (1.0, 0.0, 0.0)

            jtypes = tuple(self.act_types[i] for i in indices)
            spec = PartSpec(
                name=gname,
                resource=res or gname,
                unit=unit,
                joint_names=jnames,
                act_indices=indices,
                tip_link=tip_link,
                task_kind=task_kind,
                cost_tier=tier,
                joint_types=jtypes,
                optical_axis_local=optical_axis_local,
                following_error_max=following_error_max,
            )
            self.parts[gname] = spec

            if task_kind == "pose" and tier == 0 and tip_link in self.links:
                chain_act = [
                    self.act_index_by_name[j.name]
                    for j in self._chain_to_root(tip_link)
                    if j.name in self.act_index_by_name
                ]
                arm_chains.append(chain_act)

        # Shared ancestor detection (LCA joints shared by >=2 arms, or explicitly tier 1)
        shared: set[int] = {i for i in range(self.dof) if self.act_cost_tier[i] == 1}
        if len(arm_chains) >= 2:
            common = set(arm_chains[0])
            for ch in arm_chains[1:]:
                common &= set(ch)
            shared |= common
            for i in common:
                if self.act_cost_tier[i] == 0:
                    self.act_cost_tier[i] = 1
        self.shared_ancestor_indices = tuple(sorted(shared))

        # Derive parent_part purely from URDF ancestor topology (nearest upstream actuated part)
        owner_by_act_idx: dict[int, str] = {}
        for pname, spec in self.parts.items():
            for idx in spec.act_indices:
                owner_by_act_idx[idx] = pname
        for pname, spec in self.parts.items():
            if not spec.act_indices or spec.tip_link not in self.links:
                continue
            own_set = set(spec.act_indices)
            chain = self._chain_to_root(spec.tip_link)
            nearest_parent: str | None = None
            for uj in reversed(chain):
                idx = self.act_index_by_name.get(uj.name)
                if idx is not None and idx not in own_set:
                    nearest_parent = owner_by_act_idx.get(idx)
                    if nearest_parent is not None:
                        break
            spec.parent_part = nearest_parent

        # Compute controllable_axes as the union across nominal + deterministic
        # interior poses so arms whose q_nom is a straight-up singularity (e.g.
        # 6/7-DoF tabletop arms like CR3/RM75) still report all 6 controllable axes.
        sample_qs: list[np.ndarray] = [self.q_nom]
        if self.dof > 0:
            span = np.where(
                np.isfinite(self.act_upper - self.act_lower),
                self.act_upper - self.act_lower,
                2.0,
            )
            q_lo = np.where(np.isfinite(self.act_lower), self.act_lower, -1.0)
            q_s1 = np.where(self.act_locked, self.q_nom, q_lo + 0.35 * span)
            q_s2 = np.where(
                self.act_locked,
                self.q_nom,
                q_lo + np.array([0.65 if (i % 2 == 0) else 0.30 for i in range(self.dof)], dtype=float) * span,
            )
            sample_qs.extend([q_s1, q_s2])
        sample_fks = [self.forward_kinematics(qs) for qs in sample_qs]
        axis_labels = ("x", "y", "z", "rx", "ry", "rz")
        for p in self.parts.values():
            if p.task_kind == "aperture":
                p.controllable_axes = ("aperture",)
            elif p.task_kind == "look_at":
                p.controllable_axes = ("yaw", "pitch")
            else:
                active = [False] * 6
                for fk_s in sample_fks:
                    J = self.link_jacobian(p.tip_link, fk_s)
                    J_local = J[:, list(p.act_indices)] if p.act_indices else J
                    for r in range(6):
                        if float(np.linalg.norm(J_local[r, :])) > 1e-4:
                            active[r] = True
                p.controllable_axes = tuple(axis_labels[r] for r in range(6) if active[r])

    def _detect_rotational_torso_pitch(self) -> bool:
        """True only if shared torso chain contains non-locked revolute pitch/roll axes."""
        if not self.shared_ancestor_indices:
            return False
        fk_nom = self.forward_kinematics(self.q_nom)
        for idx in self.shared_ancestor_indices:
            if self.act_locked[idx] or self.act_types[idx] == "prismatic":
                continue
            jname = self.act_joint_names[idx]
            uj = self.joints.get(jname)
            if uj is None:
                continue
            T_child = fk_nom.get(uj.child)
            if T_child is None:
                continue
            world_axis = T_child[:3, :3] @ uj.axis
            # If rotational axis has significant horizontal component (perpendicular to base_up_vec), upright constraint applies
            horiz = world_axis - float(np.dot(world_axis, self.base_up_vec)) * self.base_up_vec
            if float(np.linalg.norm(horiz)) > 0.35:
                return True
        return False

    def _estimate_max_reach_m(self) -> float:
        fk_nom = self.forward_kinematics(self.q_nom)
        max_r = 0.5
        for T in fk_nom.values():
            r = float(np.linalg.norm(T[:3, 3]))
            if r > max_r:
                max_r = r
        return max_r

    def _descriptor_support_radius_m(self) -> float | None:
        """Return driver-declared CoM support polygon radius, or None (never invent a fail-open default)."""
        declared = self.descriptor.get("support_radius_m")
        if (
            isinstance(declared, (int, float))
            and not isinstance(declared, bool)
            and math.isfinite(float(declared))
            and float(declared) > 0.02
        ):
            return float(declared)
        return None

    def _build_subtree_links(self) -> list[tuple[str, ...]]:
        subtrees: list[tuple[str, ...]] = []
        for jname in self.act_joint_names:
            uj = self.joints.get(jname)
            if uj is None:
                subtrees.append(())
                continue
            links: list[str] = []
            q = [uj.child]
            seen = {uj.child}
            while q:
                cur = q.pop(0)
                links.append(cur)
                for cj in self.children_by_link.get(cur, []):
                    if cj.child not in seen:
                        seen.add(cj.child)
                        q.append(cj.child)
            subtrees.append(tuple(links))
        return subtrees

    def joint_effective_inertia(self, fk: dict[str, np.ndarray]) -> np.ndarray:
        """Diagonal kinetic-energy inertia M_ii(q) derived from URDF <inertial>.

        Lightweight distal wrist/arm joints naturally have tiny M_ii(q), while
        heavy shared torso/lift joints carrying the entire upper body naturally
        have 20x-100x larger M_ii(q) — zero hand-tuned per-robot weight ratios.
        Falls back to geometric subtree size when <inertial> is absent.
        """
        M_diag = np.ones(self.dof, dtype=float)
        has_mass = bool(self.inertials)
        for i, jname in enumerate(self.act_joint_names):
            uj = self.joints.get(jname)
            if uj is None or uj.child not in fk:
                continue
            T_j = fk[uj.child]
            p_j = T_j[:3, 3]
            axis_w = T_j[:3, :3] @ uj.axis
            inertia = 0.0
            for lname in self._subtree_links[i]:
                T_l = fk.get(lname)
                if T_l is None:
                    continue
                if has_mass:
                    inert = self.inertials.get(lname)
                    if inert is None or inert.mass <= 0.0:
                        continue
                    p_c = T_l[:3, 3] + T_l[:3, :3] @ inert.com_xyz
                    m = inert.mass
                else:
                    p_c = T_l[:3, 3]
                    m = 1.0
                if uj.joint_type == "prismatic":
                    inertia += m
                else:
                    v = np.cross(axis_w, p_c - p_j)
                    inertia += m * (float(np.dot(v, v)) + 0.005)
            M_diag[i] = max(inertia, 1e-3)
        # Normalize so median tier-0 arm inertia is ~1.0 (dimensionless physical ratio)
        arm_vals = [M_diag[i] for i in range(self.dof) if self.act_cost_tier[i] == 0 and not self.act_locked[i]]
        ref = float(np.median(arm_vals)) if arm_vals else float(np.median(M_diag))
        return np.clip(M_diag / max(ref, 1e-4), 0.25, 200.0)

    def torso_tilt_rad(self, fk: dict[str, np.ndarray]) -> float:
        """Tilt angle (rad) of shared torso up axis from vertical (0 when no rotational pitch)."""
        if not self.has_rotational_torso_pitch or not self.shared_ancestor_indices:
            return 0.0
        torso_link = self._deepest_link_for_joints(
            self.act_joint_names[i] for i in self.shared_ancestor_indices
        )
        T = fk.get(torso_link)
        if T is None:
            return 0.0
        up_cur = T[:3, :3] @ self.base_up_vec
        cos_tilt = max(-1.0, min(1.0, float(np.dot(up_cur, self.base_up_vec))))
        return math.acos(cos_tilt)

    def _build_base_frame_info(self) -> dict:
        declared = self.descriptor.get("base_axes")
        if isinstance(declared, dict) and {"forward", "left", "up"} <= set(declared):
            fwd = str(declared["forward"]).strip().lower()
            left = str(declared["left"]).strip().lower()
            up = str(declared["up"]).strip().lower()
            # Validate axis strings fail-closed
            _axis_str_to_vec(fwd)
            _axis_str_to_vec(left)
            _axis_str_to_vec(up)
            return {
                "name": self.root_link or "base_link",
                "axes": {
                    "forward": fwd,
                    "left": left,
                    "up": up,
                },
                "source": "driver_declared",
            }
        return {
            "name": self.root_link or "base_link",
            "axes": {"forward": "+x", "left": "+y", "up": "+z"},
            "source": "rep103_default",
        }

    # ── Forward Kinematics & Jacobians ───────────────────────────────────────

    def _joint_value_map(self, q_act: np.ndarray, q_obs: dict[str, float] | None = None) -> dict[str, float]:
        q_map: dict[str, float] = {}
        if q_obs:
            for k, v in q_obs.items():
                q_map[k] = float(v)
        for i, jname in enumerate(self.act_joint_names):
            q_map[jname] = float(q_act[i])
        # Resolve mimic joints
        for uj in self._topo_joints:
            if uj.mimic_joint is not None:
                base_val = q_map.get(uj.mimic_joint, 0.0)
                q_map[uj.name] = uj.mimic_multiplier * base_val + uj.mimic_offset
        return q_map

    def forward_kinematics(
        self,
        q_act: np.ndarray,
        q_obs: dict[str, float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute 4x4 homogeneous transforms of every URDF link in root_link frame."""
        q_map = self._joint_value_map(q_act, q_obs)
        transforms: dict[str, np.ndarray] = {self.root_link: np.eye(4, dtype=float)}
        origin_tf = self._origin_transforms
        for uj in self._topo_joints:
            T_parent = transforms.get(uj.parent)
            if T_parent is None:
                continue
            T_base = T_parent @ origin_tf[uj.name]
            jtype = uj.joint_type
            if jtype == "fixed":
                transforms[uj.child] = T_base
                continue
            val = q_map.get(uj.name, 0.0)
            if jtype in ("revolute", "continuous"):
                if abs(val) < 1e-12:
                    transforms[uj.child] = T_base
                else:
                    T_out = T_base.copy()
                    T_out[:3, :3] = T_base[:3, :3] @ axis_angle_to_matrix(uj.axis, val)
                    transforms[uj.child] = T_out
            elif jtype == "prismatic":
                if abs(val) < 1e-12:
                    transforms[uj.child] = T_base
                else:
                    T_out = T_base.copy()
                    T_out[:3, 3] = T_base[:3, 3] + T_base[:3, :3] @ (uj.axis * val)
                    transforms[uj.child] = T_out
            else:
                transforms[uj.child] = T_base
        return transforms

    def part_pose(
        self,
        part_name: str,
        fk: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (position_m[3], R[3x3]) of the part's TCP in base_link frame."""
        part = self.parts[part_name]
        T = fk[part.tip_link]
        R = T[:3, :3]
        p = T[:3, 3]
        return p, R

    def link_jacobian(
        self,
        link_name: str,
        fk: dict[str, np.ndarray],
        local_offset: np.ndarray | None = None,
    ) -> np.ndarray:
        """6 x dof geometric Jacobian of a point on `link_name` w.r.t. q_act."""
        J = np.zeros((6, self.dof), dtype=float)
        T_tip = fk.get(link_name)
        if T_tip is None:
            return J
        p_tip = T_tip[:3, 3] + (T_tip[:3, :3] @ local_offset if local_offset is not None else 0.0)

        for uj in self._chain_to_root(link_name):
            # Support direct actuated joint OR mimic of an actuated joint
            if uj.mimic_joint is not None:
                idx = self.act_index_by_name.get(uj.mimic_joint)
                scale = uj.mimic_multiplier
            else:
                idx = self.act_index_by_name.get(uj.name)
                scale = 1.0
            if idx is None or self.act_locked[idx]:
                continue
            T_child = fk.get(uj.child)
            if T_child is None:
                continue
            axis_w = T_child[:3, :3] @ uj.axis
            if uj.joint_type == "prismatic":
                J[:3, idx] += scale * axis_w
            elif uj.joint_type in ("revolute", "continuous"):
                p_j = T_child[:3, 3]
                dx = float(p_tip[0] - p_j[0])
                dy = float(p_tip[1] - p_j[1])
                dz = float(p_tip[2] - p_j[2])
                ax = float(axis_w[0])
                ay = float(axis_w[1])
                az = float(axis_w[2])
                J[0, idx] += scale * (ay * dz - az * dy)
                J[1, idx] += scale * (az * dx - ax * dz)
                J[2, idx] += scale * (ax * dy - ay * dx)
                J[3, idx] += scale * ax
                J[4, idx] += scale * ay
                J[5, idx] += scale * az
        return J

    def gaze_jacobian_and_error(
        self,
        part_name: str,
        target_m: np.ndarray,
        fk: dict[str, np.ndarray],
        optical_axis_local: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """2D/3D gaze task: align part's optical axis (declared or auto-detected) to point at target_m."""
        p_head, R_head = self.part_pose(part_name, fk)
        axis_loc = (
            np.asarray(optical_axis_local, dtype=float)
            if optical_axis_local is not None
            else np.asarray(self.parts[part_name].optical_axis_local, dtype=float)
        )
        u_cur = R_head @ (axis_loc / max(float(np.linalg.norm(axis_loc)), 1e-12))
        diff = np.asarray(target_m, dtype=float) - p_head
        dist = float(np.linalg.norm(diff))
        if dist < 1e-6:
            return np.zeros((3, self.dof), dtype=float), np.zeros(3, dtype=float)
        u_des = diff / dist
        # Angular velocity error that rotates u_cur toward u_des: e_w = u_cur x u_des
        err = np.cross(u_cur, u_des)
        # Since du_cur/dt = w x u_cur = -[u_cur]_x w, we directly track angular velocity w_des = err
        J_full = self.link_jacobian(self.parts[part_name].tip_link, fk)
        # Project out roll around u_cur so only 2D gaze pitch/yaw are penalized
        P_perp = np.eye(3) - np.outer(u_cur, u_cur)
        return P_perp @ J_full[3:, :], P_perp @ err

    def com_position_and_jacobian(
        self,
        fk: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Whole-body Center of Mass position (m) and 3 x dof Jacobian."""
        total_mass = 0.0
        com = np.zeros(3, dtype=float)
        J_com = np.zeros((3, self.dof), dtype=float)
        for lname, inert in self.inertials.items():
            T = fk.get(lname)
            if T is None or inert.mass <= 0.0:
                continue
            p_c = T[:3, 3] + T[:3, :3] @ inert.com_xyz
            com += inert.mass * p_c
            J_l = self.link_jacobian(lname, fk, inert.com_xyz)
            J_com += inert.mass * J_l[:3, :]
            total_mass += inert.mass
        if total_mass <= 1e-9:
            return np.zeros(3, dtype=float), np.zeros((3, self.dof), dtype=float), 0.0
        return com / total_mass, J_com / total_mass, total_mass

    def torso_upright_error_and_jacobian(
        self,
        fk: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Keep shared torso link's up axis aligned with base_up_vec (skipped when no rotational pitch)."""
        if not self.has_rotational_torso_pitch or not self.shared_ancestor_indices:
            return np.zeros(2, dtype=float), np.zeros((2, self.dof), dtype=float)
        # Deepest child link of shared ancestor joints
        torso_link = self._deepest_link_for_joints(
            self.act_joint_names[i] for i in self.shared_ancestor_indices
        )
        T = fk.get(torso_link)
        if T is None:
            return np.zeros(2, dtype=float), np.zeros((2, self.dof), dtype=float)
        up_des = self.base_up_vec
        up_cur = T[:3, :3] @ up_des
        w_err = np.cross(up_cur, up_des)
        J_full = self.link_jacobian(torso_link, fk)
        B_horiz = np.vstack([self.base_forward_vec, self.base_left_vec])
        return B_horiz @ w_err, B_horiz @ J_full[3:, :]

    def chain_landmarks_m(self, fk: dict[str, np.ndarray]) -> dict[str, list[float]]:
        """Embodiment-agnostic 3D kinematic chain landmarks in base_link frame."""
        out: dict[str, list[float]] = {
            "base": [0.0, 0.0, 0.0],
        }
        # Lowest structural link (when base_link is elevated above support surface)
        if fk:
            low_lk = min(fk.keys(), key=lambda lk: float(fk[lk][2, 3]))
            if float(fk[low_lk][2, 3]) < -0.15:
                out["base_bottom"] = [round(float(v), 4) for v in fk[low_lk][:3, 3]]

        for pname, spec in self.parts.items():
            if spec.tip_link in fk:
                p, _ = self.part_pose(pname, fk)
                out[pname] = [round(float(v), 4) for v in p]
            # For multi-joint pose chains (>=3 DoF, cost_tier==0), expose chain root and
            # midpoint 3D coordinates using standard kinematic names (never body-part labels).
            if spec.task_kind == "pose" and spec.cost_tier == 0 and len(spec.act_indices) >= 3:
                root_j = self.joints.get(self.act_joint_names[spec.act_indices[0]])
                mid_j = self.joints.get(self.act_joint_names[spec.act_indices[len(spec.act_indices) // 2]])
                if root_j is not None and root_j.child in fk:
                    out[f"{pname}_root"] = [round(float(v), 4) for v in fk[root_j.child][:3, 3]]
                if mid_j is not None and mid_j.child in fk:
                    out[f"{pname}_mid"] = [round(float(v), 4) for v in fk[mid_j.child][:3, 3]]
        return out

    def active_indices_for_parts(self, part_names: Iterable[str], *, include_shared: bool = False) -> set[int]:
        """Return actuated indices belonging strictly to ``part_names``.

        Shared torso/lift ancestors are ONLY included when ``include_shared=True``
        (used exclusively by read-only reachability diagnostics to suggest a
        torso adjustment to the Agent — never to silently move torso during an
        arm command).
        """
        allowed: set[int] = set()
        for pn in part_names:
            if pn in self.parts:
                allowed.update(self.parts[pn].act_indices)
        if include_shared:
            allowed.update(self.shared_ancestor_indices)
        return {i for i in allowed if not self.act_locked[i]}
