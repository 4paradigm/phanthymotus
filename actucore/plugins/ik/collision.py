"""通用 URDF 连杆胶囊体自碰撞检测（纯 NumPy + 标准库，无外部物理引擎依赖）。

设计要点：
- 解析整棵 URDF 运动学树（含躯干、头部、双臂、底座），对每段有长度的父→子连杆自动
  生成胶囊体（线段 A->B + 半径 r），并优先采用 URDF `<collision>` 里的基本几何体
  （cylinder / sphere / box）尺寸；无 `<collision>` 时按连杆语义自动赋予保守半径。
- 自动豁免树拓扑距离 <= 2 的相邻连杆，以及在参考构型（全零位）下已静态接触的连杆对，
  消除静止误报。
- 采用解析 3D 线段-线段最短距离（Capsule-Capsule），单次全树检测仅 ~0.1 ms，可直接
  放在批量轨迹预检和 30 Hz 在线流式门禁中实现 fail-closed 自碰撞拦截。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

import numpy as np

from .solver import (
    KinematicsError,
    MAX_URDF_BYTES,
    _axis_angle_to_matrix,
    _parse_floats,
    _rpy_to_matrix,
)

DEFAULT_ARM_LINK_RADIUS_M = 0.040
DEFAULT_BODY_LINK_RADIUS_M = 0.095
DEFAULT_FINGER_LINK_RADIUS_M = 0.012
DEFAULT_SAFETY_MARGIN_M = 0.010
_BODY_KEYWORDS = ("torso", "waist", "chest", "pelvis", "base", "head", "neck", "body", "leg", "knee")
_FINGER_KEYWORDS = ("finger", "thumb", "index", "middle", "ring", "little", "pinky", "distal", "phalanx")


@dataclass(frozen=True)
class CollisionCheckResult:
    colliding: bool
    min_clearance_m: float
    pair: tuple[str, str] | None = None
    reason: str = ""


@dataclass(frozen=True)
class _TreeJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_p: np.ndarray
    origin_R: np.ndarray
    axis: np.ndarray


@dataclass(frozen=True)
class _CapsuleSpec:
    """绑定在某 link 局部坐标系下的胶囊体段（local_a -> local_b，半径 radius）。"""
    label: str
    link: str
    local_a: np.ndarray
    local_b: np.ndarray
    radius: float
    child_link: str = ""


def segment_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """3D 闭线段 [a0, a1] 与 [b0, b1] 之间的精确最短欧氏距离（Ericson 算法）。"""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    eps = 1e-12

    if a <= eps and c <= eps:
        return float(np.linalg.norm(w))
    if a <= eps:
        s = 0.0
        t = max(0.0, min(1.0, e / c))
    else:
        if c <= eps:
            t = 0.0
            s = max(0.0, min(1.0, -d / a))
        else:
            denom = a * c - b * b
            if denom > eps:
                s = max(0.0, min(1.0, (b * e - c * d) / denom))
            else:
                s = 0.0
            t = (b * s + e) / c
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -d / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - d) / a))

    diff = w + s * u - t * v
    return float(np.linalg.norm(diff))


def _segment_distances_batch(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> np.ndarray:
    """Vectorized Ericson segment-to-segment distances for `(N, 3)` endpoint arrays."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = np.einsum("ij,ij->i", u, u)
    b = np.einsum("ij,ij->i", u, v)
    c = np.einsum("ij,ij->i", v, v)
    d = np.einsum("ij,ij->i", u, w)
    e = np.einsum("ij,ij->i", v, w)
    eps = 1e-12

    a_zero = a <= eps
    c_zero = c <= eps
    both_zero = a_zero & c_zero
    denom = a * c - b * b
    safe_a = np.where(a_zero, 1.0, a)
    safe_c = np.where(c_zero, 1.0, c)
    safe_denom = np.where(denom > eps, denom, 1.0)

    s = np.where(denom > eps, np.clip((b * e - c * d) / safe_denom, 0.0, 1.0), 0.0)
    t = (b * s + e) / safe_c
    t_neg = t < 0.0
    t_gt1 = t > 1.0
    s = np.where(t_neg, np.clip(-d / safe_a, 0.0, 1.0), s)
    t = np.where(t_neg, 0.0, t)
    s = np.where(t_gt1, np.clip((b - d) / safe_a, 0.0, 1.0), s)
    t = np.where(t_gt1, 1.0, t)

    s = np.where(a_zero, 0.0, s)
    t = np.where(a_zero & ~c_zero, np.clip(e / safe_c, 0.0, 1.0), t)
    t = np.where(c_zero, 0.0, t)
    s = np.where(c_zero & ~a_zero, np.clip(-d / safe_a, 0.0, 1.0), s)
    s = np.where(both_zero, 0.0, s)
    t = np.where(both_zero, 0.0, t)

    diff = w + s[:, None] * u - t[:, None] * v
    return np.linalg.norm(diff, axis=1)


def _default_radius_for_link(link_name: str, arm_radius: float, body_radius: float) -> float:
    low = link_name.lower()
    if any(k in low for k in _FINGER_KEYWORDS):
        return min(arm_radius, DEFAULT_FINGER_LINK_RADIUS_M)
    if any(k in low for k in _BODY_KEYWORDS):
        return body_radius
    return arm_radius


def _collision_primitives(link_el: ET.Element, link_name: str) -> list[_CapsuleSpec]:
    """从 <link><collision><geometry> 提取基本几何体近似为胶囊体。"""
    specs: list[_CapsuleSpec] = []
    for idx, col in enumerate(link_el.findall("collision")):
        geom = col.find("geometry")
        if geom is None:
            continue
        origin_el = col.find("origin")
        xyz = np.array(
            _parse_floats(origin_el.get("xyz") if origin_el is not None else None, (0.0, 0.0, 0.0)),
            dtype=np.float64,
        )
        rpy = _parse_floats(origin_el.get("rpy") if origin_el is not None else None, (0.0, 0.0, 0.0))
        R = _rpy_to_matrix(rpy)

        cyl = geom.find("cylinder")
        sph = geom.find("sphere")
        box = geom.find("box")
        if cyl is not None:
            r = float(cyl.get("radius", 0.05))
            length = float(cyl.get("length", 0.0))
            half = max(0.0, 0.5 * length - r)
            axis_z = R[:, 2] * half
            specs.append(_CapsuleSpec(
                label=f"{link_name}:col{idx}", link=link_name,
                local_a=xyz - axis_z, local_b=xyz + axis_z, radius=max(0.01, r),
            ))
        elif sph is not None:
            r = float(sph.get("radius", 0.05))
            specs.append(_CapsuleSpec(
                label=f"{link_name}:col{idx}", link=link_name,
                local_a=xyz, local_b=xyz, radius=max(0.01, r),
            ))
        elif box is not None:
            sx, sy, sz = _parse_floats(box.get("size"), (0.1, 0.1, 0.1))
            dims = sorted([(sx, 0), (sy, 1), (sz, 2)], key=lambda item: item[0])
            r = 0.5 * math.hypot(dims[0][0], dims[1][0]) * 0.7
            major_len, major_axis = dims[2]
            half = max(0.0, 0.5 * major_len - r)
            vec = R[:, major_axis] * half
            specs.append(_CapsuleSpec(
                label=f"{link_name}:col{idx}", link=link_name,
                local_a=xyz - vec, local_b=xyz + vec, radius=max(0.01, r),
            ))
    return specs


class SelfCollisionChecker:
    """整棵 URDF 运动学树的通用胶囊体自碰撞检测器。"""

    def __init__(
        self,
        urdf_xml: str,
        *,
        arm_link_radius_m: float = DEFAULT_ARM_LINK_RADIUS_M,
        body_link_radius_m: float = DEFAULT_BODY_LINK_RADIUS_M,
        safety_margin_m: float = DEFAULT_SAFETY_MARGIN_M,
        tool_envelopes: list[dict] | None = None,
    ):
        if not isinstance(urdf_xml, str) or not urdf_xml.strip():
            raise KinematicsError("URDF 内容为空")
        if len(urdf_xml.encode("utf-8")) > MAX_URDF_BYTES:
            raise KinematicsError(f"URDF 超过大小限制（{MAX_URDF_BYTES} bytes）")
        upper_xml = urdf_xml.upper()
        if "<!DOCTYPE" in upper_xml or "<!ENTITY" in upper_xml:
            raise KinematicsError("拒绝包含 DOCTYPE/ENTITY 声明的 URDF")
        try:
            root = ET.fromstring(urdf_xml)
        except ET.ParseError as exc:
            raise KinematicsError(f"URDF XML 解析失败：{exc}") from exc

        self._margin = float(safety_margin_m)
        children_by_parent: dict[str, list[_TreeJoint]] = {}
        parent_of: dict[str, str] = {}
        all_links: set[str] = set()
        link_elements: dict[str, ET.Element] = {}

        for el in root.findall("link"):
            name = el.get("name") or ""
            if name:
                all_links.add(name)
                link_elements[name] = el

        for el in root.findall("joint"):
            name = el.get("name") or ""
            jtype = (el.get("type") or "").strip().lower()
            p_el = el.find("parent")
            c_el = el.find("child")
            if not name or p_el is None or c_el is None:
                continue
            parent = p_el.get("link") or ""
            child = c_el.get("link") or ""
            if not parent or not child:
                continue
            all_links.add(parent)
            all_links.add(child)

            origin_el = el.find("origin")
            xyz = np.array(
                _parse_floats(origin_el.get("xyz") if origin_el is not None else None, (0.0, 0.0, 0.0)),
                dtype=np.float64,
            )
            rpy = _parse_floats(origin_el.get("rpy") if origin_el is not None else None, (0.0, 0.0, 0.0))
            axis_el = el.find("axis")
            axis_raw = _parse_floats(axis_el.get("xyz") if axis_el is not None else None, (1.0, 0.0, 0.0))
            norm = math.sqrt(axis_raw[0] ** 2 + axis_raw[1] ** 2 + axis_raw[2] ** 2)
            axis = np.array(
                (axis_raw[0] / norm, axis_raw[1] / norm, axis_raw[2] / norm) if norm > 1e-9 else (0.0, 0.0, 1.0),
                dtype=np.float64,
            )

            tj = _TreeJoint(
                name=name,
                joint_type=jtype,
                parent=parent,
                child=child,
                origin_p=xyz,
                origin_R=_rpy_to_matrix(rpy),
                axis=axis,
            )
            children_by_parent.setdefault(parent, []).append(tj)
            parent_of[child] = parent

        # 确定根节点并做 BFS 得到拓扑遍历序
        roots = [lk for lk in sorted(all_links) if lk not in parent_of]
        self._roots = tuple(roots)
        ordered_joints: list[_TreeJoint] = []
        queue = list(roots)
        visited = set(roots)
        while queue:
            cur = queue.pop(0)
            for j in children_by_parent.get(cur, []):
                ordered_joints.append(j)
                if j.child not in visited:
                    visited.add(j.child)
                    queue.append(j.child)
        self._joints = tuple(ordered_joints)

        # 构建每个 link 的胶囊体：优先使用 <collision> 基本几何体，否则用父→子连杆骨架线段
        capsules: list[_CapsuleSpec] = []
        links_with_col: set[str] = set()
        for lk, el in link_elements.items():
            prims = _collision_primitives(el, lk)
            if prims:
                capsules.extend(prims)
                links_with_col.add(lk)

        for j in self._joints:
            seg_len = float(np.linalg.norm(j.origin_p))
            if seg_len < 0.025:
                continue
            # 跳过纯轮子连杆，减少无意义对数
            if "wheel" in j.child.lower():
                continue
            # 仅当父子均为躯干/头部/腿部连杆时才赋予躯干大半径；
            # 躯干到肩部（如 waist_yaw_link->zarm_l1_link）或相机支架等过渡段采用较小半径，避免吞掉肩侧工作空间。
            r = min(
                _default_radius_for_link(j.parent, arm_link_radius_m, body_link_radius_m),
                _default_radius_for_link(j.child, arm_link_radius_m, body_link_radius_m),
            )
            capsules.append(_CapsuleSpec(
                label=f"{j.parent}->{j.child}",
                link=j.parent,
                local_a=np.zeros(3, dtype=np.float64),
                local_b=j.origin_p.copy(),
                radius=r,
                child_link=j.child,
            ))

        # 可选外挂末端执行器包络胶囊体（夹爪/灵巧手往往不在机械臂 URDF 中）。
        # 挂在指定 tip_link 上，从法兰沿 tcp_xyz 延伸到指尖/掌心外廓，使自碰撞检测覆盖手部。
        for idx, env in enumerate(tool_envelopes or ()):
            if not isinstance(env, dict):
                continue
            link_name = str(env.get("link") or env.get("tip_link") or "").strip()
            if not link_name or link_name not in all_links:
                continue
            raw_end = env.get("local_b") or env.get("tcp_offset") or env.get("tcp_xyz")
            if not isinstance(raw_end, (list, tuple)) or len(raw_end) < 3:
                continue
            try:
                end_vec = np.array([float(raw_end[0]), float(raw_end[1]), float(raw_end[2])], dtype=np.float64)
                radius = float(env.get("radius_m", env.get("envelope_radius_m", arm_link_radius_m)))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(end_vec).all() or not math.isfinite(radius) or radius <= 0.0:
                continue
            start_raw = env.get("local_a")
            if isinstance(start_raw, (list, tuple)) and len(start_raw) >= 3:
                try:
                    start_vec = np.array([float(start_raw[0]), float(start_raw[1]), float(start_raw[2])], dtype=np.float64)
                except (TypeError, ValueError):
                    start_vec = np.zeros(3, dtype=np.float64)
            else:
                start_vec = np.zeros(3, dtype=np.float64)
            if not np.isfinite(start_vec).all():
                continue
            label = str(env.get("label") or f"{link_name}:tool{idx}")
            capsules.append(_CapsuleSpec(
                label=label,
                link=link_name,
                local_a=start_vec,
                local_b=end_vec,
                radius=max(0.01, radius),
            ))

        self._capsules = tuple(capsules)

        # 预计算无向图上 link 之间距离 <= 2 的相邻对（免检）
        adj: dict[str, set[str]] = {}
        for j in self._joints:
            adj.setdefault(j.parent, set()).add(j.child)
            adj.setdefault(j.child, set()).add(j.parent)

        def _within_hops(start: str, max_hops: int = 2) -> set[str]:
            seen = {start}
            frontier = {start}
            for _ in range(max_hops):
                nxt = set()
                for u in frontier:
                    for v in adj.get(u, ()):
                        if v not in seen:
                            seen.add(v)
                            nxt.add(v)
                frontier = nxt
            return seen

        nearby = {lk: _within_hops(lk, 2) for lk in all_links}

        # 生成候选检测对，并在全零参考构型下过滤掉静态天然相邻/接触对
        raw_pairs: list[tuple[int, int]] = []
        n = len(self._capsules)
        for i in range(n):
            ci = self._capsules[i]
            ci_near = nearby.get(ci.link, set()) | (nearby.get(ci.child_link, set()) if ci.child_link else set())
            for j in range(i + 1, n):
                cj = self._capsules[j]
                if cj.link in ci_near or (cj.child_link and cj.child_link in ci_near):
                    continue
                raw_pairs.append((i, j))

        zero_poses = self._tree_fk({})
        active_pairs: list[tuple[int, int]] = []
        for i, j in raw_pairs:
            ci, cj = self._capsules[i], self._capsules[j]
            if ci.link not in zero_poses or cj.link not in zero_poses:
                continue
            Ri, pi = zero_poses[ci.link]
            Rj, pj = zero_poses[cj.link]
            dist = segment_distance(
                pi + Ri @ ci.local_a, pi + Ri @ ci.local_b,
                pj + Rj @ cj.local_a, pj + Rj @ cj.local_b,
            )
            # 零位已穿透或低于安全余量的静态相邻结构自动豁免，避免静止构型自误报
            if dist > ci.radius + cj.radius + self._margin + 1e-4:
                active_pairs.append((i, j))

        self._pairs = tuple(active_pairs)
        self._pair_cache: dict[frozenset[str] | None, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[tuple[int, int], ...]]] = {}

    def _pair_arrays(
        self, active_links: set[str] | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[tuple[int, int], ...]]:
        key = frozenset(active_links) if active_links else None
        cached = self._pair_cache.get(key)
        if cached is not None:
            return cached
        if key is None:
            pairs = self._pairs
        else:
            pairs = tuple(
                (i, j)
                for i, j in self._pairs
                if self._capsules[i].link in key or self._capsules[j].link in key
            )
        idx_i = np.array([i for i, _ in pairs], dtype=np.intp)
        idx_j = np.array([j for _, j in pairs], dtype=np.intp)
        thresh = np.array(
            [self._capsules[i].radius + self._capsules[j].radius + self._margin for i, j in pairs],
            dtype=np.float64,
        )
        res = (idx_i, idx_j, thresh, pairs)
        self._pair_cache[key] = res
        return res

    def _tree_fk(self, joint_map: dict[str, float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
            r: (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
            for r in self._roots
        }
        for j in self._joints:
            parent_pose = poses.get(j.parent)
            if parent_pose is None:
                continue
            Rp, pp = parent_pose
            p = pp + Rp @ j.origin_p
            R = Rp @ j.origin_R
            if j.joint_type in ("revolute", "continuous"):
                val = float(joint_map.get(j.name, 0.0))
                if val != 0.0:
                    R = R @ _axis_angle_to_matrix(j.axis, val)
            elif j.joint_type == "prismatic":
                val = float(joint_map.get(j.name, 0.0))
                if val != 0.0:
                    p = p + R @ (j.axis * val)
            poses[j.child] = (R, p)
        return poses

    def body_landmarks(
        self,
        joint_map: dict[str, float],
        *,
        base_link: str = "",
        arm_chains: dict[str, tuple[str, ...]] | None = None,
    ) -> dict[str, list[float]]:
        """计算整机主要身体部位在 base_link 系下的实时 3D 坐标（米，跨机型通用）。

        仅输出当前 URDF 中实际存在的部位，体积精简（~10 项），用于帮助 Agent 理解
        头、肩、肘、末端与底座的相对空间比例。
        """
        poses = self._tree_fk(joint_map)
        if not poses:
            return {}

        if base_link and base_link in poses:
            Rb, pb = poses[base_link]
            Rb_t = Rb.T
            pts = {lk: Rb_t @ (p - pb) for lk, (_, p) in poses.items()}
        else:
            pts = {lk: p for lk, (_, p) in poses.items()}

        def _fmt(v: np.ndarray) -> list[float]:
            return [round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)]

        landmarks: dict[str, list[float]] = {}
        if base_link and base_link in pts:
            landmarks[base_link] = _fmt(pts[base_link])

        # 头部（优先主 head 连杆，否则取含 head 的最高连杆）
        head_links = [
            lk for lk in pts
            if "head" in lk.lower() and not any(k in lk.lower() for k in ("optical", "depth", "color", "rgb", "ir"))
        ]
        if head_links:
            best_head = max(head_links, key=lambda lk: float(pts[lk][2]))
            landmarks["head"] = _fmt(pts[best_head])

        # 胸/躯干（若与 base_link 不同且距离 > 5cm）
        torso_links = [
            lk for lk in pts
            if lk != base_link and any(k in lk.lower() for k in ("chest", "torso"))
        ]
        if torso_links:
            best_torso = max(torso_links, key=lambda lk: float(pts[lk][2]))
            if float(np.linalg.norm(pts[best_torso])) > 0.05:
                landmarks["torso"] = _fmt(pts[best_torso])

        # 最低结构（底盘/脚底，若低于 base_link 超过 15cm 则输出，让 Agent 明确 z=0 不是地面）
        lowest_lk = min(pts, key=lambda lk: float(pts[lk][2]))
        if float(pts[lowest_lk][2]) < -0.15:
            landmarks["base_bottom"] = _fmt(pts[lowest_lk])

        # 按活跃机械臂链动态提取肩、肘、末端实时 3D 坐标
        joint_child = {j.name: j.child for j in self._joints}
        for arm_name, info in (arm_chains or {}).items():
            if not info:
                continue
            jnames = info[:-1]
            tip_lk = info[-1]
            prefix = f"{arm_name}_" if arm_name and arm_name != "default" else ""
            if jnames:
                sh_lk = joint_child.get(jnames[0], "")
                if sh_lk in pts:
                    landmarks[f"{prefix}shoulder"] = _fmt(pts[sh_lk])
                if len(jnames) >= 4:
                    el_lk = joint_child.get(jnames[len(jnames) // 2], "")
                    if el_lk in pts:
                        landmarks[f"{prefix}elbow"] = _fmt(pts[el_lk])
            if tip_lk in pts:
                landmarks[f"{prefix}eef"] = _fmt(pts[tip_lk])

        return landmarks

    def check(
        self,
        joint_map: dict[str, float],
        *,
        active_links: set[str] | None = None,
    ) -> CollisionCheckResult:
        """检查给定全机关节角字典是否存在自碰撞。

        传入 `active_links` 时仅检查至少一端属于运动链的胶囊体对（跳过静止腿/躯干互检），
        并使用 NumPy 向量化批量求线段距，在 Jetson ARM64 上可将单次耗时从 ~25 ms 压至 <1 ms。
        """
        if not self._pairs:
            return CollisionCheckResult(colliding=False, min_clearance_m=math.inf)

        idx_i, idx_j, thresh, pairs = self._pair_arrays(active_links)
        if len(pairs) == 0:
            return CollisionCheckResult(colliding=False, min_clearance_m=math.inf)

        poses = self._tree_fk(joint_map)
        n_cap = len(self._capsules)
        seg_a = np.empty((n_cap, 3), dtype=np.float64)
        seg_b = np.empty((n_cap, 3), dtype=np.float64)
        valid = np.zeros(n_cap, dtype=bool)
        for k, c in enumerate(self._capsules):
            pose = poses.get(c.link)
            if pose is not None:
                R, p = pose
                seg_a[k] = p + R @ c.local_a
                seg_b[k] = p + R @ c.local_b
                valid[k] = True

        mask = valid[idx_i] & valid[idx_j]
        if not np.any(mask):
            return CollisionCheckResult(colliding=False, min_clearance_m=math.inf)
        if not np.all(mask):
            vi = idx_i[mask]
            vj = idx_j[mask]
            vt = thresh[mask]
            vpairs = [pairs[k] for k in np.flatnonzero(mask)]
        else:
            vi, vj, vt, vpairs = idx_i, idx_j, thresh, pairs

        dists = _segment_distances_batch(seg_a[vi], seg_b[vi], seg_a[vj], seg_b[vj])
        clearances = dists - vt
        best_pos = int(np.argmin(clearances))
        min_clearance = float(clearances[best_pos])
        ci_idx, cj_idx = vpairs[best_pos]
        worst_pair = (self._capsules[ci_idx].label, self._capsules[cj_idx].label)

        if min_clearance < 0.0 and worst_pair is not None:
            return CollisionCheckResult(
                colliding=True,
                min_clearance_m=min_clearance,
                pair=worst_pair,
                reason=(
                    f"检测到自碰撞风险：{worst_pair[0]} 与 {worst_pair[1]} "
                    f"安全余量 {min_clearance * 1000:.1f} mm"
                ),
            )
        return CollisionCheckResult(
            colliding=False,
            min_clearance_m=min_clearance,
            pair=worst_pair,
        )

    def arm_links_for_joints(
        self,
        joint_names: tuple[str, ...] | list[str],
        tip_link: str = "",
    ) -> set[str]:
        """返回给定机械臂关节链覆盖的所有运动连杆及末端工具包络 link 集合。"""
        jset = set(joint_names)
        links: set[str] = set()
        for j in self._joints:
            if j.name in jset:
                links.add(j.child)
        if tip_link:
            links.add(tip_link)
        # Include any fixed/child links hanging off the arm (e.g. hand/tool capsules)
        changed = True
        while changed:
            changed = False
            for j in self._joints:
                if j.parent in links and j.child not in links:
                    links.add(j.child)
                    changed = True
        return links

    def check_environment(
        self,
        joint_map: dict[str, float],
        *,
        base_link: str = "",
        active_links: set[str] | None = None,
        table: dict | None = None,
        obstacles: list[dict] | None = None,
        margin_m: float | None = None,
        recovery_from_joint_map: dict[str, float] | None = None,
    ) -> CollisionCheckResult:
        """检查运动机械臂全链胶囊体（上臂/肘/前臂/手腕/末端包络）与外部环境（桌面禁区 + 障碍球）的碰撞。

        耗时 ~0.1–0.2 ms，可直接在 30 Hz 流式 IK 门禁中运行。
        若 `recovery_from_joint_map` 已处于碰撞边缘，允许严格远离碰撞（clearance 严格增大）的脱困步。
        """
        if not table and not obstacles:
            return CollisionCheckResult(colliding=False, min_clearance_m=math.inf)

        eff_margin = self._margin if margin_m is None else float(margin_m)

        def _eval_clearance(jmap: dict[str, float]) -> tuple[float, tuple[str, str] | None, str]:
            poses = self._tree_fk(jmap)
            if not poses:
                return math.inf, None, ""
            if base_link and base_link in poses:
                Rb, pb = poses[base_link]
                Rb_t = Rb.T
            else:
                Rb_t = None
                pb = None

            min_c = math.inf
            worst_pair: tuple[str, str] | None = None
            worst_reason = ""

            tbl_z = None
            tbl_front_x = None
            tbl_min_y = None
            tbl_max_y = None
            if isinstance(table, dict) and table.get("z_m") is not None:
                try:
                    tbl_z = float(table["z_m"])
                    tbl_front_x = float(table.get("front_x_m", -10.0))
                    tbl_min_y = float(table["min_y_m"]) if table.get("min_y_m") is not None else None
                    tbl_max_y = float(table["max_y_m"]) if table.get("max_y_m") is not None else None
                except (TypeError, ValueError):
                    tbl_z = None

            parsed_obs: list[tuple[np.ndarray, float, str]] = []
            for obs in obstacles or ():
                if not isinstance(obs, dict):
                    continue
                c_raw = obs.get("center")
                r_raw = obs.get("radius_m")
                if not isinstance(c_raw, (list, tuple)) or len(c_raw) < 3 or r_raw is None:
                    continue
                try:
                    oc = np.array([float(c_raw[0]), float(c_raw[1]), float(c_raw[2])], dtype=np.float64)
                    rad = float(r_raw)
                except (TypeError, ValueError):
                    continue
                if not (np.all(np.isfinite(oc)) and math.isfinite(rad) and rad > 0):
                    continue
                parsed_obs.append((oc, rad, str(obs.get("label") or "obstacle")))

            for cap in self._capsules:
                if active_links is not None and cap.link not in active_links:
                    continue
                pose = poses.get(cap.link)
                if pose is None:
                    continue
                R, p = pose
                a = p + R @ cap.local_a
                b = p + R @ cap.local_b
                if Rb_t is not None and pb is not None:
                    a = Rb_t @ (a - pb)
                    b = Rb_t @ (b - pb)

                # 1. Check against tabletop + under-table exclusion prism (forward of front_x)
                if tbl_z is not None and tbl_front_x is not None:
                    x_gate = tbl_front_x - 0.03
                    for s in (0.0, 0.25, 0.5, 0.75, 1.0):
                        pt = a + s * (b - a)
                        if float(pt[0]) + cap.radius < x_gate:
                            continue
                        if tbl_min_y is not None and float(pt[1]) + cap.radius < tbl_min_y - 0.08:
                            continue
                        if tbl_max_y is not None and float(pt[1]) - cap.radius > tbl_max_y + 0.08:
                            continue
                        clr = (float(pt[2]) - cap.radius) - (tbl_z + eff_margin)
                        if clr < min_c:
                            min_c = clr
                            worst_pair = (cap.label, "table")
                            worst_reason = (
                                f"检测到手臂连杆 {cap.label} 侵入桌面禁区"
                                f"（余量 {clr * 1000:.1f} mm, table_z={tbl_z:.3f} m）"
                            )

                # 2. Check against environment obstacle spheres (exact point-to-segment distance)
                if parsed_obs:
                    ab = b - a
                    ab_sq = float(np.dot(ab, ab))
                    for oc, orad, olabel in parsed_obs:
                        if ab_sq <= 1e-12:
                            dist = float(np.linalg.norm(oc - a))
                        else:
                            t = max(0.0, min(1.0, float(np.dot(oc - a, ab)) / ab_sq))
                            dist = float(np.linalg.norm(oc - (a + t * ab)))
                        clr = dist - (cap.radius + orad + eff_margin)
                        if clr < min_c:
                            min_c = clr
                            worst_pair = (cap.label, olabel)
                            worst_reason = (
                                f"检测到手臂连杆 {cap.label} 与环境障碍物 {olabel!r} 碰撞风险"
                                f"（余量 {clr * 1000:.1f} mm）"
                            )

            return min_c, worst_pair, worst_reason

        min_clearance, worst_pair, worst_reason = _eval_clearance(joint_map)
        if min_clearance < 0.0 and worst_pair is not None:
            if recovery_from_joint_map is not None:
                prev_c, _, _ = _eval_clearance(recovery_from_joint_map)
                if prev_c < 0.0 and min_clearance > prev_c + 1e-4:
                    return CollisionCheckResult(
                        colliding=False,
                        min_clearance_m=min_clearance,
                        pair=worst_pair,
                    )
            return CollisionCheckResult(
                colliding=True,
                min_clearance_m=min_clearance,
                pair=worst_pair,
                reason=worst_reason,
            )
        return CollisionCheckResult(
            colliding=False,
            min_clearance_m=min_clearance,
            pair=worst_pair,
        )
