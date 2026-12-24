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

# 当 URDF 连杆未声明 `<collision>` 基本几何体（cylinder/sphere/box）时的保守估计（estimated）兜底包络半径：
# - 常见 6/7-DoF 人形/协作臂连杆外径约 70~90 mm，取半径 0.040 m；
# - 人形机器人躯干/头部/大腿等效包络半宽约 90~110 mm，取半径 0.095 m；
# - 额外 0.010 m 安全余量覆盖线缆/外壳公差与低频离散采样弦高误差。
# 声明了 `<collision>` 几何体的连杆会优先使用 URDF 自身尺寸；也可通过 config.yaml / config 动作覆盖这三个参数。
DEFAULT_ARM_LINK_RADIUS_M = 0.040
DEFAULT_BODY_LINK_RADIUS_M = 0.095
DEFAULT_FINGER_LINK_RADIUS_M = 0.012
DEFAULT_SAFETY_MARGIN_M = 0.010
# 仅在 URDF 连杆缺失 `<collision>` 时的启发式人形躯干关键字匹配（非人形 URDF 建议在 URDF 中声明 `<collision>` 或通过 config 调整半径）。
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
    lower: float = -math.pi
    upper: float = math.pi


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

            limit_el = el.find("limit")
            lo_val, hi_val = -math.pi, math.pi
            if limit_el is not None:
                try:
                    if limit_el.get("lower") is not None:
                        lo_val = float(limit_el.get("lower"))
                    if limit_el.get("upper") is not None:
                        hi_val = float(limit_el.get("upper"))
                except (TypeError, ValueError):
                    lo_val, hi_val = -math.pi, math.pi
                if not math.isfinite(lo_val) or not math.isfinite(hi_val) or lo_val > hi_val:
                    lo_val, hi_val = -math.pi, math.pi

            tj = _TreeJoint(
                name=name,
                joint_type=jtype,
                parent=parent,
                child=child,
                origin_p=xyz,
                origin_R=_rpy_to_matrix(rpy),
                axis=axis,
                lower=lo_val,
                upper=hi_val,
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
        self._children_links: dict[str, tuple[str, ...]] = {
            parent: tuple(j.child for j in jlist)
            for parent, jlist in children_by_parent.items()
        }
        self._joint_child: dict[str, str] = {j.name: j.child for j in ordered_joints}
        self._active_pairs_cache: dict[frozenset[str], tuple[tuple[int, int], ...]] = {}

        # 构建每个 link 的胶囊体：优先使用 <collision> 基本几何体，否则用父→子连杆骨架线段
        capsules: list[_CapsuleSpec] = []
        links_with_col: set[str] = set()
        for lk, el in link_elements.items():
            prims = _collision_primitives(el, lk)
            if prims:
                capsules.extend(prims)
                links_with_col.add(lk)

        for j in self._joints:
            # 父连杆已声明 URDF <collision> 基本几何体时直接使用其真实几何，不再叠加兜底骨架胶囊
            if j.parent in links_with_col:
                continue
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

        # 1. 合并 fixed 刚性连接为同一刚体等价类（fixed 关节物理焊死，计 0 运动学跳），
        #    再预计算无向运动学图上距离 <= 2 跳的相邻对（Adjacent 免检）
        rigid_parent: dict[str, str] = {lk: lk for lk in all_links}

        def _find_rigid(lk: str) -> str:
            while rigid_parent[lk] != lk:
                rigid_parent[lk] = rigid_parent[rigid_parent[lk]]
                lk = rigid_parent[lk]
            return lk

        for j in self._joints:
            if j.joint_type == "fixed":
                ra, rb = _find_rigid(j.parent), _find_rigid(j.child)
                if ra != rb:
                    rigid_parent[rb] = ra

        adj: dict[str, set[str]] = {}
        for j in self._joints:
            ra, rb = _find_rigid(j.parent), _find_rigid(j.child)
            if ra != rb:
                adj.setdefault(ra, set()).add(rb)
                adj.setdefault(rb, set()).add(ra)

        def _within_hops(start_rb: str, max_hops: int = 2) -> set[str]:
            seen = {start_rb}
            frontier = {start_rb}
            for _ in range(max_hops):
                nxt = set()
                for u in frontier:
                    for v in adj.get(u, ()):
                        if v not in seen:
                            seen.add(v)
                            nxt.add(v)
                frontier = nxt
            return seen

        nearby_rb = {rb: _within_hops(rb, 2) for rb in {_find_rigid(lk) for lk in all_links}}

        # 2. MoveIt SRDF `reason="Always"` 标准过滤：
        #    在关节限位内用固定种子采样 24 组随机合法构型 + 零位（共 25 组，一次性耗时 ~2 ms）：
        #    - 仅当一对连杆在所有采样构型下都处于重叠（物理上不可分离，如球形腕 r4:col0 与 r7:col0）才豁免；
        #    - 只要存在任意能分离的构型（如手臂 vs 躯干/腿/头、左臂 vs 右臂、可伸直肘部的上臂 vs 手腕），绝不豁免！
        rng = np.random.default_rng(0)
        movable = [j for j in self._joints if j.joint_type in ("revolute", "continuous", "prismatic")]
        sample_maps: list[dict[str, float]] = [{}]
        for _ in range(24):
            sample_maps.append({
                j.name: float(rng.uniform(j.lower, j.upper))
                for j in movable
            })
        sample_poses = [self._tree_fk(jmap) for jmap in sample_maps]
        reachable_links = set(sample_poses[0].keys())

        candidate_pairs: list[tuple[int, int]] = []
        n = len(self._capsules)
        for i in range(n):
            ci = self._capsules[i]
            if ci.link not in reachable_links:
                continue
            ci_rbs = {_find_rigid(ci.link)}
            if ci.child_link and ci.child_link in rigid_parent:
                ci_rbs.add(_find_rigid(ci.child_link))
            ci_near = set()
            for rb in ci_rbs:
                ci_near |= nearby_rb.get(rb, set())
            for j in range(i + 1, n):
                cj = self._capsules[j]
                if cj.link not in reachable_links:
                    continue
                cj_rb = _find_rigid(cj.link)
                cj_child_rb = _find_rigid(cj.child_link) if (cj.child_link and cj.child_link in rigid_parent) else ""
                if cj_rb in ci_near or (cj_child_rb and cj_child_rb in ci_near):
                    continue
                candidate_pairs.append((i, j))

        active_pairs: list[tuple[int, int]] = []
        for i, j in candidate_pairs:
            ci, cj = self._capsules[i], self._capsules[j]
            threshold = ci.radius + cj.radius + self._margin
            ever_clear = False
            for poses in sample_poses:
                Ri, pi = poses[ci.link]
                Rj, pj = poses[cj.link]
                dist = segment_distance(
                    pi + Ri @ ci.local_a, pi + Ri @ ci.local_b,
                    pj + Rj @ cj.local_a, pj + Rj @ cj.local_b,
                )
                if dist > threshold:
                    ever_clear = True
                    break
            if ever_clear:
                active_pairs.append((i, j))

        self._pairs = tuple(active_pairs)
        self._pair_arrays_cache: dict[tuple[tuple[int, int], ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _pair_arrays(
        self, pairs: tuple[tuple[int, int], ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = self._pair_arrays_cache.get(pairs)
        if cached is not None:
            return cached
        idx_i = np.array([i for i, _ in pairs], dtype=np.intp)
        idx_j = np.array([j for _, j in pairs], dtype=np.intp)
        thresh = np.array(
            [self._capsules[i].radius + self._capsules[j].radius + self._margin for i, j in pairs],
            dtype=np.float64,
        )
        res = (idx_i, idx_j, thresh)
        self._pair_arrays_cache[pairs] = res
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

    def _pairs_for_active_joints(
        self,
        active_joints: tuple[str, ...] | list[str] | set[str] | frozenset[str] | None,
    ) -> tuple[tuple[int, int], ...]:
        """筛选相对距离会随 active_joints 变化的碰撞对。

        两个连杆只有在连接它们的树路径上包含至少一个 active_joints 关节时，其相对位姿
        才会被当前规划改变（即二者在 active_joints 下的祖先活跃关节集合不同）：
        - 既跳过静止肢体互检（如双腿/躯干与头）；
        - 也跳过同挂在活跃末关节下游、随腕部整体刚体运动的同手手指间互检（避免灵巧手
          URDF 中相邻手指因未受臂 IK 控制而永久锁死全臂）。
        """
        if not active_joints:
            return self._pairs
        key = frozenset(active_joints)
        cached = self._active_pairs_cache.get(key)
        if cached is not None:
            return cached
        # Compute each link's active-ancestor signature in topological order (`self._joints` is BFS).
        link_comp: dict[str, frozenset[str]] = {r: frozenset() for r in self._roots}
        for j in self._joints:
            parent_sig = link_comp.get(j.parent, frozenset())
            link_comp[j.child] = (parent_sig | {j.name}) if j.name in key else parent_sig
        if not any(link_comp.values()):
            filtered = self._pairs
        else:
            filtered = tuple(
                (i, j)
                for i, j in self._pairs
                if link_comp.get(self._capsules[i].link, frozenset())
                != link_comp.get(self._capsules[j].link, frozenset())
            )
        self._active_pairs_cache[key] = filtered
        return filtered

    def check(
        self,
        joint_map: dict[str, float],
        *,
        active_joints: tuple[str, ...] | list[str] | set[str] | frozenset[str] | None = None,
        active_links: set[str] | frozenset[str] | None = None,
    ) -> CollisionCheckResult:
        """检查给定全机关节角字典是否存在自碰撞；支持按 active_joints 或 active_links 过滤，
        并使用 NumPy 向量化批量求线段距（Jetson ARM64 单次 < 1 ms）。"""
        if active_joints:
            pairs = self._pairs_for_active_joints(active_joints)
        elif active_links:
            lkey = frozenset(active_links)
            pairs = tuple(
                (i, j) for i, j in self._pairs
                if (
                    self._capsules[i].link in lkey
                    or (self._capsules[i].child_link and self._capsules[i].child_link in lkey)
                    or self._capsules[j].link in lkey
                    or (self._capsules[j].child_link and self._capsules[j].child_link in lkey)
                )
            )
        else:
            pairs = self._pairs
        if not pairs:
            return CollisionCheckResult(colliding=False, min_clearance_m=math.inf)

        idx_i, idx_j, thresh = self._pair_arrays(pairs)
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
        if not np.all(np.isfinite(clearances)):
            return CollisionCheckResult(
                colliding=True,
                min_clearance_m=-math.inf,
                reason="自碰撞检测遇到非有限关节角/坐标（NaN/Inf），fail-closed 拦截",
            )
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
        """检查运动机械臂全链胶囊体（上臂/肘/前臂/手腕/末端包络）与外部环境（桌面禁区 + 障碍球）的碰撞。"""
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
                    raw_front_x = table.get("front_x_m")
                    if raw_front_x is None:
                        raw_front_x = table.get("x_min_m")
                    if raw_front_x is None:
                        if not getattr(self, "_warned_table_front_x", False):
                            log.warning(
                                "scene.table missing 'front_x_m' (and alias 'x_min_m'); "
                                "treating entire XY plane below z_m=%.3f as tabletop",
                                tbl_z,
                            )
                            self._warned_table_front_x = True
                        tbl_front_x = -10.0
                    else:
                        tbl_front_x = float(raw_front_x)
                    raw_min_y = table.get("min_y_m") if table.get("min_y_m") is not None else table.get("y_min_m")
                    raw_max_y = table.get("max_y_m") if table.get("max_y_m") is not None else table.get("y_max_m")
                    tbl_min_y = float(raw_min_y) if raw_min_y is not None else None
                    tbl_max_y = float(raw_max_y) if raw_max_y is not None else None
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

        if any(not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))) for v in joint_map.values()):
            return CollisionCheckResult(
                colliding=True,
                min_clearance_m=-math.inf,
                reason="环境碰撞检测遇到非有限关节角（NaN/Inf），fail-closed 拦截",
            )
        min_clearance, worst_pair, worst_reason = _eval_clearance(joint_map)
        if math.isnan(min_clearance):
            return CollisionCheckResult(
                colliding=True,
                min_clearance_m=-math.inf,
                reason="环境碰撞检测返回 NaN，fail-closed 拦截",
            )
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

    def repulsion_gradient(
        self,
        joint_map: dict[str, float],
        active_joint_names: tuple[str, ...] | list[str],
        *,
        influence_distance_m: float = 0.04,
        eps: float = 1e-3,
    ) -> tuple[float, np.ndarray]:
        """当最接近连杆对的余量小于 influence_distance_m 时，计算提升安全余量的关节梯度。

        仅在逼近躯干/头部/对侧臂（余量 < 4 cm）时触发，只对最接近的少数连杆对做局部中心差分，
        用于 IK 零空间避碰阻尼，使肘部/前臂平滑绕开身体而不破坏末端精度。
        """
        dof = len(active_joint_names)
        grad = np.zeros(dof, dtype=np.float64)
        pairs = self._pairs_for_active_joints(active_joint_names)
        if not pairs or dof == 0:
            return math.inf, grad

        poses = self._tree_fk(joint_map)
        world_segs: list[tuple[np.ndarray, np.ndarray] | None] = []
        for c in self._capsules:
            pose = poses.get(c.link)
            world_segs.append(None if pose is None else (pose[1] + pose[0] @ c.local_a, pose[1] + pose[0] @ c.local_b))

        near_pairs: list[tuple[float, int, int]] = []
        min_clear = math.inf
        for i, j in pairs:
            si, sj = world_segs[i], world_segs[j]
            if si is None or sj is None:
                continue
            ci, cj = self._capsules[i], self._capsules[j]
            clear = segment_distance(si[0], si[1], sj[0], sj[1]) - (ci.radius + cj.radius + self._margin)
            if clear < min_clear:
                min_clear = clear
            if clear < influence_distance_m:
                near_pairs.append((clear, i, j))

        if not near_pairs:
            return min_clear, grad

        # 仅取最危险的前 3 对连杆，保持每步求解 < 0.1 ms
        near_pairs.sort(key=lambda item: item[0])
        top_pairs = [(i, j) for _, i, j in near_pairs[:3]]

        def _eval_subset(jmap: dict[str, float]) -> float:
            ps = self._tree_fk(jmap)
            best = math.inf
            for i, j in top_pairs:
                ci, cj = self._capsules[i], self._capsules[j]
                pi, pj = ps.get(ci.link), ps.get(cj.link)
                if pi is None or pj is None:
                    continue
                d = segment_distance(
                    pi[1] + pi[0] @ ci.local_a, pi[1] + pi[0] @ ci.local_b,
                    pj[1] + pj[0] @ cj.local_a, pj[1] + pj[0] @ cj.local_b,
                )
                c_val = d - (ci.radius + cj.radius + self._margin)
                if c_val < best:
                    best = c_val
            return best

        work = dict(joint_map)
        for idx, jname in enumerate(active_joint_names):
            base_v = float(work.get(jname, 0.0))
            work[jname] = base_v + eps
            c_plus = _eval_subset(work)
            work[jname] = base_v - eps
            c_minus = _eval_subset(work)
            work[jname] = base_v
            if math.isfinite(c_plus) and math.isfinite(c_minus):
                grad[idx] = (c_plus - c_minus) / (2.0 * eps)

        return min_clear, grad
