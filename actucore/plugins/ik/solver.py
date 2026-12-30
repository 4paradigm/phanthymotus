"""通用串联机械臂运动学与逆解（纯 NumPy + 标准库 URDF 解析，无 ROS/Pinocchio 依赖）。

设计要点：
- 直接解析任意标准 URDF（revolute / continuous / prismatic / fixed），按
  base_link -> tip_link 构造运动学链；非活跃可动关节（如人形机器人的腰部）通过
  `extra_joints` 注入实时值，不把它们固化成 0。
- 采用自适应阻尼最小二乘 CLIK（LOCAL_WORLD_ALIGNED 几何雅可比）+ 冗余臂零空间
  正则化，远离奇异点保持精度、接近奇异点平滑防爆，对 7-DoF 等冗余臂抑制肘部漂移。
- 求解结果永远返回残差与收敛标志，由调用方决定 fail-closed 策略；四元数采用
  Motus 统一的 xyzw 约定并校验单位范数。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

# 默认收敛判据与阻尼参数
POSITION_TOLERANCE = 1e-3      # m (1 mm)
ROTATION_TOLERANCE = 1e-3      # rad (~0.057 deg)
MAX_ITERATIONS = 60
DAMPING_BASE = 1e-2            # 常规阻尼
DAMPING_SINGULAR = 5e-2        # 靠近奇异点时附加阻尼
MANIPULABILITY_THRESHOLD = 1e-2
MAX_STEP_RAD = 0.2             # 单次迭代最大关节步长
NULLSPACE_GAIN = 0.05          # 冗余臂零空间回归增益
QUAT_UNIT_TOLERANCE = 0.05     # 输入四元数单位范数容差（允许手算 2-3 位小数轻微误差并自动归一化）
MAX_URDF_BYTES = 10 * 1024 * 1024


class KinematicsError(ValueError):
    """URDF 解析、链路匹配或位姿输入校验失败。"""


@dataclass(frozen=True)
class JointSpec:
    name: str
    joint_type: str            # revolute | continuous | prismatic | fixed
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float
    upper: float


@dataclass(frozen=True)
class SolveResult:
    joints: tuple[float, ...]
    position_error_m: float
    rotation_error_rad: float
    iterations: int
    converged: bool
    manipulability: float


# ── SO(3) / SE(3) 与四元数工具（xyzw 约定） ──────────────────────────────────

def _rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    """URDF 固定轴 X-Y-Z (roll, pitch, yaw) → 3×3 旋转矩阵。"""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=np.float64)


def _axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues 公式：单位轴 axis 旋转 angle (rad)。"""
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array([
        [t * x * x + c,     t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c,     t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


def quat_to_matrix(quat_xyzw) -> np.ndarray:
    """单位四元数 [qx, qy, qz, qw] → 3×3 旋转矩阵。"""
    qx, qy, qz, qw = (float(quat_xyzw[0]), float(quat_xyzw[1]),
                      float(quat_xyzw[2]), float(quat_xyzw[3]))
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(norm) or abs(norm - 1.0) > QUAT_UNIT_TOLERANCE:
        raise KinematicsError(
            f"目标四元数不是单位四元数（范数 {norm:.6g}，允许误差 ±{QUAT_UNIT_TOLERANCE}）"
        )
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def matrix_to_quat(rot: np.ndarray) -> tuple[float, float, float, float]:
    """3×3 旋转矩阵 → 单位四元数 (qx, qy, qz, qw)，保证 qw >= 0（或首个非零正）。"""
    m = rot
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm > 0.0:
        qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    return (float(qx), float(qy), float(qz), float(qw))


def log3(rot: np.ndarray) -> np.ndarray:
    """SO(3) 对数映射：旋转矩阵 → 轴角向量 ω ∈ R^3，|ω| ∈ [0, π]。"""
    cos_theta = max(-1.0, min(1.0, 0.5 * (float(rot[0, 0] + rot[1, 1] + rot[2, 2]) - 1.0)))
    theta = math.acos(cos_theta)
    if theta < 1e-7:
        return 0.5 * np.array([
            rot[2, 1] - rot[1, 2],
            rot[0, 2] - rot[2, 0],
            rot[1, 0] - rot[0, 1],
        ], dtype=np.float64)
    if math.pi - theta < 1e-5:
        # 接近 180° 时从对称矩阵 (R + I)/2 提取旋转轴，避免 sin(theta) 接近 0 失精
        diag = np.clip(0.5 * (np.diag(rot) + 1.0), 0.0, 1.0)
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        for j in range(3):
            if j != idx and rot[idx, j] < 0.0:
                axis[j] = -axis[j]
        norm = float(np.linalg.norm(axis))
        if norm > 1e-12:
            return (theta / norm) * axis
        return np.array([theta, 0.0, 0.0], dtype=np.float64)
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array([
        rot[2, 1] - rot[1, 2],
        rot[0, 2] - rot[2, 0],
        rot[1, 0] - rot[0, 1],
    ], dtype=np.float64)


def validate_target(target) -> tuple[tuple[float, ...], bool]:
    """校验目标：支持 3 维 [x, y, z]（仅位置）或 7 维 [x, y, z, qx, qy, qz, qw]（完整位姿）。

    返回 `(normalized_tuple, position_only)`。
    """
    if not isinstance(target, (list, tuple, np.ndarray)):
        raise KinematicsError(
            f"目标位姿必须为 3 维 [x,y,z] 或 7 维 [x,y,z,qx,qy,qz,qw]，收到 {type(target).__name__}"
        )
    if len(target) == 3:
        vals = [float(v) for v in target]
        if not all(math.isfinite(v) for v in vals):
            raise KinematicsError("目标位置包含 NaN 或 Inf")
        return (vals[0], vals[1], vals[2]), True
    if len(target) == 7:
        return validate_pose(target), False
    raise KinematicsError(
        f"目标位姿必须为 3 维 [x,y,z]（仅位置）或 7 维 [x,y,z,qx,qy,qz,qw]（完整位姿），收到 {len(target)} 维"
    )


def interpolate_position(pos_a, pos_b, *, max_pos_step: float = 0.02, include_start: bool = False) -> list[tuple[float, float, float]]:
    """在 R^3 上按最大步长均匀线性细分。"""
    p0 = np.array([float(pos_a[0]), float(pos_a[1]), float(pos_a[2])], dtype=np.float64)
    p1 = np.array([float(pos_b[0]), float(pos_b[1]), float(pos_b[2])], dtype=np.float64)
    dist = float(np.linalg.norm(p1 - p0))
    steps = max(1, int(math.ceil(dist / max_pos_step))) if max_pos_step > 0 else 1
    start_i = 0 if include_start else 1
    out = []
    for i in range(start_i, steps + 1):
        alpha = i / steps
        p = (1.0 - alpha) * p0 + alpha * p1
        out.append((float(p[0]), float(p[1]), float(p[2])))
    return out
def validate_pose(pose) -> tuple[float, ...]:
    """校验标准 7 维位姿 [x, y, z, qx, qy, qz, qw]，并归一化单位四元数。"""
    if not isinstance(pose, (list, tuple, np.ndarray)) or len(pose) != 7:
        got = len(pose) if isinstance(pose, (list, tuple, np.ndarray)) else type(pose).__name__
        raise KinematicsError(f"目标位姿必须为 7 维 [x, y, z, qx, qy, qz, qw]，收到 {got}")
    vals = [float(v) for v in pose]
    if not all(math.isfinite(v) for v in vals):
        raise KinematicsError("目标位姿包含 NaN 或 Inf")
    qx, qy, qz, qw = vals[3], vals[4], vals[5], vals[6]
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if abs(norm - 1.0) > QUAT_UNIT_TOLERANCE:
        raise KinematicsError(
            f"目标四元数不是单位四元数（范数 {norm:.6g}，允许误差 ±{QUAT_UNIT_TOLERANCE}）"
        )
    return (vals[0], vals[1], vals[2], qx / norm, qy / norm, qz / norm, qw / norm)


def align_quaternion(quat: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """四元数双覆盖对齐：保证 quat · ref >= 0，避免 SLERP 绕远路翻转。"""
    return -quat if float(np.dot(quat, ref)) < 0.0 else quat


def slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """单位四元数球面线性插值（xyzw）。"""
    q1 = align_quaternion(q1, q0)
    dot = max(-1.0, min(1.0, float(np.dot(q0, q1))))
    if dot > 0.9995:
        out = (1.0 - alpha) * q0 + alpha * q1
        return out / float(np.linalg.norm(out))
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    out = s0 * q0 + s1 * q1
    return out / float(np.linalg.norm(out))


def pose_distance(pose_a, pose_b) -> tuple[float, float]:
    """返回两个 7 维位姿之间的 (位置距离 m, 姿态角度 rad)。"""
    pa = validate_pose(pose_a)
    pb = validate_pose(pose_b)
    pos_dist = math.sqrt(
        (pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2 + (pb[2] - pa[2]) ** 2
    )
    qa = np.array(pa[3:7], dtype=np.float64)
    qb = align_quaternion(np.array(pb[3:7], dtype=np.float64), qa)
    dot = max(-1.0, min(1.0, float(np.dot(qa, qb))))
    rot_dist = 2.0 * math.acos(dot)
    return pos_dist, rot_dist


def interpolate_se3(pose_a, pose_b, *,
                    max_pos_step: float = 0.02,
                    max_rot_step: float = 0.08,
                    include_start: bool = False) -> list[tuple[float, ...]]:
    """在 SE(3) 上按位置线性 + 姿态 SLERP 均匀细分。

    保证相邻两点满足 Δp <= max_pos_step 且 Δθ <= max_rot_step。
    """
    pa = validate_pose(pose_a)
    pb = validate_pose(pose_b)
    pos_dist, rot_dist = pose_distance(pa, pb)
    n_pos = math.ceil(pos_dist / max_pos_step) if max_pos_step > 0 else 1
    n_rot = math.ceil(rot_dist / max_rot_step) if max_rot_step > 0 else 1
    steps = max(1, int(n_pos), int(n_rot))

    p0 = np.array(pa[:3], dtype=np.float64)
    p1 = np.array(pb[:3], dtype=np.float64)
    q0 = np.array(pa[3:7], dtype=np.float64)
    q1 = align_quaternion(np.array(pb[3:7], dtype=np.float64), q0)

    start_i = 0 if include_start else 1
    result = []
    for i in range(start_i, steps + 1):
        alpha = i / steps
        p = (1.0 - alpha) * p0 + alpha * p1
        q = slerp(q0, q1, alpha)
        result.append((
            float(p[0]), float(p[1]), float(p[2]),
            float(q[0]), float(q[1]), float(q[2]), float(q[3]),
        ))
    return result


# ── URDF 解析 ─────────────────────────────────────────────────────────────────

def _parse_floats(text: str | None, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not text:
        return default
    parts = [float(x) for x in text.strip().split()]
    if len(parts) != 3 or not all(math.isfinite(x) for x in parts):
        raise KinematicsError(f"URDF 数值三元组无效：{text!r}")
    return (parts[0], parts[1], parts[2])


def parse_urdf_chain(urdf_xml: str, *, tip_link: str, base_link: str | None = None
                     ) -> tuple[str, list[JointSpec]]:
    """从 URDF XML 提取 base_link -> tip_link 的有序关节链。"""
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

    links = {el.get("name", "") for el in root.findall("link") if el.get("name")}
    by_child: dict[str, JointSpec] = {}
    for el in root.findall("joint"):
        name = el.get("name") or ""
        jtype = (el.get("type") or "").strip().lower()
        parent_el = el.find("parent")
        child_el = el.find("child")
        if not name or parent_el is None or child_el is None:
            continue
        parent = parent_el.get("link") or ""
        child = child_el.get("link") or ""
        if not parent or not child:
            continue
        links.add(parent)
        links.add(child)

        origin_el = el.find("origin")
        xyz = _parse_floats(origin_el.get("xyz") if origin_el is not None else None, (0.0, 0.0, 0.0))
        rpy = _parse_floats(origin_el.get("rpy") if origin_el is not None else None, (0.0, 0.0, 0.0))

        axis_el = el.find("axis")
        axis_raw = _parse_floats(axis_el.get("xyz") if axis_el is not None else None, (1.0, 0.0, 0.0))
        axis_norm = math.sqrt(axis_raw[0] ** 2 + axis_raw[1] ** 2 + axis_raw[2] ** 2)
        if jtype in ("revolute", "continuous", "prismatic"):
            if axis_norm < 1e-9:
                raise KinematicsError(f"关节 {name!r} 的 axis 为零向量")
            axis = (axis_raw[0] / axis_norm, axis_raw[1] / axis_norm, axis_raw[2] / axis_norm)
        else:
            axis = (0.0, 0.0, 1.0)

        limit_el = el.find("limit")
        if jtype == "continuous":
            lower, upper = -math.inf, math.inf
        elif limit_el is not None:
            lower = float(limit_el.get("lower", -math.pi))
            upper = float(limit_el.get("upper", math.pi))
        else:
            lower, upper = -math.pi, math.pi

        by_child[child] = JointSpec(
            name=name,
            joint_type=jtype,
            parent=parent,
            child=child,
            origin_xyz=xyz,
            origin_rpy=rpy,
            axis=axis,
            lower=lower,
            upper=upper,
        )

    if tip_link not in links:
        candidates = ", ".join(sorted(links)[:12])
        raise KinematicsError(f"URDF 中不存在末端 link {tip_link!r}（示例：{candidates}）")
    if base_link and base_link not in links:
        raise KinematicsError(f"URDF 中不存在基座 link {base_link!r}")

    chain: list[JointSpec] = []
    cur = tip_link
    visited = {cur}
    while cur != base_link and cur in by_child:
        joint = by_child[cur]
        chain.append(joint)
        cur = joint.parent
        if cur in visited:
            raise KinematicsError(f"URDF 运动学链存在环路：{cur!r}")
        visited.add(cur)

    if base_link and cur != base_link:
        raise KinematicsError(
            f"URDF 中无法从 {base_link!r} 到达 {tip_link!r}（回溯停在 {cur!r}）"
        )
    chain.reverse()
    return cur, chain


def infer_tip_link(urdf_xml: str, joint_names: list[str] | tuple[str, ...]) -> str:
    """从最后一个活跃关节的 child link 沿 fixed 关节自动推导末端 tip_link。"""
    if not joint_names:
        raise KinematicsError("无法自动推导 tip_link：缺少 joint_names")
    if not isinstance(urdf_xml, str) or not urdf_xml.strip():
        raise KinematicsError("URDF 内容为空")
    upper_xml = urdf_xml.upper()
    if "<!DOCTYPE" in upper_xml or "<!ENTITY" in upper_xml:
        raise KinematicsError("拒绝包含 DOCTYPE/ENTITY 声明的 URDF")
    try:
        root = ET.fromstring(urdf_xml)
    except ET.ParseError as exc:
        raise KinematicsError(f"URDF XML 解析失败：{exc}") from exc

    last_joint = str(joint_names[-1])
    joint_child: dict[str, str] = {}
    fixed_children: dict[str, list[str]] = {}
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
        joint_child[name] = child
        if jtype == "fixed":
            fixed_children.setdefault(parent, []).append(child)

    if last_joint not in joint_child:
        raise KinematicsError(f"URDF 中找不到末关节 {last_joint!r}，无法自动推导 tip_link")

    cur = joint_child[last_joint]
    visited = {cur}
    while True:
        children = [c for c in fixed_children.get(cur, []) if c not in visited]
        if not children:
            return cur
        # 优先选择标准末端命名（跳过 *_1 / *_2 等辅助子 frame）
        preferred = [
            c for c in children
            if any(tok in c.lower() for tok in ("end_effector", "tool0", "tcp", "ee_link", "hand_tcp"))
            and not c[-2:].startswith("_")
        ]
        if preferred:
            return preferred[0]
        if len(children) == 1:
            cur = children[0]
            visited.add(cur)
            continue
        # 多个 fixed 分支且无明显末端命名时，停在当前末关节 link
        return cur


# ── 通用 CLIK 求解器 ──────────────────────────────────────────────────────────

class IKSolver:
    """一条 base_link -> tip_link 串联运动学链的 FK / 自适应阻尼 CLIK 求解器。"""

    def __init__(
        self,
        *,
        urdf_xml: str | None = None,
        urdf_path: str | None = None,
        tip_link: str | None = None,
        base_link: str | None = None,
        joint_names: list[str] | tuple[str, ...] | None = None,
        lower_limits: list[float] | tuple[float, ...] | None = None,
        upper_limits: list[float] | tuple[float, ...] | None = None,
        damping: float = DAMPING_BASE,
        damping_singular: float = DAMPING_SINGULAR,
        manipulability_threshold: float = MANIPULABILITY_THRESHOLD,
        max_iterations: int = MAX_ITERATIONS,
        position_tolerance: float = POSITION_TOLERANCE,
        rotation_tolerance: float = ROTATION_TOLERANCE,
        max_step: float = MAX_STEP_RAD,
        nullspace_gain: float = NULLSPACE_GAIN,
    ):
        if urdf_xml is None:
            if not urdf_path:
                raise KinematicsError("必须提供 urdf_xml 或 urdf_path")
            if not os.path.isfile(urdf_path):
                raise KinematicsError(f"URDF 文件不存在：{urdf_path}")
            with open(urdf_path, "r", encoding="utf-8") as fh:
                urdf_xml = fh.read()

        resolved_tip = (tip_link or "").strip()
        if not resolved_tip:
            resolved_tip = infer_tip_link(urdf_xml, joint_names or ())

        resolved_base, chain = parse_urdf_chain(
            urdf_xml, tip_link=resolved_tip, base_link=base_link
        )
        self.base_link = resolved_base
        self.tip_link = resolved_tip
        self._chain = tuple(chain)

        # 预先缓存每个关节的固定 origin 变换矩阵与单位轴向量，热路径零重复三角计算
        self._origin_R = tuple(_rpy_to_matrix(j.origin_rpy) for j in self._chain)
        self._origin_p = tuple(np.array(j.origin_xyz, dtype=np.float64) for j in self._chain)
        self._axis_vec = tuple(np.array(j.axis, dtype=np.float64) for j in self._chain)

        movable = [j for j in self._chain if j.joint_type in ("revolute", "continuous", "prismatic")]
        movable_by_name = {j.name: j for j in movable}

        if joint_names is None:
            active_names = tuple(j.name for j in movable)
        else:
            active_names = tuple(joint_names)
            if not active_names:
                raise KinematicsError("joint_names 不能为空")
            missing = [n for n in active_names if n not in movable_by_name]
            if missing:
                raise KinematicsError(
                    f"以下关节不在 {resolved_base!r} -> {tip_link!r} 的可动链中：{missing}；"
                    f"链上可动关节为 {[j.name for j in movable]}"
                )

        self.joint_names: tuple[str, ...] = active_names
        self.joint_axes: tuple[tuple[float, float, float], ...] = tuple(
            tuple(round(float(v), 3) for v in movable_by_name[n].axis)
            for n in active_names
        )
        self._active_slot: dict[str, int] = {n: i for i, n in enumerate(active_names)}
        self.dof = len(active_names)

        # 限位取 URDF 与外部声明（如驱动 descriptor）的交集
        urdf_low = [movable_by_name[n].lower for n in active_names]
        urdf_high = [movable_by_name[n].upper for n in active_names]
        if lower_limits is not None:
            if len(lower_limits) != self.dof:
                raise KinematicsError(
                    f"lower_limits 长度 ({len(lower_limits)}) 与活跃关节数 ({self.dof}) 不一致"
                )
            low = [max(u, float(d)) for u, d in zip(urdf_low, lower_limits)]
        else:
            low = urdf_low
        if upper_limits is not None:
            if len(upper_limits) != self.dof:
                raise KinematicsError(
                    f"upper_limits 长度 ({len(upper_limits)}) 与活跃关节数 ({self.dof}) 不一致"
                )
            high = [min(u, float(d)) for u, d in zip(urdf_high, upper_limits)]
        else:
            high = urdf_high

        for name, lo, hi in zip(active_names, low, high):
            if lo > hi:
                raise KinematicsError(
                    f"关节 {name!r} 的限位交集为空（lower={lo:.4g} > upper={hi:.4g}）"
                )

        self.lower: tuple[float, ...] = tuple(low)
        self.upper: tuple[float, ...] = tuple(high)
        self._lower_arr = np.array(self.lower, dtype=np.float64)
        self._upper_arr = np.array(self.upper, dtype=np.float64)
        self._is_continuous = np.array(
            [movable_by_name[n].joint_type == "continuous" for n in active_names],
            dtype=bool,
        )
        # 内缩 1e-5 rad (~0.0006°)，防止 IEEE-754 浮点插值/JSON 序列化产生 1-ULP 越界被下游 ControlSink 拒收；
        # 活跃集限位屏蔽与 _clamp 共用同一组内缩边界，保证贴限位时自由关节能正常接管收敛。
        inset = np.where((~self._is_continuous) & ((self._upper_arr - self._lower_arr) > 2e-4), 1e-5, 0.0)
        self._clamp_lower = self._lower_arr + inset
        self._clamp_upper = self._upper_arr - inset
        # 默认舒适构型：优先 0 位（截断到限位内），避免非对称限位（如 [-3.14, +0.35]）
        # 的几何中点把肩关节往扭曲角度拉深。
        self._default_nominal = np.array([
            0.0 if (not math.isfinite(lo) or not math.isfinite(hi))
            else min(max(0.0, lo), hi)
            for lo, hi in zip(self.lower, self.upper)
        ], dtype=np.float64)

        self._damping = float(damping)
        self._damping_singular = float(damping_singular)
        self._manip_thresh = float(manipulability_threshold)
        self._max_iterations = int(max_iterations)
        self._pos_tol = float(position_tolerance)
        self._rot_tol = float(rotation_tolerance)
        self._max_step = float(max_step)
        self._nullspace_gain = float(nullspace_gain)
        self._extra_chain_joints: tuple[str, ...] = tuple(
            j.name
            for j in self._chain
            if j.joint_type != "fixed" and j.name not in self._active_slot
        )
        self._workspace_cache: dict | None = None
        self._workspace_extra_cache: tuple[tuple[tuple[str, float], ...], dict] | None = None

    @property
    def position_tolerance(self) -> float:
        return self._pos_tol

    @property
    def rotation_tolerance(self) -> float:
        return self._rot_tol

    @property
    def max_iterations(self) -> int:
        return self._max_iterations

    @property
    def default_nominal(self) -> np.ndarray:
        return self._default_nominal

    def nullspace_basis(
        self,
        joints: Sequence[float],
        *,
        extra_joints: dict[str, float] | None = None,
    ) -> np.ndarray:
        """返回给定关节角处 6×dof 雅可比矩阵的正交零空间基 `(k, dof)`（用于冗余臂避障/避肘）。"""
        if self.dof <= 6:
            return np.zeros((0, self.dof), dtype=np.float64)
        q_arr = np.asarray(joints, dtype=np.float64)
        _, _, J = self._fk_and_jacobian(q_arr, extra_joints=extra_joints)
        _, _, vh = np.linalg.svd(J, full_matrices=True)
        return vh[6:, :]

    def _fk_and_jacobian(
        self,
        q: np.ndarray,
        extra_joints: dict[str, float] | None = None,
        *,
        include_elbow: bool = False,
    ):
        """一次遍历同时算出末端 (R_tip, p_tip) 与 LOCAL_WORLD_ALIGNED 6×dof 雅可比。"""
        R = np.eye(3, dtype=np.float64)
        p = np.zeros(3, dtype=np.float64)
        active_axes: list[tuple[int, str, np.ndarray, np.ndarray]] = []
        elbow_slot = self.dof // 2 if self.dof >= 4 else -1
        elbow_p: np.ndarray | None = None

        for idx, joint in enumerate(self._chain):
            p = p + R @ self._origin_p[idx]
            R = R @ self._origin_R[idx]
            jtype = joint.joint_type
            if jtype == "fixed":
                continue

            slot = self._active_slot.get(joint.name)
            if slot is not None:
                val = float(q[slot])
                axis_world = R @ self._axis_vec[idx]
                active_axes.append((slot, jtype, axis_world, p.copy()))
                if slot == elbow_slot:
                    elbow_p = p.copy()
            else:
                val = float((extra_joints or {}).get(joint.name, 0.0))

            if jtype in ("revolute", "continuous"):
                R = R @ _axis_angle_to_matrix(self._axis_vec[idx], val)
            elif jtype == "prismatic":
                p = p + R @ (self._axis_vec[idx] * val)

        J = np.zeros((6, self.dof), dtype=np.float64)
        for slot, jtype, axis_world, joint_p in active_axes:
            if jtype in ("revolute", "continuous"):
                J[0:3, slot] = np.cross(axis_world, p - joint_p)
                J[3:6, slot] = axis_world
            elif jtype == "prismatic":
                J[0:3, slot] = axis_world

        if not include_elbow:
            return R, p, J

        J_elbow = np.zeros((3, self.dof), dtype=np.float64)
        if elbow_p is not None:
            for slot, jtype, axis_world, joint_p in active_axes:
                if slot >= elbow_slot:
                    break
                if jtype in ("revolute", "continuous"):
                    J_elbow[:, slot] = np.cross(axis_world, elbow_p - joint_p)
                elif jtype == "prismatic":
                    J_elbow[:, slot] = axis_world
        return R, p, J, elbow_p, J_elbow

    def forward(self, joint_values, extra_joints: dict[str, float] | None = None) -> tuple[float, ...]:
        """正向运动学：关节角 → 基座系下 7 维位姿 (x, y, z, qx, qy, qz, qw)。"""
        q = self._validate_joints(joint_values)
        R, p, _ = self._fk_and_jacobian(q, extra_joints)
        qx, qy, qz, qw = matrix_to_quat(R)
        return (float(p[0]), float(p[1]), float(p[2]), qx, qy, qz, qw)

    def _sample_workspace(
        self, extra_joints: dict[str, float] | None = None, samples: int = 400
    ) -> tuple[dict, dict, dict]:
        """在关节限位内做固定种子 FK 采样，计算 base_link 系下的真实可达边界与极值参考点。"""
        low = np.array([
            -math.pi if not math.isfinite(lo) else lo for lo in self.lower
        ], dtype=np.float64)
        high = np.array([
            math.pi if not math.isfinite(hi) else hi for hi in self.upper
        ], dtype=np.float64)

        rng = np.random.default_rng(42)
        qs = rng.uniform(low, high, size=(samples, self.dof))
        # 额外加入中点及各单轴极端位形，保证伸展极值被覆盖
        mid = 0.5 * (low + high)
        extras = [mid, low, high]
        for i in range(self.dof):
            q_lo = mid.copy()
            q_lo[i] = low[i]
            q_hi = mid.copy()
            q_hi[i] = high[i]
            extras.extend([q_lo, q_hi])
        all_q = np.vstack([qs, np.array(extras, dtype=np.float64)])

        pts = np.empty((len(all_q), 3), dtype=np.float64)
        for k, q in enumerate(all_q):
            _, p, _ = self._fk_and_jacobian(q, extra_joints)
            pts[k] = p

        bounds = {
            "x": [round(float(pts[:, 0].min()), 3), round(float(pts[:, 0].max()), 3)],
            "y": [round(float(pts[:, 1].min()), 3), round(float(pts[:, 1].max()), 3)],
            "z": [round(float(pts[:, 2].min()), 3), round(float(pts[:, 2].max()), 3)],
        }
        refs = {
            "forward_max": [round(float(v), 3) for v in pts[int(np.argmax(pts[:, 0]))]],
            "left_max": [round(float(v), 3) for v in pts[int(np.argmax(pts[:, 1]))]],
            "right_max": [round(float(v), 3) for v in pts[int(np.argmin(pts[:, 1]))]],
            "up_max": [round(float(v), 3) for v in pts[int(np.argmax(pts[:, 2]))]],
        }
        down_max = [round(float(v), 3) for v in pts[int(np.argmin(pts[:, 2]))]]
        return bounds, refs, down_max

    def workspace_summary(self, extra_joints: dict[str, float] | None = None) -> dict:
        """基于 URDF 链路几何与限位采样返回可达包络摘要（已含肩部偏移）。"""
        # Filter extra_joints to ONLY movable non-active joints actually on this arm's kinematic
        # chain; unrelated full-body joints (legs/head/other arm) must NEVER bypass the cache!
        relevant_extra: dict[str, float] = {}
        if extra_joints and self._extra_chain_joints:
            for name in self._extra_chain_joints:
                if name in extra_joints:
                    val = float(extra_joints[name])
                    if abs(val) > 1e-6:
                        relevant_extra[name] = val

        if not relevant_extra:
            if self._workspace_cache is not None:
                return dict(self._workspace_cache)
        else:
            cache_key = tuple(sorted((k, round(v, 3)) for k, v in relevant_extra.items()))
            if self._workspace_extra_cache is not None and self._workspace_extra_cache[0] == cache_key:
                return dict(self._workspace_extra_cache[1])
        extra_joints = relevant_extra or None

        R = np.eye(3, dtype=np.float64)
        p = np.zeros(3, dtype=np.float64)
        shoulder_origin = None
        max_reach = 0.0
        for idx, joint in enumerate(self._chain):
            step_vec = self._origin_p[idx]
            if shoulder_origin is not None:
                max_reach += float(np.linalg.norm(step_vec))
            p = p + R @ step_vec
            R = R @ self._origin_R[idx]
            if joint.joint_type == "fixed":
                continue
            if joint.name in self._active_slot:
                if shoulder_origin is None:
                    shoulder_origin = [round(float(v), 4) for v in p]
                if joint.joint_type == "prismatic" and math.isfinite(joint.upper) and math.isfinite(joint.lower):
                    max_reach += max(0.0, float(joint.upper - joint.lower))
            else:
                val = float((extra_joints or {}).get(joint.name, 0.0))
                if joint.joint_type in ("revolute", "continuous"):
                    R = R @ _axis_angle_to_matrix(self._axis_vec[idx], val)
                elif joint.joint_type == "prismatic":
                    p = p + R @ (self._axis_vec[idx] * val)
        if shoulder_origin is None:
            shoulder_origin = [0.0, 0.0, 0.0]

        bounds, refs, down_max = self._sample_workspace(extra_joints=extra_joints)
        sh = np.array(shoulder_origin, dtype=np.float64)

        def _shrink(pt: list[float], ratio: float = 0.88) -> list[float]:
            v = sh + ratio * (np.array(pt, dtype=np.float64) - sh)
            return [round(float(x), 3) for x in v]

        low = np.array([
            -math.pi if not math.isfinite(lo) else lo for lo in self.lower
        ], dtype=np.float64)
        high = np.array([
            math.pi if not math.isfinite(hi) else hi for hi in self.upper
        ], dtype=np.float64)
        mid = 0.5 * (low + high)
        span = high - low
        q25 = low + 0.25 * span
        q75 = low + 0.75 * span
        even_mask = (np.arange(self.dof) % 2) == 0
        probe_seeds = (
            self._default_nominal,
            mid,
            q25,
            q75,
            np.where(even_mask, q25, q75),
            np.where(even_mask, q75, q25),
        )

        def _probe_cardinal(direction: np.ndarray, fallback_pt: list[float], ratio: float = 0.88) -> list[float]:
            """沿标准主轴方向做确定性 IK 探测，消除随机采样噪声；不可达时取最近可达点或回退采样极值。"""
            if max_reach <= 1e-6:
                return _shrink(fallback_pt, ratio)
            cand = sh + (ratio * max_reach) * direction
            best_res = None
            for seed_q in probe_seeds:
                res = self.solve(cand, seed_q, extra_joints=extra_joints)
                if res.converged:
                    return [round(float(x), 3) for x in cand]
                if best_res is None or res.position_error_m < best_res.position_error_m:
                    best_res = res
            if best_res is not None and best_res.position_error_m < 0.15 * max_reach:
                reached = self.forward(best_res.joints, extra_joints=extra_joints)[:3]
                return [round(float(x), 3) for x in reached]
            return _shrink(fallback_pt, ratio)

        # 88% 确定性安全伸展参考点：避开 99% 奇异边界，消除随机采样导致的不对称与偏移
        side_sign = -1.0 if shoulder_origin[1] < -0.03 else 1.0
        side_key = "right_max" if side_sign < 0 else "left_max"
        recommended = {
            "side_extend": _probe_cardinal(np.array([0.0, side_sign, 0.0]), refs[side_key], 0.88),
            "front_extend": _probe_cardinal(np.array([1.0, 0.0, 0.0]), refs["forward_max"], 0.88),
            "up_extend": _probe_cardinal(np.array([0.0, 0.0, 1.0]), refs["up_max"], 0.88),
            "down_rest": _probe_cardinal(np.array([0.0, 0.0, -1.0]), down_max, 0.88),
        }
        rest_joints_deg = {
            name: round(math.degrees(float(v)), 1)
            for name, v in zip(self.joint_names, self._default_nominal)
        }
        summary = {
            "base_link": self.base_link,
            "tip_link": self.tip_link,
            "dof": self.dof,
            "joint_names": list(self.joint_names),
            "shoulder_origin_m": shoulder_origin,
            "max_reach_m": round(max_reach, 4),
            "reachable_bounds_m": bounds,
            "reference_points_m": refs,
            "recommended_poses_m": recommended,
            "rest_joints_deg": rest_joints_deg,
            "hint": (
                "recommended_poses_m 为可直接传给 move_to 的 88% 确定性安全伸直参考点"
                "（side_extend 侧平举、front_extend 前平举、up_extend 高举、down_rest 下垂点）；"
                "完全复位/自然下垂推荐直接用 move_joints 传 targets_deg=rest_joints_deg（各关节精确归零对称）。"
                "注意：坐标原点在 base_link（人形机器人通常在腰部/骨盆，不是地面），自然下垂时 z 常为负值，请以 reachable_bounds_m 与 recommended_poses_m 为准，勿把 z=0 当成最低点。"
                "大范围动作直接一次调用 move_to 到目标点即可，内部已自动做 S 曲线平滑插值，切勿拆成多次小步 move_by。"
                "不限手腕朝向时优先传 3 维 [x,y,z]。"
            ),
        }
        if not relevant_extra:
            self._workspace_cache = dict(summary)
        else:
            cache_key = tuple(sorted((k, round(v, 3)) for k, v in relevant_extra.items()))
            self._workspace_extra_cache = (cache_key, dict(summary))
        return summary

    def solve(
        self,
        target_pose,
        seed,
        *,
        extra_joints: dict[str, float] | None = None,
        q_nominal=None,
        elbow_pose=None,
        collision_checker=None,
        collision_joint_map: dict[str, float] | None = None,
        position_tolerance: float | None = None,
        rotation_tolerance: float | None = None,
        max_iterations: int | None = None,
    ) -> SolveResult:
        """单点逆解：支持 3 维 [x,y,z]（仅位置）或 7 维 [x,y,z,qx,qy,qz,qw]（完整位姿）。

        - 可选 `elbow_pose`（[ex, ey, ez]）：作为冗余零空间次级任务，在不牺牲末端精度的前提下
          将肘关节拉向目标方向（例如抬肘敬礼、外展避障）。
        - 可选 `collision_checker` + `collision_joint_map`：当连杆逼近躯干/头部/对侧臂（余量 < 4 cm）时，
          在零空间施加平滑避碰势场梯度，让手臂自动绕开身体，避免贴身动作频繁碰壁。
        """
        target, position_only = validate_target(target_pose)
        q = self._clamp(self._validate_joints(seed))
        target_p = np.array(target[:3], dtype=np.float64)
        target_R = None if position_only else quat_to_matrix(target[3:7])

        elbow_target: np.ndarray | None = None
        if elbow_pose is not None:
            if not isinstance(elbow_pose, (list, tuple, np.ndarray)) or len(elbow_pose) < 3:
                raise KinematicsError("elbow_pose 必须为 3 维坐标 [x, y, z]")
            elbow_target = np.array([float(elbow_pose[0]), float(elbow_pose[1]), float(elbow_pose[2])], dtype=np.float64)
            if not np.all(np.isfinite(elbow_target)):
                raise KinematicsError("elbow_pose 包含 NaN 或 Inf")

        nominal = (
            self._validate_joints(q_nominal)
            if q_nominal is not None
            else self._default_nominal
        )
        task_dim = 3 if position_only else 6
        use_elbow = elbow_target is not None and self.dof > task_dim and self.dof >= 4
        use_collision = collision_checker is not None and self.dof > task_dim
        use_posture_relax = (not use_elbow) and self.dof > task_dim and self._nullspace_gain > 0.0
        use_nullspace = use_posture_relax or use_elbow or use_collision
        eye_task = np.eye(task_dim, dtype=np.float64)
        eye_n = np.eye(self.dof, dtype=np.float64) if use_nullspace else None
        pos_tol = self._pos_tol if position_tolerance is None else float(position_tolerance)
        rot_tol = self._rot_tol if rotation_tolerance is None else float(rotation_tolerance)
        max_iters = self._max_iterations if max_iterations is None else max(1, int(max_iterations))
        elbow_iters_budget = min(45, max(20, max_iters // 2))
        # 每步最多做 4 轮限幅零空间姿态放松（单步 <= 0.03 rad），在不触发分支跳变门禁的前提下
        # 持续消除前序动作残留的腕/肘扭转，并在放松结束后自动做纯主任务精修保证 < 1mm 精度。
        relax_budget = 4
        relax_used = 0
        col_budget = 12
        col_used = 0
        col_influence_m = 0.04
        col_work_map = dict(collision_joint_map) if (use_collision and collision_joint_map is not None) else ({} if use_collision else None)

        iterations = 0
        manip = 0.0
        for iterations in range(1, max_iters + 1):
            if use_elbow:
                cur_R, cur_p, J_full, elbow_p, J_elbow = self._fk_and_jacobian(
                    q, extra_joints, include_elbow=True
                )
            else:
                cur_R, cur_p, J_full = self._fk_and_jacobian(q, extra_joints)
                elbow_p, J_elbow = None, None
            pos_err = target_p - cur_p
            pos_norm = float(np.linalg.norm(pos_err))
            if position_only:
                rot_norm = 0.0
                J = J_full[0:3, :]
                err = pos_err
            else:
                rot_err = log3(target_R @ cur_R.T)
                rot_norm = float(np.linalg.norm(rot_err))
                J = J_full
                err = np.concatenate([pos_err, rot_err])

            jjt = J @ J.T
            det = float(np.linalg.det(jjt))
            manip = math.sqrt(max(0.0, det))

            primary_ok = pos_norm < pos_tol and (position_only or rot_norm < rot_tol)
            apply_elbow = use_elbow and elbow_p is not None and iterations <= elbow_iters_budget
            apply_relax = use_posture_relax and relax_used < relax_budget
            col_grad = None
            col_clear = math.inf
            if use_collision and col_work_map is not None and col_used < col_budget:
                for jname, jv in zip(self.joint_names, q):
                    col_work_map[jname] = float(jv)
                col_clear, raw_grad = collision_checker.repulsion_gradient(
                    col_work_map, self.joint_names, influence_distance_m=col_influence_m
                )
                if col_clear < col_influence_m and float(np.linalg.norm(raw_grad)) > 1e-6:
                    # 越接近碰撞面斥力越强，平滑推离身体
                    weight = min(2.5, (col_influence_m - col_clear) / col_influence_m * 2.0 + 0.3)
                    col_grad = weight * (raw_grad / (float(np.linalg.norm(raw_grad)) + 1e-6))
            apply_col = col_grad is not None

            if primary_ok and not apply_elbow and not apply_relax and not apply_col:
                return SolveResult(
                    joints=tuple(float(v) for v in q),
                    position_error_m=pos_norm,
                    rotation_error_rad=rot_norm,
                    iterations=iterations - 1,
                    converged=True,
                    manipulability=manip,
                )

            lam2 = self._damping ** 2
            if self._manip_thresh > 0.0 and manip < self._manip_thresh:
                ratio = 1.0 - manip / self._manip_thresh
                lam2 += (self._damping_singular * ratio) ** 2

            A = jjt + lam2 * eye_task
            coarse = pos_norm > 5.0 * pos_tol or (not position_only and rot_norm > 5.0 * rot_tol)
            if use_nullspace:
                # 阻尼伪逆的 (I - J_damped^+ J) 在极小残差处存在阻尼泄漏，会与主任务
                # 平衡在 ~1mm 附近；零空间次级任务（肘部引导、避碰斥力或姿态放松）在预算内完成后再纯主任务精修。
                j_pinv = J.T @ np.linalg.solve(A, eye_task)
                dq = j_pinv @ err
                null_vec = None
                if apply_elbow:
                    el_grad = 1.8 * (J_elbow.T @ (elbow_target - elbow_p))
                    null_vec = el_grad + (self._nullspace_gain * (nominal - q) if coarse else 0.0)
                elif apply_relax:
                    null_vec = self._nullspace_gain * (nominal - q)
                if apply_col:
                    null_vec = col_grad if null_vec is None else (null_vec + col_grad)
                if null_vec is not None:
                    null_proj = eye_n - j_pinv @ J
                    dq_null = null_proj @ null_vec
                    if apply_col:
                        dq_null = np.clip(dq_null, -0.06, 0.06)
                        if primary_ok:
                            col_used += 1
                    elif apply_relax:
                        dq_null = np.clip(dq_null, -0.03, 0.03)
                        if primary_ok:
                            relax_used += 1
                    if primary_ok and (apply_elbow or apply_relax or apply_col) and float(np.linalg.norm(dq_null)) < 2e-3:
                        return SolveResult(
                            joints=tuple(float(v) for v in q),
                            position_error_m=pos_norm,
                            rotation_error_rad=rot_norm,
                            iterations=iterations - 1,
                            converged=True,
                            manipulability=manip,
                        )
                    dq = dq + dq_null
            else:
                dq = J.T @ np.linalg.solve(A, err)

            # 活跃集限位屏蔽：若部分关节已顶在限位墙上且仍试图向限位外推，
            # 将其雅可比列置零并由其余自由关节接管，避免 7-DoF 臂在可达点处被锁死在限位墙。
            blocked = (~self._is_continuous) & (
                ((q <= self._clamp_lower + 1e-6) & (dq < -1e-9))
                | ((q >= self._clamp_upper - 1e-6) & (dq > 1e-9))
            )
            if np.any(blocked) and not np.all(blocked):
                J_eff = J.copy()
                J_eff[:, blocked] = 0.0
                A_eff = J_eff @ J_eff.T + lam2 * eye_task
                if use_nullspace:
                    j_pinv_eff = J_eff.T @ np.linalg.solve(A_eff, eye_task)
                    dq = j_pinv_eff @ err
                    if null_vec is not None:
                        null_proj_eff = eye_n - j_pinv_eff @ J_eff
                        dq = dq + null_proj_eff @ null_vec
                else:
                    dq = J_eff.T @ np.linalg.solve(A_eff, err)
                dq[blocked] = 0.0

            dq = np.clip(dq, -self._max_step, self._max_step)
            q = self._clamp(q + dq)

        cur_R, cur_p, J_full = self._fk_and_jacobian(q, extra_joints)
        pos_norm = float(np.linalg.norm(target_p - cur_p))
        rot_norm = 0.0 if position_only else float(np.linalg.norm(log3(target_R @ cur_R.T)))
        J = J_full[0:3, :] if position_only else J_full
        manip = math.sqrt(max(0.0, float(np.linalg.det(J @ J.T))))
        converged = pos_norm < pos_tol and (position_only or rot_norm < rot_tol)
        return SolveResult(
            joints=tuple(float(v) for v in q),
            position_error_m=pos_norm,
            rotation_error_rad=rot_norm,
            iterations=iterations,
            converged=converged,
            manipulability=manip,
        )

    def solve_differential(
        self,
        target_pose,
        seed_joints,
        *,
        extra_joints: dict[str, float] | None = None,
        q_nominal=None,
        steps: int = 4,
        gain: float = 1.0,
        max_step: float | None = None,
    ) -> SolveResult:
        """高速在线伺服微分 IK：基于解析几何雅可比的 1–2 步阻尼最小二乘（DLS）+ 零空间姿态保持。

        专为 50–200 Hz 视觉追踪小步长目标设计（单次耗时 < 0.2 ms），天然锁定当前解支不翻转。
        """
        target, position_only = validate_target(target_pose)
        q = self._clamp(self._validate_joints(seed_joints))
        target_p = np.array(target[0:3], dtype=np.float64)
        target_R = None if position_only else quat_to_matrix(target[3:7])

        task_dim = 3 if position_only else 6
        eye_task = np.eye(task_dim, dtype=np.float64)
        use_nullspace = self.dof > task_dim and self._nullspace_gain > 0.0
        eye_n = np.eye(self.dof, dtype=np.float64) if use_nullspace else None
        nominal = (
            self._validate_joints(q_nominal)
            if q_nominal is not None
            else self._default_nominal
        )
        step_cap = self._max_step if max_step is None else max(1e-6, float(max_step))
        n_steps = max(1, int(steps))
        k_gain = max(0.05, min(1.0, float(gain)))

        manip = 0.0
        pos_norm = 0.0
        rot_norm = 0.0
        iters_done = 0
        for iters_done in range(1, n_steps + 1):
            cur_R, cur_p, J_full = self._fk_and_jacobian(q, extra_joints)
            pos_err = target_p - cur_p
            pos_norm = float(np.linalg.norm(pos_err))
            if position_only:
                rot_norm = 0.0
                J = J_full[0:3, :]
                err = k_gain * pos_err
            else:
                rot_err = log3(target_R @ cur_R.T)
                rot_norm = float(np.linalg.norm(rot_err))
                J = J_full
                err = k_gain * np.concatenate([pos_err, rot_err])

            jjt = J @ J.T
            manip = math.sqrt(max(0.0, float(np.linalg.det(jjt))))
            if pos_norm < self._pos_tol and (position_only or rot_norm < self._rot_tol):
                return SolveResult(
                    joints=tuple(float(v) for v in q),
                    position_error_m=pos_norm,
                    rotation_error_rad=rot_norm,
                    iterations=iters_done - 1,
                    converged=True,
                    manipulability=manip,
                )

            lam2 = self._damping ** 2
            if self._manip_thresh > 0.0 and manip < self._manip_thresh:
                ratio = 1.0 - manip / self._manip_thresh
                lam2 += (self._damping_singular * ratio) ** 2

            A = jjt + lam2 * eye_task
            if use_nullspace:
                j_pinv = J.T @ np.linalg.solve(A, eye_task)
                dq = j_pinv @ err
                dq_null = (eye_n - j_pinv @ J) @ (self._nullspace_gain * (nominal - q))
                dq = dq + np.clip(dq_null, -0.02, 0.02)
            else:
                dq = J.T @ np.linalg.solve(A, err)

            blocked = (~self._is_continuous) & (
                ((q <= self._clamp_lower + 1e-6) & (dq < -1e-9))
                | ((q >= self._clamp_upper - 1e-6) & (dq > 1e-9))
            )
            if np.any(blocked) and not np.all(blocked):
                J_eff = J.copy()
                J_eff[:, blocked] = 0.0
                A_eff = J_eff @ J_eff.T + lam2 * eye_task
                dq = J_eff.T @ np.linalg.solve(A_eff, err)
                dq[blocked] = 0.0

            dq = np.clip(dq, -step_cap, step_cap)
            q = self._clamp(q + dq)

        cur_R, cur_p, J_full = self._fk_and_jacobian(q, extra_joints)
        pos_norm = float(np.linalg.norm(target_p - cur_p))
        rot_norm = 0.0 if position_only else float(np.linalg.norm(log3(target_R @ cur_R.T)))
        J = J_full[0:3, :] if position_only else J_full
        manip = math.sqrt(max(0.0, float(np.linalg.det(J @ J.T))))
        converged = pos_norm < self._pos_tol and (position_only or rot_norm < self._rot_tol)
        return SolveResult(
            joints=tuple(float(v) for v in q),
            position_error_m=pos_norm,
            rotation_error_rad=rot_norm,
            iterations=iters_done,
            converged=converged,
            manipulability=manip,
        )

    def _validate_joints(self, values) -> np.ndarray:
        if not isinstance(values, (list, tuple, np.ndarray)) or len(values) != self.dof:
            got = len(values) if isinstance(values, (list, tuple, np.ndarray)) else type(values).__name__
            raise KinematicsError(f"活跃关节数为 {self.dof}，收到 {got}")
        arr = np.array([float(v) for v in values], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise KinematicsError("关节向量包含 NaN 或 Inf")
        return arr

    def _clamp(self, q: np.ndarray) -> np.ndarray:
        out = q.copy()
        bounded = ~self._is_continuous
        if np.any(bounded):
            out[bounded] = np.clip(out[bounded], self._clamp_lower[bounded], self._clamp_upper[bounded])
        return out
