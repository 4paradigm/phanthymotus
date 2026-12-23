"""通用 3D 操作几何规划原语：相对面对准、约束搬运（含双臂刚体联动）与闭环视觉跟随。"""

from __future__ import annotations

import math

import numpy as np

from ..ik.solver import matrix_to_quat
from .profile import ArmEefProfile
from .scene import Object3D


def _rotation_aligning_axis(src_axis: tuple[float, float, float], dst_axis: np.ndarray) -> np.ndarray:
    """构造将末端局部向量 src_axis 对齐到世界向量 dst_axis 的最小旋转矩阵。"""
    a = np.array(src_axis, dtype=np.float64)
    a_n = float(np.linalg.norm(a))
    b = np.asarray(dst_axis, dtype=np.float64)
    b_n = float(np.linalg.norm(b))
    if a_n <= 1e-6 or b_n <= 1e-6:
        return np.eye(3, dtype=np.float64)
    a /= a_n
    b /= b_n
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-6:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-6:
        ortho = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= float(np.linalg.norm(axis))
        # Rodrigues for 180 deg: R = 2 u u^T - I
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    K = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - dot) / (s * s))


def compute_surface_alignment(
    obj: Object3D,
    surface: str,
    profile: ArmEefProfile,
    *,
    standoff_m: float = 0.08,
    margin_m: float = 0.0,
    table_z_m: float | None = None,
    table_clearance_m: float = 0.02,
    use_orientation: bool = True,
) -> dict:
    """根据物体指定接触面与末端能力名片，计算预备位（pre_pose）与接触位（contact_pose）。

    - 掌心法向 `profile.palm_normal` 自动朝向 `-normal`（贴向物体表面）；
    - 自动补偿 `profile.tcp_offset_m`，避免把手腕当成掌心撞进物体；
    - 若已知桌面高度 `table_z_m`，自动裁剪 z >= table_z_m + table_clearance_m。
    """
    surf_key = str(surface or "front").strip().lower()
    if surf_key not in obj.faces_m:
        raise ValueError(f"不支持的接触面 {surface!r}（可选：{list(obj.faces_m)}）")
    face = obj.faces_m[surf_key]
    pt = np.array(face["point"], dtype=np.float64)
    normal = np.array(face["normal"], dtype=np.float64)
    norm_len = float(np.linalg.norm(normal))
    if norm_len <= 1e-6:
        raise ValueError(f"接触面 {surf_key!r} 法向量无效")
    normal /= norm_len

    # 掌心指向物体内部（-normal）
    R_wrist = _rotation_aligning_axis(profile.palm_normal, -normal)
    tcp_world_offset = R_wrist @ np.array(profile.tcp_offset_m, dtype=np.float64)

    contact_xyz = pt + float(margin_m) * normal - tcp_world_offset
    pre_xyz = pt + max(float(standoff_m), float(margin_m) + 0.02) * normal - tcp_world_offset
    if table_z_m is not None:
        z_floor = float(table_z_m) + float(table_clearance_m)
        contact_xyz[2] = max(contact_xyz[2], z_floor)
        pre_xyz[2] = max(pre_xyz[2], z_floor)

    if use_orientation:
        quat = [round(float(v), 5) for v in matrix_to_quat(R_wrist)]
        pre_pose = [round(float(v), 4) for v in pre_xyz] + quat
        contact_pose = [round(float(v), 4) for v in contact_xyz] + quat
    else:
        pre_pose = [round(float(v), 4) for v in pre_xyz]
        contact_pose = [round(float(v), 4) for v in contact_xyz]
    return {
        "surface": surf_key,
        "pre_pose": pre_pose,
        "contact_pose": contact_pose,
        "approach_normal": [round(float(v), 4) for v in normal],
    }


def compute_constrained_motion(
    current_poses: dict[str, list[float]],
    *,
    delta_xyz: list[float] | tuple[float, ...] | None = None,
    target_xyz: list[float] | tuple[float, ...] | None = None,
    keep_orientation: bool = True,
    keep_relative: bool = True,
    table_z_m: float | None = None,
    table_clearance_m: float = 0.02,
) -> dict[str, list[float]]:
    """计算带几何约束的单臂/双臂搬运目标位姿（keep_relative=True 时多臂保持相对刚体间距同步平移）。"""
    if not current_poses:
        raise ValueError("缺少当前末端位姿，无法计算约束搬运目标")
    if delta_xyz is None and target_xyz is None:
        raise ValueError("delta_xyz 与 target_xyz 至少需提供一项")

    if delta_xyz is not None:
        if len(delta_xyz) < 3:
            raise ValueError("delta_xyz 必须为 3 维 [dx, dy, dz]")
        delta = np.array([float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])], dtype=np.float64)
    else:
        if len(target_xyz) < 3:
            raise ValueError("target_xyz 必须为 3 维 [x, y, z]")
        tgt = np.array([float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])], dtype=np.float64)
        # 多臂刚体搬运以当前双臂几何中心为参考点平移
        centroid = np.mean([np.array(p[:3], dtype=np.float64) for p in current_poses.values()], axis=0)
        delta = tgt - centroid

    if not np.all(np.isfinite(delta)):
        raise ValueError("位移向量包含 NaN 或 Inf")

    targets: dict[str, list[float]] = {}
    for arm_name, cur in current_poses.items():
        if len(cur) < 3:
            raise ValueError(f"{arm_name} 当前位姿维度不足")
        if keep_relative or len(current_poses) == 1 or delta_xyz is not None:
            new_xyz = np.array(cur[:3], dtype=np.float64) + delta
        else:
            new_xyz = np.array(target_xyz[:3], dtype=np.float64)
        if table_z_m is not None:
            new_xyz[2] = max(new_xyz[2], float(table_z_m) + float(table_clearance_m))
        if keep_orientation and len(cur) >= 7:
            targets[arm_name] = [round(float(v), 4) for v in new_xyz] + [round(float(v), 5) for v in cur[3:7]]
        else:
            targets[arm_name] = [round(float(v), 4) for v in new_xyz]
    return targets


def compute_follow_target(
    obj: Object3D,
    *,
    standoff_m: float = 0.20,
    offset_xyz: list[float] | tuple[float, ...] | None = None,
    current_eef_pose: list[float] | None = None,
    last_cmd_pose: list[float] | None = None,
    deadband_m: float = 0.015,
    table_z_m: float | None = None,
    table_clearance_m: float = 0.03,
    use_orientation: bool = False,
) -> list[float]:
    """计算闭环视觉跟随的目标位姿（默认 3D 仅位置避免 6-DoF 腕部锁死拒帧，含死区防抖与桌面高度裁剪）。"""
    center = np.array(obj.center_m, dtype=np.float64)
    if offset_xyz is not None and len(offset_xyz) >= 3:
        goal_xyz = center + np.array([float(offset_xyz[0]), float(offset_xyz[1]), float(offset_xyz[2])], dtype=np.float64)
    else:
        # 默认停在物体朝向机器人一侧（-X）standoff_m 处，避免撞击目标或遮挡相机
        goal_xyz = center + np.array([-max(0.0, float(standoff_m)), 0.0, 0.0], dtype=np.float64)

    if table_z_m is not None:
        goal_xyz[2] = max(goal_xyz[2], float(table_z_m) + float(table_clearance_m))

    if last_cmd_pose is not None and len(last_cmd_pose) >= 3:
        dist = float(np.linalg.norm(goal_xyz - np.array(last_cmd_pose[:3], dtype=np.float64)))
        if dist < max(0.0, float(deadband_m)):
            return list(last_cmd_pose)

    xyz = [float(goal_xyz[0]), float(goal_xyz[1]), float(goal_xyz[2])]
    if not use_orientation:
        return xyz
    if current_eef_pose is not None and len(current_eef_pose) >= 7:
        quat = [float(v) for v in current_eef_pose[3:7]]
    elif last_cmd_pose is not None and len(last_cmd_pose) >= 7:
        quat = [float(v) for v in last_cmd_pose[3:7]]
    else:
        quat = [0.0, 0.0, 0.0, 1.0]
    return xyz + quat
