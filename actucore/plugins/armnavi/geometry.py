"""Pure SE(3), quaternion, TCP<->flange, and approach-frame math (ROS-free).

Conventions throughout `armnavi` and `motus.control/1`:
- Pose layout: 7-tuple `[x, y, z, qx, qy, qz, qw]` in metres + unit quaternion (xyzw).
- Transform naming: `T_a_b` maps a point expressed in frame `b` to frame `a`:
      p_a = R_a_b @ p_b + t_a_b
- TCP frame semantics (shared across all end-effector types):
      origin  = functional grasp/contact centre
      +Z_tcp  = approach / insertion axis pointing TOWARD the target
      +X_tcp  = primary closing / opening axis
      +Y_tcp  = completes right-handed frame (kept upright on side approaches)
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

UNIT_QUAT_TOL = 0.05


def is_finite_seq(values: Sequence[float]) -> bool:
    return all(
        not isinstance(v, bool)
        and isinstance(v, (int, float, np.floating, np.integer))
        and math.isfinite(float(v))
        for v in values
    )


def normalize_quat(q: Sequence[float], *, strict: bool = False) -> tuple[float, float, float, float]:
    """Return unit quaternion `[qx, qy, qz, qw]` with canonical `qw >= 0`."""
    if not isinstance(q, (list, tuple, np.ndarray)) or len(q) != 4 or not is_finite_seq(q):
        raise ValueError(f"四元数必须是 4 个有限数值，收到 {q!r}")
    qx, qy, qz, qw = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-9:
        raise ValueError("四元数模长为 0")
    if strict and abs(norm - 1.0) > UNIT_QUAT_TOL:
        raise ValueError(f"四元数未归一化（模长 {norm:.4f}）")
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    return (qx, qy, qz, qw)


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    qx, qy, qz, qw = normalize_quat(q)
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    R = np.asarray(R, dtype=np.float64)
    trace = float(R[0, 0] + R[1, 1] + R[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = float(R[2, 1] - R[1, 2]) / s
        qy = float(R[0, 2] - R[2, 0]) / s
        qz = float(R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + float(R[0, 0] - R[1, 1] - R[2, 2])))
        qw = float(R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = float(R[0, 1] + R[1, 0]) / s
        qz = float(R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + float(R[1, 1] - R[0, 0] - R[2, 2])))
        qw = float(R[0, 2] - R[2, 0]) / s
        qx = float(R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = float(R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + float(R[2, 2] - R[0, 0] - R[1, 1])))
        qw = float(R[1, 0] - R[0, 1]) / s
        qx = float(R[0, 2] + R[2, 0]) / s
        qy = float(R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    return normalize_quat((qx, qy, qz, qw))


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic ZYX / extrinsic XYZ rotation matrix matching URDF rpy."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def axis_angle_to_matrix(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    ax, ay, az = a / n
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    t = 1.0 - c
    return np.array(
        [
            [t * ax * ax + c, t * ax * ay - s * az, t * ax * az + s * ay],
            [t * ax * ay + s * az, t * ay * ay + c, t * ay * az - s * ax],
            [t * ax * az - s * ay, t * ay * az + s * ax, t * az * az + c],
        ],
        dtype=np.float64,
    )


def quat_angle(q0: Sequence[float], q1: Sequence[float]) -> float:
    """Shortest angular distance (rad in [0, pi]) between two quaternions."""
    a = normalize_quat(q0)
    b = normalize_quat(q1)
    dot = abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
    return 2.0 * math.acos(min(1.0, max(0.0, dot)))


def slerp(q0: Sequence[float], q1: Sequence[float], t: float) -> tuple[float, float, float, float]:
    """Spherical linear interpolation along the shortest arc."""
    t = max(0.0, min(1.0, float(t)))
    a = np.array(normalize_quat(q0), dtype=np.float64)
    b = np.array(normalize_quat(q1), dtype=np.float64)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + t * (b - a)
        return normalize_quat(out)
    theta = math.acos(min(1.0, dot))
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - t) * theta) / sin_theta
    w1 = math.sin(t * theta) / sin_theta
    return normalize_quat(w0 * a + w1 * b)


def validate_pose7(pose: Sequence[float], *, strict_quat: bool = False) -> tuple[float, ...]:
    if not isinstance(pose, (list, tuple, np.ndarray)) or len(pose) != 7 or not is_finite_seq(pose):
        raise ValueError(f"末端位姿必须是 7 维有限数值 [x,y,z,qx,qy,qz,qw]，收到 {pose!r}")
    qx, qy, qz, qw = normalize_quat(pose[3:7], strict=strict_quat)
    return (float(pose[0]), float(pose[1]), float(pose[2]), qx, qy, qz, qw)


def pose_to_matrix(pose: Sequence[float]) -> np.ndarray:
    p = validate_pose7(pose)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_matrix(p[3:7])
    T[:3, 3] = [p[0], p[1], p[2]]
    return T


def matrix_to_pose(T: np.ndarray) -> tuple[float, ...]:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("4x4 齐次变换矩阵无效")
    qx, qy, qz, qw = matrix_to_quat(T[:3, :3])
    return (float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), qx, qy, qz, qw)


def invert_transform(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ t)
    return inv


def transform_point(T: np.ndarray, p: Sequence[float]) -> np.ndarray:
    v = np.asarray(p, dtype=np.float64)
    return T[:3, :3] @ v + T[:3, 3]


def tcp_to_flange(tcp_pose_base: Sequence[float], tcp_offset_flange: Sequence[float]) -> tuple[float, ...]:
    """Convert desired TCP pose in `base` into flange (`tip_link`) pose in `base`.

    `T_base_flange = T_base_tcp @ inv(T_flange_tcp)`
    """
    T_base_tcp = pose_to_matrix(tcp_pose_base)
    T_flange_tcp = pose_to_matrix(tcp_offset_flange)
    return matrix_to_pose(T_base_tcp @ invert_transform(T_flange_tcp))


def flange_to_tcp(flange_pose_base: Sequence[float], tcp_offset_flange: Sequence[float]) -> tuple[float, ...]:
    """Convert live flange (`tip_link`) pose in `base` into live TCP pose in `base`.

    `T_base_tcp = T_base_flange @ T_flange_tcp`
    """
    T_base_flange = pose_to_matrix(flange_pose_base)
    T_flange_tcp = pose_to_matrix(tcp_offset_flange)
    return matrix_to_pose(T_base_flange @ T_flange_tcp)


def unit_vector(v: Sequence[float], *, fallback: Sequence[float] = (0.0, 0.0, -1.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-9:
        fb = np.asarray(fallback, dtype=np.float64)
        return fb / max(float(np.linalg.norm(fb)), 1e-9)
    return arr / n


def compute_approach_direction(
    *,
    approach_mode: str,
    target_pos_base: Sequence[float],
    current_tcp_pos_base: Sequence[float],
    custom_dir: Sequence[float] | None = None,
    approach_tilt_rad: float = 0.0,
    shoulder_origin_base: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return unit `+Z_tcp` approach vector in `base_link`, pointing TOWARD the target."""
    mode = (approach_mode or "top_down").strip().lower()
    target = np.asarray(target_pos_base, dtype=np.float64)
    current = np.asarray(current_tcp_pos_base, dtype=np.float64)

    if mode == "top_down":
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)

    if mode == "front":
        horiz = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(approach_tilt_rad) > 1e-6:
            # Positive tilt pitches downward toward -Z.
            c, s = math.cos(approach_tilt_rad), math.sin(approach_tilt_rad)
            return unit_vector([c, 0.0, -s])
        return horiz

    if mode == "side":
        origin = np.asarray(shoulder_origin_base, dtype=np.float64)
        delta_xy = np.array([target[0] - origin[0], target[1] - origin[1], 0.0], dtype=np.float64)
        if float(np.linalg.norm(delta_xy)) < 1e-4:
            delta_xy = np.array([target[0] - current[0], target[1] - current[1], 0.0], dtype=np.float64)
        # On side-mounted humanoid arms (|shoulder_y| > 8 cm), never twist the wrist
        # outward away from the torso when the target sits outside the shoulder line —
        # approach straight forward (+X) instead while still allowing natural inward angles.
        if abs(float(origin[1])) > 0.08 and delta_xy[0] > 0.05:
            side_sign = 1.0 if float(origin[1]) >= 0.0 else -1.0
            if side_sign * float(delta_xy[1]) > 0.0:
                delta_xy[1] = 0.0
        horiz = unit_vector(delta_xy, fallback=(1.0, 0.0, 0.0))
        if abs(approach_tilt_rad) > 1e-6:
            c, s = math.cos(approach_tilt_rad), math.sin(approach_tilt_rad)
            return unit_vector(c * horiz + np.array([0.0, 0.0, -s], dtype=np.float64))
        return horiz

    if mode == "lateral":
        # Palm-normal outer-lateral approach for side-opening hands (dexterous hands /
        # lateral grippers): default 75 deg outer-front oblique from the active arm's
        # side (+X forward, inward toward -Y on left arm / +Y on right arm), keeping
        # shoulder_roll/yaw/wrist near-neutral through both standoff and full insert.
        if custom_dir is not None and len(custom_dir) == 3 and is_finite_seq(custom_dir):
            horiz = unit_vector([float(custom_dir[0]), float(custom_dir[1]), 0.0], fallback=(0.258819, -0.9659258, 0.0))
        else:
            side_sign = 1.0 if float(shoulder_origin_base[1]) >= -1e-6 else -1.0
            horiz = np.array([0.25881904510252074, -0.9659258262890683 * side_sign, 0.0], dtype=np.float64)
        if abs(approach_tilt_rad) > 1e-6:
            c, s = math.cos(approach_tilt_rad), math.sin(approach_tilt_rad)
            return unit_vector(c * horiz + np.array([0.0, 0.0, -s], dtype=np.float64))
        return horiz

    if mode == "direct":
        return unit_vector(target - current, fallback=(1.0, 0.0, 0.0))

    if mode == "custom":
        if custom_dir is None or len(custom_dir) != 3 or not is_finite_seq(custom_dir):
            raise ValueError("approach_mode='custom' 需要 3 维有限向量 approach_dir")
        return unit_vector(custom_dir, fallback=(0.0, 0.0, -1.0))

    raise ValueError(f"未知的 approach_mode: {approach_mode!r}")


def build_approach_rotation(
    approach_dir_base: Sequence[float],
    *,
    approach_mode: str = "top_down",
    closing_axis_hint: Sequence[float] | None = None,
    current_tcp_quat: Sequence[float] | None = None,
    roll_rad: float = 0.0,
) -> tuple[float, float, float, float]:
    """Build a deterministic, singularity-free right-handed TCP quaternion `[qx,qy,qz,qw]`.

    `+Z_tcp` equals `unit(approach_dir_base)`.
    """
    z = unit_vector(approach_dir_base, fallback=(0.0, 0.0, -1.0))

    if closing_axis_hint is not None and len(closing_axis_hint) == 3 and is_finite_seq(closing_axis_hint):
        hint = np.asarray(closing_axis_hint, dtype=np.float64)
        x_proj = hint - float(np.dot(hint, z)) * z
        if float(np.linalg.norm(x_proj)) > 1e-4:
            x = x_proj / float(np.linalg.norm(x_proj))
            y = np.cross(z, x)
            y = y / max(float(np.linalg.norm(y)), 1e-9)
            R = np.column_stack((x, y, z))
            if abs(roll_rad) > 1e-6:
                R = R @ axis_angle_to_matrix((0.0, 0.0, 1.0), roll_rad)
            return matrix_to_quat(R)

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Non-vertical approach (side / front / tilted): keep +Y_tcp upright so a
    # dexterous hand or side-mounted gripper never flips upside-down.
    if abs(float(np.dot(z, world_up))) < 0.92 and approach_mode in ("side", "lateral", "front", "direct", "custom"):
        y_proj = world_up - float(np.dot(world_up, z)) * z
        y = y_proj / float(np.linalg.norm(y_proj))
        x = np.cross(y, z)
        x = x / max(float(np.linalg.norm(x)), 1e-9)
        R = np.column_stack((x, y, z))
    else:
        # Vertical (top_down) approach: align +X_tcp with current TCP +X projected
        # onto the horizontal plane (minimises wrist twist), falling back to +X_base.
        ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if current_tcp_quat is not None:
            try:
                cur_x = quat_to_matrix(current_tcp_quat)[:, 0]
                proj = cur_x - float(np.dot(cur_x, z)) * z
                if float(np.linalg.norm(proj)) > 0.2:
                    ref_x = proj
            except ValueError:
                pass
        x_proj = ref_x - float(np.dot(ref_x, z)) * z
        if float(np.linalg.norm(x_proj)) < 1e-4:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            x_proj = fallback - float(np.dot(fallback, z)) * z
        x = x_proj / float(np.linalg.norm(x_proj))
        y = np.cross(z, x)
        y = y / max(float(np.linalg.norm(y)), 1e-9)
        R = np.column_stack((x, y, z))

    if abs(roll_rad) > 1e-6:
        R = R @ axis_angle_to_matrix((0.0, 0.0, 1.0), roll_rad)
    return matrix_to_quat(R)


def pose_distance(pose_a: Sequence[float], pose_b: Sequence[float]) -> tuple[float, float]:
    """Return `(position_error_m, rotation_error_rad)` between two 7-element poses."""
    a = validate_pose7(pose_a)
    b = validate_pose7(pose_b)
    pos_err = math.sqrt(
        (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
    )
    rot_err = quat_angle(a[3:7], b[3:7])
    return pos_err, rot_err


def step_pose_toward(
    current_pose: Sequence[float],
    goal_pose: Sequence[float],
    *,
    max_linear_step_m: float,
    max_angular_step_rad: float,
) -> tuple[float, ...]:
    """Advance `current_pose` toward `goal_pose` within per-tick linear & angular caps.

    Both translation and rotation are scaled by the same progress ratio `alpha`
    when either bound binds, so the TCP translates and rotates in sync instead of
    finishing wrist rotation long before (or after) reaching the target point.
    """
    cur = validate_pose7(current_pose)
    goal = validate_pose7(goal_pose)
    pos_err, rot_err = pose_distance(cur, goal)

    alpha = 1.0
    if pos_err > 1e-9 and max_linear_step_m > 0.0:
        alpha = min(alpha, max_linear_step_m / pos_err)
    if rot_err > 1e-9 and max_angular_step_rad > 0.0:
        alpha = min(alpha, max_angular_step_rad / rot_err)
    alpha = max(0.0, min(1.0, alpha))

    nx = cur[0] + alpha * (goal[0] - cur[0])
    ny = cur[1] + alpha * (goal[1] - cur[1])
    nz = cur[2] + alpha * (goal[2] - cur[2])
    nq = slerp(cur[3:7], goal[3:7], alpha)
    return (nx, ny, nz, *nq)
