"""通用 3D 视觉场景几何底座：外参解析（fail-closed）、深度反投影、3D 包围盒与接触面提取。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..ik.solver import quat_to_matrix


@dataclass(frozen=True)
class CameraExtrinsic:
    """相机光学系到机器人 base_link 的刚体变换（p_base = R @ p_cam + t）。"""

    parent_frame: str
    child_frame: str
    R: np.ndarray           # (3, 3)
    t: np.ndarray           # (3,)
    stamp_ms: int
    accuracy_validated: bool = False
    source: str = ""


@dataclass(frozen=True)
class Object3D:
    """物体在 base_link 坐标系下的完整 3D 几何与候选接触面。"""

    object_id: str
    label: str
    score: float
    center_m: tuple[float, float, float]
    size_m: tuple[float, float, float]          # (dx, dy, dz) in base_link
    yaw_deg: float
    faces_m: dict[str, dict[str, list[float]]]  # name -> {"point": [x,y,z], "normal": [nx,ny,nz]}
    point_count: int
    stamp_ms: int

    def to_dict(self) -> dict:
        return {
            "object_id": self.object_id,
            "label": self.label,
            "score": round(self.score, 3),
            "center_m": [round(v, 4) for v in self.center_m],
            "size_m": [round(v, 4) for v in self.size_m],
            "yaw_deg": round(self.yaw_deg, 1),
            "faces_m": self.faces_m,
            "point_count": self.point_count,
            "stamp_ms": self.stamp_ms,
        }


def parse_extrinsic(payload: dict | None) -> CameraExtrinsic | None:
    """解析 motus.camera_mount/1 或标准外参字典；缺字段或状态非 available 时 fail-closed 返回 None。"""
    if not isinstance(payload, dict):
        return None
    status = str(payload.get("status") or "available").strip().lower()
    if status != "available":
        return None

    R: np.ndarray | None = None
    t: np.ndarray | None = None

    mat_raw = payload.get("matrix")
    if isinstance(mat_raw, (list, tuple)):
        try:
            arr = np.asarray(mat_raw, dtype=np.float64)
            if arr.shape == (16,):
                arr = arr.reshape((4, 4))
            if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                R_cand = arr[:3, :3]
                t_cand = arr[:3, 3]
                # Basic orthogonality check (fail-closed on degenerate matrices)
                if np.allclose(R_cand.T @ R_cand, np.eye(3), atol=1e-2) and np.linalg.det(R_cand) > 0.5:
                    R = R_cand
                    t = t_cand
        except (TypeError, ValueError):
            return None

    if R is None or t is None:
        trans = payload.get("translation_m") or payload.get("translation")
        quat = payload.get("rotation_quat_xyzw") or payload.get("quaternion_xyzw") or payload.get("rotation_xyzw")
        if not (isinstance(trans, (list, tuple)) and len(trans) == 3):
            return None
        if not (isinstance(quat, (list, tuple)) and len(quat) == 4):
            return None
        try:
            t = np.array([float(v) for v in trans], dtype=np.float64)
            q = [float(v) for v in quat]
        except (TypeError, ValueError):
            return None
        if not (np.all(np.isfinite(t)) and all(math.isfinite(v) for v in q)):
            return None
        qnorm = math.sqrt(sum(v * v for v in q))
        if qnorm <= 1e-6:
            return None
        q = [v / qnorm for v in q]
        R = quat_to_matrix(q)

    direction = str(payload.get("transform_direction") or "body_from_camera").strip().lower()
    if direction == "camera_from_body":
        R_inv = R.T
        t = -(R_inv @ t)
        R = R_inv

    raw_stamp = payload.get("stamp_ms") or payload.get("obs_stamp_ms") or payload.get("timestamp_ms")
    if raw_stamp is not None:
        try:
            stamp_ms = int(raw_stamp)
        except (TypeError, ValueError):
            stamp_ms = 0
    elif payload.get("stamp_ns") is not None:
        try:
            stamp_ms = int(payload["stamp_ns"]) // 1_000_000
        except (TypeError, ValueError):
            stamp_ms = 0
    else:
        stamp_ms = 0

    return CameraExtrinsic(
        parent_frame=str(payload.get("parent_frame") or "base_link"),
        child_frame=str(payload.get("child_frame") or "camera_optical_frame"),
        R=R,
        t=t,
        stamp_ms=stamp_ms,
        accuracy_validated=bool(payload.get("accuracy_validated", False)),
        source=str(payload.get("source") or ""),
    )


def parse_intrinsics(K) -> tuple[float, float, float, float] | None:
    """从 3x3 展平内参矩阵 K 提取 (fx, fy, cx, cy)。"""
    if not isinstance(K, (list, tuple)) or len(K) != 9:
        return None
    try:
        fx, fy, cx, cy = float(K[0]), float(K[4]), float(K[2]), float(K[5])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0 and fy > 0 and math.isfinite(cx) and math.isfinite(cy)):
        return None
    return fx, fy, cx, cy


def normalise_bbox(bbox, width: int, height: int) -> tuple[int, int, int, int] | None:
    """将归一化 [0,1] 或像素 [x1,y1,x2,y2] 框转为合法整数像素区间。"""
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4 or width <= 0 or height <= 0:
        return None
    try:
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    if 0.0 <= x1 <= 1.0 and 0.0 <= y1 <= 1.0 and 0.0 <= x2 <= 1.0 and 0.0 <= y2 <= 1.0 and (x2 - x1) <= 1.0:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    ix1 = max(0, min(width - 1, int(math.floor(min(x1, x2)))))
    iy1 = max(0, min(height - 1, int(math.floor(min(y1, y2)))))
    ix2 = max(ix1 + 1, min(width, int(math.ceil(max(x1, x2)))))
    iy2 = max(iy1 + 1, min(height, int(math.ceil(max(y1, y2)))))
    return ix1, iy1, ix2, iy2


def deproject_bbox_3d(
    object_id: str,
    label: str,
    score: float,
    bbox,
    depth_m: np.ndarray,
    K,
    extrinsic: CameraExtrinsic,
    *,
    stamp_ms: int,
    min_depth_m: float = 0.12,
    max_depth_m: float = 2.5,
    min_points: int = 8,
) -> Object3D | None:
    """将检测框内对齐深度像素反投影到 base_link，输出 3D 尺寸、朝向与 5 个标准接触面。"""
    intr = parse_intrinsics(K)
    if intr is None or depth_m.ndim != 2:
        return None
    fx, fy, cx, cy = intr
    h, w = depth_m.shape
    rect = normalise_bbox(bbox, w, h)
    if rect is None:
        return None
    x1, y1, x2, y2 = rect
    # 收缩 10% 边缘以避开背景/桌面溢入
    pad_x = int(0.1 * (x2 - x1))
    pad_y = int(0.1 * (y2 - y1))
    rx1, rx2 = x1 + pad_x, max(x1 + pad_x + 1, x2 - pad_x)
    ry1, ry2 = y1 + pad_y, max(y1 + pad_y + 1, y2 - pad_y)

    patch = depth_m[ry1:ry2, rx1:rx2]
    # 大检测框（如 person/tv）等距降采样至 <=4000 点，保证 Jetson 热路径 <1ms 且 3D 质心精度无损
    stride = max(1, int(math.sqrt(max(1, patch.size) / 4000.0)))
    if stride > 1:
        patch = patch[::stride, ::stride]
    ys, xs = np.nonzero(np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m))
    if len(xs) < min_points:
        return None
    zs = patch[ys, xs].astype(np.float64)
    # IQR 去离群深度（剔除后方背景与前景遮挡噪声）
    q25, q75 = np.percentile(zs, [25.0, 75.0])
    iqr = max(0.02, float(q75 - q25))
    keep = (zs >= q25 - 1.5 * iqr) & (zs <= q75 + 1.5 * iqr)
    if int(np.count_nonzero(keep)) < min_points:
        keep = np.ones_like(zs, dtype=bool)
    us = (xs[keep] * stride + rx1).astype(np.float64)
    vs = (ys[keep] * stride + ry1).astype(np.float64)
    ds = zs[keep]

    pts_cam = np.stack([(us - cx) * ds / fx, (vs - cy) * ds / fy, ds], axis=1)
    pts_base = pts_cam @ extrinsic.R.T + extrinsic.t[None, :]

    lo = np.percentile(pts_base, 5.0, axis=0)
    hi = np.percentile(pts_base, 95.0, axis=0)
    center = 0.5 * (lo + hi)
    size = np.maximum(hi - lo, 0.01)

    # 2D XY PCA 主方向
    xy = pts_base[:, :2] - center[None, :2]
    yaw_deg = 0.0
    if len(xy) >= 4:
        cov = (xy.T @ xy) / max(1, len(xy) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        yaw_deg = float(math.degrees(math.atan2(principal[1], principal[0])))

    def _face(pt: np.ndarray, normal: list[float]) -> dict[str, list[float]]:
        return {"point": [round(float(v), 4) for v in pt], "normal": normal}

    faces = {
        "left": _face(np.array([center[0], hi[1], center[2]]), [0.0, 1.0, 0.0]),
        "right": _face(np.array([center[0], lo[1], center[2]]), [0.0, -1.0, 0.0]),
        "front": _face(np.array([lo[0], center[1], center[2]]), [-1.0, 0.0, 0.0]),
        "back": _face(np.array([hi[0], center[1], center[2]]), [1.0, 0.0, 0.0]),
        "top": _face(np.array([center[0], center[1], hi[2]]), [0.0, 0.0, 1.0]),
    }
    return Object3D(
        object_id=object_id,
        label=label,
        score=float(score),
        center_m=(float(center[0]), float(center[1]), float(center[2])),
        size_m=(float(size[0]), float(size[1]), float(size[2])),
        yaw_deg=yaw_deg,
        faces_m=faces,
        point_count=int(len(pts_base)),
        stamp_ms=int(stamp_ms),
    )


def estimate_table_z_m(
    depth_m: np.ndarray,
    K,
    extrinsic: CameraExtrinsic,
    *,
    stride: int = 8,
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.6,
) -> float | None:
    """从视野下半区深度采样估计支撑面/桌面高度 z（米，base_link 系）；点数不足返回 None。"""
    intr = parse_intrinsics(K)
    if intr is None or depth_m.ndim != 2:
        return None
    fx, fy, cx, cy = intr
    h, w = depth_m.shape
    sub = depth_m[h // 3 :: max(1, stride), :: max(1, stride)]
    ys, xs = np.nonzero(np.isfinite(sub) & (sub >= min_depth_m) & (sub <= max_depth_m))
    if len(xs) < 40:
        return None
    ds = sub[ys, xs].astype(np.float64)
    us = (xs * max(1, stride)).astype(np.float64)
    vs = (h // 3 + ys * max(1, stride)).astype(np.float64)
    pts_cam = np.stack([(us - cx) * ds / fx, (vs - cy) * ds / fy, ds], axis=1)
    zs_base = pts_cam @ extrinsic.R[2, :].T + extrinsic.t[2]
    # 取 15% 分位作为桌面支撑面估计（避开桌面上凸起物体）
    return round(float(np.percentile(zs_base, 15.0)), 4)
