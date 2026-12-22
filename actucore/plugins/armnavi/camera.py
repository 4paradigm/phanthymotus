"""Camera intrinsics, hand-eye extrinsics, and 3D back-projection (ROS-free).

Consumes `motus.camera/1` declarations propagated along the canvas by
agent-core (mirroring `navi/camera.py`) and adds the hand-eye extrinsics contract
required for 3D manipulation:

Supported extrinsics sources (highest priority first):
1. Static declaration in `motus.camera/1` (`decl["extrinsics"]` or `decl["vendor"]["extrinsics"]`):
       {
           "mount": "eye_to_hand" | "eye_in_hand",
           "parent_frame": "base_link",        # or flange/tip_link for eye_in_hand
           "translation": [x, y, z],           # metres, parent_from_camera
           "quaternion": [qx, qy, qz, qw],     # xyzw, parent_from_camera
           # OR "matrix": 4x4 homogeneous SE(3) matrix (parent_from_camera)
           "source": "measured" | "urdf" | "vendor-spec" | "manual",
       }
2. Live/static `motus.camera_mount/1` topic declared in `decl["vendor"]["body_mount"]`
   (already produced by head-camera drivers such as Kuavo/G1).
3. Explicit card configuration fallback (`camera_mount` + `camera_extrinsics`),
   which is always surfaced in `info().degraded`.

Unlike base navigation — where a conservative FOV fallback merely makes the
robot stop early — guessing wrong camera extrinsics on a 3D robot arm sends the
end-effector in the wrong direction. Extrinsics therefore fail closed when
absent or malformed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .geometry import invert_transform, is_finite_seq, normalize_quat, quat_to_matrix

SCHEMA = "motus.camera/1"
EXTRINSICS_SCHEMA = "motus.camera_extrinsics/1"
MOUNT_MODES = ("eye_to_hand", "eye_in_hand")


class CameraGeometryError(ValueError):
    """Raised when camera intrinsics/extrinsics cannot be trusted for 3D motion."""


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    source: str

    def scaled_to(self, width: int, height: int) -> "Intrinsics":
        if width == self.width and height == self.height:
            return self
        sx = float(width) / float(self.width)
        sy = float(height) / float(self.height)
        return Intrinsics(
            width=int(width),
            height=int(height),
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=(self.cx + 0.5) * sx - 0.5,
            cy=(self.cy + 0.5) * sy - 0.5,
            source=self.source,
        )


@dataclass(frozen=True)
class Extrinsics:
    """Rigid transform `T_parent_camera` (4x4, metres, parent_from_camera)."""

    mount: str                      # "eye_to_hand" | "eye_in_hand"
    parent_frame: str               # e.g. "base_link" or "ee_link"
    matrix: np.ndarray              # 4x4 float64
    source: str = "measured"
    child_frame: str = ""


def for_topic(declarations, topic: str) -> dict:
    if isinstance(declarations, dict):
        entry = declarations.get(topic)
        return entry if isinstance(entry, dict) else {}
    for entry in declarations or ():
        if isinstance(entry, dict) and entry.get("topic") == topic:
            return entry
    return {}


def camera_id(declaration: dict) -> str:
    if not isinstance(declaration, dict):
        return ""
    return str(declaration.get("id") or "")


def parse_intrinsics(
    declaration: dict | None,
    *,
    fallback_half_fov_rad: float = 0.60,
    fallback_width: int = 640,
    fallback_height: int = 480,
) -> tuple[Intrinsics, list[str]]:
    """Extract pinhole intrinsics from `motus.camera/1` or return a documented fallback."""
    notes: list[str] = []
    if not isinstance(declaration, dict) or not declaration:
        fx = (fallback_width / 2.0) / math.tan(fallback_half_fov_rad)
        notes.append(
            f"未收到相机的 camera_info —— 内参按保守兜底值 half_fov_rad={fallback_half_fov_rad:g} 估算，"
            "3D 定位横向精度会受影响"
        )
        return (
            Intrinsics(
                width=fallback_width,
                height=fallback_height,
                fx=fx,
                fy=fx,
                cx=(fallback_width - 1) / 2.0,
                cy=(fallback_height - 1) / 2.0,
                source="fallback",
            ),
            notes,
        )

    if declaration.get("schema") != SCHEMA:
        notes.append(f"camera_info schema 为 {declaration.get('schema')!r}，退回兜底内参")
        fx = (fallback_width / 2.0) / math.tan(fallback_half_fov_rad)
        return (
            Intrinsics(
                width=fallback_width,
                height=fallback_height,
                fx=fx,
                fy=fx,
                cx=(fallback_width - 1) / 2.0,
                cy=(fallback_height - 1) / 2.0,
                source="fallback",
            ),
            notes,
        )

    width = declaration.get("width")
    height = declaration.get("height")
    w = int(width) if isinstance(width, int) and not isinstance(width, bool) and width > 0 else fallback_width
    h = int(height) if isinstance(height, int) and not isinstance(height, bool) and height > 0 else fallback_height

    K = declaration.get("K")
    if isinstance(K, (list, tuple)) and len(K) == 9 and is_finite_seq(K):
        fx, cx, fy, cy = float(K[0]), float(K[2]), float(K[4]), float(K[5])
        if fx > 0.0 and fy > 0.0 and 0.0 <= cx < w and 0.0 <= cy < h:
            return Intrinsics(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, source="K"), notes
        notes.append("相机声明的 K 矩阵数值异常，尝试退回视场角")

    hfov = declaration.get("half_fov_rad")
    vfov = declaration.get("half_fov_v_rad")
    if (
        hfov is not None
        and not isinstance(hfov, bool)
        and isinstance(hfov, (int, float))
        and math.isfinite(float(hfov))
        and 0.0 < float(hfov) < math.pi / 2.0
    ):
        hf = float(hfov)
        fx = (w / 2.0) / math.tan(hf)
        if (
            vfov is not None
            and not isinstance(vfov, bool)
            and isinstance(vfov, (int, float))
            and math.isfinite(float(vfov))
            and 0.0 < float(vfov) < math.pi / 2.0
        ):
            fy = (h / 2.0) / math.tan(float(vfov))
        else:
            fy = fx
        notes.append("相机未提供内参矩阵 K，按声明的 half_fov_rad 推导焦距并假设光心居中")
        return (
            Intrinsics(
                width=w,
                height=h,
                fx=fx,
                fy=fy,
                cx=(w - 1) / 2.0,
                cy=(h - 1) / 2.0,
                source=str(declaration.get("source") or "half_fov"),
            ),
            notes,
        )

    fx = (w / 2.0) / math.tan(fallback_half_fov_rad)
    notes.append(
        f"相机 camera_info 缺少 K 和 half_fov_rad —— 退回兜底值 {fallback_half_fov_rad:g} rad"
    )
    return (
        Intrinsics(
            width=w,
            height=h,
            fx=fx,
            fy=fx,
            cx=(w - 1) / 2.0,
            cy=(h - 1) / 2.0,
            source="fallback",
        ),
        notes,
    )


def _validate_se3_matrix(raw) -> np.ndarray:
    try:
        mat = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CameraGeometryError(f"外参矩阵格式无效：{exc}") from exc
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise CameraGeometryError("外参矩阵必须是有限的 4x4 矩阵")
    if not np.allclose(mat[3], (0.0, 0.0, 0.0, 1.0), atol=1e-5):
        raise CameraGeometryError("外参矩阵底行必须为 [0, 0, 0, 1]")
    R = mat[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or not math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-4):
        raise CameraGeometryError("外参矩阵旋转块不正交或行列式不为 +1")
    return mat


def parse_extrinsics(
    raw: dict,
    *,
    default_mount: str = "",
    default_parent_frame: str = "",
    default_source: str = "declared",
) -> Extrinsics:
    """Validate and parse a static hand-eye extrinsics block (`T_parent_camera`)."""
    if not isinstance(raw, dict) or not raw:
        raise CameraGeometryError("外参配置为空")
    schema = raw.get("schema")
    if schema is not None and schema != EXTRINSICS_SCHEMA:
        raise CameraGeometryError(f"外参 schema 为 {schema!r}，期望 {EXTRINSICS_SCHEMA!r}")

    mount = str(raw.get("mount") or default_mount).strip().lower()
    if mount not in MOUNT_MODES:
        raise CameraGeometryError(
            f"相机安装方式 mount 无效：{mount!r}，必须为 'eye_to_hand' 或 'eye_in_hand'"
        )
    parent_frame = str(raw.get("parent_frame") or default_parent_frame).strip()
    if not parent_frame:
        raise CameraGeometryError("外参缺少 parent_frame（如 base_link 或末端法兰 link 名）")

    if "matrix" in raw and raw["matrix"] is not None:
        mat = _validate_se3_matrix(raw["matrix"])
    else:
        tr = raw.get("translation")
        qt = raw.get("quaternion")
        if not isinstance(tr, (list, tuple)) or len(tr) != 3 or not is_finite_seq(tr):
            raise CameraGeometryError(f"外参 translation 必须是 3 维有限数值，收到 {tr!r}")
        try:
            q = normalize_quat(qt, strict=True)
        except ValueError as exc:
            raise CameraGeometryError(f"外参 quaternion 无效：{exc}") from exc
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = quat_to_matrix(q)
        mat[:3, 3] = [float(tr[0]), float(tr[1]), float(tr[2])]

    source = str(raw.get("source") or default_source).strip() or default_source
    child_frame = str(raw.get("child_frame") or "").strip()
    return Extrinsics(
        mount=mount,
        parent_frame=parent_frame,
        matrix=mat,
        source=source,
        child_frame=child_frame,
    )


def extract_declared_extrinsics(declaration: dict | None) -> tuple[Extrinsics | None, str]:
    """Read static `extrinsics` from `motus.camera/1`, returning `(extrinsics, error)`."""
    if not isinstance(declaration, dict) or not declaration:
        return None, ""
    raw = declaration.get("extrinsics")
    if raw is None and isinstance(declaration.get("vendor"), dict):
        raw = declaration["vendor"].get("extrinsics")
    if raw is None:
        return None, ""
    try:
        return parse_extrinsics(raw, default_source="camera_info"), ""
    except CameraGeometryError as exc:
        return None, str(exc)


def _valid_mount_info(mount, *, expected_parent_frame: str = "") -> tuple[str, bool | None] | None:
    if (
        not isinstance(mount, dict)
        or mount.get("schema") != "motus.camera_mount/1"
        or mount.get("mode") not in ("dynamic", "static")
        or mount.get("length_unit") != "m"
        or mount.get("transform_direction") != "body_from_camera"
    ):
        return None
    topic = mount.get("topic")
    if not isinstance(topic, str) or not topic.strip():
        return None
    parent = str(mount.get("parent_frame") or "").strip()
    if expected_parent_frame and parent and parent != expected_parent_frame:
        return None
    validated = mount.get("accuracy_validated")
    return topic.strip(), (validated if isinstance(validated, bool) else None)


def body_mount_info(
    declaration: dict | None,
    *,
    expected_parent_frame: str = "",
) -> tuple[str | None, bool | None]:
    """Return `(topic, accuracy_validated)` for a compatible `motus.camera_mount/1` declaration.

    Checks `vendor["body_mount"]` first (preserving existing base-navigation declarations),
    then searches optional `vendor["mounts"]` (list of additional `motus.camera_mount/1`
    declarations for other parent frames such as `torso_link` or `waist_yaw_link`).
    """
    if not isinstance(declaration, dict):
        return None, None
    vendor = declaration.get("vendor")
    if not isinstance(vendor, dict):
        return None, None
    direct = _valid_mount_info(vendor.get("body_mount"), expected_parent_frame=expected_parent_frame)
    if direct is not None:
        return direct
    extra_mounts = vendor.get("mounts")
    if isinstance(extra_mounts, (list, tuple)):
        for candidate in extra_mounts:
            matched = _valid_mount_info(candidate, expected_parent_frame=expected_parent_frame)
            if matched is not None:
                return matched
    return None, None


def body_mount_topic(declaration: dict | None, *, expected_parent_frame: str = "") -> str | None:
    """Return dynamic/static `motus.camera_mount/1` topic compatible with `expected_parent_frame`."""
    topic, _ = body_mount_info(declaration, expected_parent_frame=expected_parent_frame)
    return topic


def parse_body_mount_sample(sample: dict, *, expected_parent_frame: str = "") -> tuple[int, Extrinsics] | None:
    """Parse one `motus.camera_mount/1` message into `(stamp_ms, Extrinsics)`."""
    if not isinstance(sample, dict) or sample.get("schema") != "motus.camera_mount/1":
        return None
    if sample.get("transform_direction") != "body_from_camera":
        return None
    parent = str(sample.get("parent_frame") or "").strip()
    if not parent or (expected_parent_frame and parent != expected_parent_frame):
        return None
    measurement = sample
    if sample.get("status") == "unavailable":
        measurement = sample.get("previous_measurement")
        if not isinstance(measurement, dict):
            return None
    elif sample.get("status") != "available":
        return None
    try:
        mat = _validate_se3_matrix(measurement.get("matrix"))
    except CameraGeometryError:
        return None
    stamp_ns = measurement.get("stamp_ns")
    if isinstance(stamp_ns, int) and not isinstance(stamp_ns, bool) and stamp_ns > 0:
        stamp_ms = int(stamp_ns // 1_000_000)
    else:
        stamp_ms = int(sample.get("stamp_ms") or 0)
    return (
        stamp_ms,
        Extrinsics(
            mount="eye_to_hand",
            parent_frame=parent,
            matrix=mat,
            source=f"camera_mount:{sample.get('mode') or 'dynamic'}",
            child_frame=str(sample.get("child_frame") or ""),
        ),
    )


def pixel_norm_to_camera_3d(
    u_norm: float,
    v_norm: float,
    depth_m: float,
    intrinsics: Intrinsics,
) -> np.ndarray:
    """Back-project normalised image coords `(u_norm, v_norm)` in `[0, 1]` + metric depth into
    ROS optical camera frame (`+X` right, `+Y` down, `+Z` forward).
    """
    if not (math.isfinite(u_norm) and math.isfinite(v_norm) and math.isfinite(depth_m) and depth_m > 0.0):
        raise CameraGeometryError("反投影输入包含非有限值或非正深度")
    u_px = float(u_norm) * float(intrinsics.width)
    v_px = float(v_norm) * float(intrinsics.height)
    x_c = (u_px - intrinsics.cx) * depth_m / intrinsics.fx
    y_c = (v_px - intrinsics.cy) * depth_m / intrinsics.fy
    return np.array([x_c, y_c, float(depth_m)], dtype=np.float64)


def resolve_body_from_camera(
    extrinsics: Extrinsics,
    *,
    flange_matrix_base: np.ndarray | None = None,
) -> np.ndarray:
    """Return 4x4 `T_base_from_camera` for either `eye_to_hand` or `eye_in_hand`."""
    if extrinsics.mount == "eye_to_hand":
        return extrinsics.matrix
    if extrinsics.mount == "eye_in_hand":
        if flange_matrix_base is None:
            raise CameraGeometryError("eye_in_hand 模式缺少当前机械臂末端法兰位姿，无法转到基坐标系")
        return flange_matrix_base @ extrinsics.matrix
    raise CameraGeometryError(f"不支持的安装方式：{extrinsics.mount!r}")


def camera_to_base_3d(
    point_cam: Sequence[float],
    extrinsics: Extrinsics,
    *,
    flange_matrix_base: np.ndarray | None = None,
) -> np.ndarray:
    """Transform a 3D point from camera optical frame into `base_link`.

    - `eye_to_hand`: `p_base = T_base_cam @ p_cam`
    - `eye_in_hand`: `p_base = T_base_flange @ T_flange_cam @ p_cam`
    """
    p_cam = np.asarray(point_cam, dtype=np.float64)
    if extrinsics.mount == "eye_to_hand":
        return extrinsics.matrix[:3, :3] @ p_cam + extrinsics.matrix[:3, 3]
    if extrinsics.mount == "eye_in_hand":
        if flange_matrix_base is None:
            raise CameraGeometryError("eye_in_hand 模式缺少当前机械臂末端法兰位姿，无法转到基坐标系")
        T_base_cam = flange_matrix_base @ extrinsics.matrix
        return T_base_cam[:3, :3] @ p_cam + T_base_cam[:3, 3]
    raise CameraGeometryError(f"不支持的安装方式：{extrinsics.mount!r}")


def base_to_pixel(
    point_base: Sequence[float],
    extrinsics: Extrinsics,
    intrinsics: Intrinsics,
    *,
    flange_matrix_base: np.ndarray | None = None,
) -> tuple[float, float, float] | None:
    """Project a 3D point in `base_link` back to `(u_px, v_px, z_cam)` for debug view overlay."""
    if extrinsics.mount == "eye_to_hand":
        T_base_cam = extrinsics.matrix
    elif extrinsics.mount == "eye_in_hand":
        if flange_matrix_base is None:
            return None
        T_base_cam = flange_matrix_base @ extrinsics.matrix
    else:
        return None
    T_cam_base = invert_transform(T_base_cam)
    p_cam = T_cam_base[:3, :3] @ np.asarray(point_base, dtype=np.float64) + T_cam_base[:3, 3]
    z = float(p_cam[2])
    if z <= 1e-3:
        return None
    u_px = intrinsics.fx * (float(p_cam[0]) / z) + intrinsics.cx
    v_px = intrinsics.fy * (float(p_cam[1]) / z) + intrinsics.cy
    return (u_px, v_px, z)
